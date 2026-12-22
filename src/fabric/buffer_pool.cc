// SPDX-License-Identifier: Apache-2.0
#include "comm.h"
#include "alloc.h"
#include "fabric/buffer_manager.h"
#include "fabric/buffer_prepare.h"
#include "fabric/buffer_pool.h"
#include <algorithm>
#include <condition_variable>
#include <memory>
#include <thread>

// All FIFOs keep their own credit, generation and device-visible offset.
// A slab is the unit of physical mapping and global IB registration.
#if CUDART_VERSION >= 11030
struct PoolSlab {
  CUmemGenericAllocationHandle handle;
  ncclPreparedPage allocation = {};
  std::unique_ptr<ncclPoolSlot[]> slots;
  unsigned count;
  PoolSlab* next;
};

struct PoolView {
  PoolSlab* slab;
  void* handle;
  PoolView* next;
};

// Only connections with a global registration contract may join. Writers
// publish append-only views, readers hold a reference through their client.
struct PoolDomain {
  int dev;
  unsigned refs = 0;
  std::atomic<PoolView*> views{nullptr};
  PoolDomain* next;
};

struct ncclPoolClient {
  ncclBufferArena* arena;
  PoolDomain* domain;
  ncclPoolRegistration reg;
  ncclPoolSlot* preferred = nullptr;
  void* handle = nullptr;
  // One request at most per dedicated connector. The worker never waits
  // for a GPU completion or for another connector to release a slot.
  ncclPoolClient* next;
  ncclPoolClient* member;
  bool queued = false;
  std::atomic<bool> done{false};
  ncclPoolLease ready = {};
  ncclResult_t result;
};

struct ncclBufferArena {
  ncclBufferArena* next;
  ncclBufferPreparation* preparation;
  CUmemAllocationProp prop = {};
  CUdeviceptr base;
  size_t bytes, stride, extent;
  std::mutex grow;
  std::atomic<PoolSlab*> first{nullptr};
  // mode zero is the original private registration path. Each other
  // arena has one writer and one CUDA context, regardless of Comm count.
  int mode;
  bool send;
  CUcontext context = nullptr;
  std::thread worker;
  std::mutex mutex;
  std::condition_variable work, drained;
  bool stopping = false, prepare = false;
  PoolDomain* domains = nullptr;
  ncclPoolClient *head = nullptr, *tail = nullptr;
  ncclPoolClient *members = nullptr, *priming = nullptr;
  unsigned live = 0, pending = 0;
  std::atomic<unsigned> floor{0};
  std::atomic<unsigned> count{0};
};

static void prepareLoop(ncclBufferArena* a);

ncclResult_t ncclPoolOpen(ncclContextPages* pages, ncclBufferPreparation* prep, size_t bytes, int mode,
                          ncclBufferArena** arena, char** base, bool send) {
  if (!pages || !prep || !bytes || !ncclCuMemEnable()) return ncclSuccess;
  std::lock_guard<std::mutex> guard(pages->mutex);
  auto* a = pages->arenas;
  // TX and RX need independent credit windows, capacity floors and MR domains.
  while (a && (a->bytes != bytes || a->mode != mode || a->send != send)) a = a->next;
  if (!a) {
    int device, supported;
    CUdevice dev;
    CUDACHECK(cudaGetDevice(&device));
    CUCHECK(cuDeviceGet(&dev, device));
    CUCHECK(cuDeviceGetAttribute(&supported, CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED, dev));
    if (!supported) return ncclSuccess;
    std::unique_ptr<ncclBufferArena> owner(new ncclBufferArena);
    a = owner.get();
    a->prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    a->prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    a->prop.location.id = dev;
    a->prop.requestedHandleTypes = ncclCuMemHandleType;
    a->prop.allocFlags.gpuDirectRDMACapable = 1;
    size_t granularity;
    CUCHECK(cuMemGetAllocationGranularity(&granularity, &a->prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    cudaDeviceProp props;
    CUDACHECK(cudaGetDeviceProperties(&props, device));
    a->mode = mode;
    a->send = send;
    if (mode) CUCHECK(cuCtxGetCurrent(&a->context));
    a->bytes = bytes;
    a->stride = DIVUP(bytes, granularity) * granularity;
    // Reserve addresses only. Captured work always uses this base plus
    // the existing per-step FIFO offset, even after the arena grows.
    a->extent = props.totalGlobalMem / a->stride * a->stride;
    if (!a->extent || CUPFN(cuMemAddressReserve)(&a->base, a->extent, granularity, 0, 0) != CUDA_SUCCESS)
      return ncclSuccess; // No descriptor has been published. Use the native bank.
    a->preparation = prep;
    if (mode) {
      a->worker = std::thread(prepareLoop, a);
      ncclSetThreadName(a->worker, "NCCL Pool");
    }
    a->next = pages->arenas;
    pages->arenas = owner.release();
  }
  *arena = a;
  *base = reinterpret_cast<char*>(a->base);
  return ncclSuccess;
}

// Single writer (worker for global registrations, grow lock otherwise).
// Address reservation is stable. Do not hold the queue lock over driver calls.
static ncclResult_t addSlab(ncclBufferArena* a, unsigned count, bool demand) {
  const unsigned n = a->count.load(std::memory_order_relaxed);
  if (!count || count > a->extent / a->stride - n) return ncclSystemError;
  const auto kind = a->send ? ncclPrepareNetSend : ncclPrepareNet;
  ncclBufferReservation reservation(*a->preparation, {kind, a->stride, count, 0, 0, count});
  if (!reservation.grow) return ncclSystemError;
  std::unique_ptr<PoolSlab> p(new PoolSlab);
  p->count = count;
  p->slots.reset(new ncclPoolSlot[count]);
  for (unsigned i = 0; i < count; ++i) p->slots[i].offset = (n + i) * a->stride;
  CUdeviceptr addr = a->base + n * a->stride;
  const size_t bytes = count * a->stride;
  CUmemAccessDesc access = {};
  access.location = a->prop.location;
  access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  ncclResult_t result;
  CUCHECK(cuMemCreate(&p->handle, bytes, &a->prop, 0));
  CUCHECKGOTO(cuMemMap(addr, bytes, 0, p->handle, 0), result, release);
  CUCHECKGOTO(cuMemSetAccess(addr, bytes, &access, 1), result, unmap);
  reservation.attach(p->allocation);
  p->allocation.publish();
  p->next = a->first.load(std::memory_order_relaxed);
  a->first.store(p.release(), std::memory_order_release);
  a->count.store(n + count, std::memory_order_release);
  INFO(NCCL_ALLOC, "NET_POOL event=grow count=%u stride=%zu demand=%d batch=%u async=%d dir=%s", n + count, a->stride,
       int(demand), count, int(a->mode != 0), a->send ? "send" : "recv");
  return ncclSuccess;
unmap:
  (void)CUPFN(cuMemUnmap)(addr, bytes);
release:
  (void)CUPFN(cuMemRelease)(p->handle);
  return result;
}

ncclResult_t ncclPoolPrepare(ncclBufferArena* a, unsigned count) {
  if (a->mode) {
    // A plan is a hint, not a lease. Replay can grow without another CPU plan.
    if (count <= a->floor.load(std::memory_order_relaxed)) return ncclSuccess;
    std::lock_guard<std::mutex> lock(a->mutex);
    if (count > a->floor.load(std::memory_order_relaxed)) {
      a->floor.store(count, std::memory_order_relaxed);
      a->prepare = true;
      a->work.notify_one();
    }
    return ncclSuccess;
  }
  if (a->count.load(std::memory_order_acquire) >= count) return ncclSuccess;
  std::lock_guard<std::mutex> guard(a->grow);
  while (a->count.load(std::memory_order_relaxed) < count) NCCLCHECK(addSlab(a, 1, false));
  return ncclSuccess;
}

static bool trySlot(ncclPoolSlot* slot, ncclPoolLease* out) {
  uint64_t g = slot->claim();
  if (!g) return false;
  *out = {slot, g};
  return true;
}

static bool trySlab(PoolSlab* p, ncclPoolLease* out) {
  for (unsigned i = 0; i < p->count; ++i)
    if (trySlot(&p->slots[i], out)) return true;
  return false;
}

static PoolSlab* claimAny(ncclBufferArena* a, ncclPoolLease* out) {
  for (auto* p = a->first.load(std::memory_order_acquire); p; p = p->next)
    if (trySlab(p, out)) return p;
  return nullptr;
}

// Other plugins keep their original synchronous, endpoint-private registration.
ncclResult_t ncclPoolAcquire(ncclBufferArena* a, ncclPoolSlot* preferred, ncclPoolLease* out) {
  if (a->mode || out->slot) return ncclInternalError;
  if ((preferred && trySlot(preferred, out)) || claimAny(a, out)) return ncclSuccess;
  std::lock_guard<std::mutex> guard(a->grow);
  while (!claimAny(a, out)) NCCLCHECK(addSlab(a, 1, true));
  return ncclSuccess;
}

static bool tryReady(ncclPoolClient* c, ncclPoolLease* out) {
  if (c->preferred && trySlot(c->preferred, out)) return true;
  for (auto* v = c->domain->views.load(std::memory_order_acquire); v; v = v->next) {
    if (trySlab(v->slab, out)) {
      c->preferred = out->slot;
      c->handle = v->handle;
      return true;
    }
  }
  return false;
}

// Only the arena worker adds views. Its endpoint is pinned by either
// the outstanding request or the plan's preparation reference.
static ncclResult_t registerSlab(ncclPoolClient* c, PoolSlab* p, void** out) {
  auto* a = c->arena;
  auto* list = &c->domain->views;
  auto* v = list->load(std::memory_order_relaxed);
  while (v && v->slab != p) v = v->next;
  if (!v) {
    const size_t offset = p->slots[0].offset;
    void* handle = nullptr;
    NCCLCHECK(c->reg.create(c->reg.endpoint, reinterpret_cast<char*>(a->base + offset),
                            p->count * a->stride, &handle));
    v = new PoolView{p, handle, list->load(std::memory_order_relaxed)};
    list->store(v, std::memory_order_release);
    INFO(NCCL_ALLOC, "NET_POOL event=register dev=%d offset=%zu slots=%u global=1 dir=%s", c->domain->dev, offset,
         p->count, a->send ? "send" : "recv");
  }
  if (out) *out = v->handle;
  return ncclSuccess;
}

static ncclResult_t serve(ncclPoolClient* c, unsigned pending, unsigned live) {
  auto* a = c->arena;
  if (tryReady(c, &c->ready)) return ncclSuccess;
  PoolSlab* p = claimAny(a, &c->ready);
  if (!p) {
    const unsigned floor = std::max(1u, a->floor.load(std::memory_order_relaxed));
    const unsigned batch = ncclPoolBatch(a->count.load(), floor, pending, live);
    ncclResult_t rc = addSlab(a, batch, true);
    // A speculative batch may not fit. Retry only the one required FIFO.
    if (rc != ncclSuccess && batch > 1) rc = addSlab(a, 1, true);
    if (rc != ncclSuccess) return rc;
    p = a->first.load();
    // A new slab has no published view, so only this worker can claim it.
    if (!trySlab(p, &c->ready)) return ncclInternalError;
  }
  auto rc = registerSlab(c, p, &c->handle);
  if (rc != ncclSuccess) c->ready.retire(); // No request has been posted.
  else c->preferred = c->ready.slot;
  return rc;
}

static void prepareLoop(ncclBufferArena* a) {
  const bool attached = CUPFN(cuCtxSetCurrent)(a->context) == CUDA_SUCCESS;
  std::unique_lock<std::mutex> lock(a->mutex);
  for (;;) {
    a->work.wait(lock, [a]{ return a->stopping || a->head || a->prepare; });
    if (a->stopping && !a->head) break;
    if (a->prepare) {
      a->prepare = false;
      unsigned floor = a->floor.load(), count = a->count.load();
      // With one compatible NIC the plan can also prepare its MR.
      // Otherwise wait for the request to identify the actual device.
      auto* anchor = a->domains && !a->domains->next ? a->members : nullptr;
      a->priming = anchor;
      lock.unlock();
      if (attached && count < floor && addSlab(a, floor - count, false) == ncclSuccess && anchor)
        (void)registerSlab(anchor, a->first.load(), nullptr);
      lock.lock();
      a->priming = nullptr;
      a->drained.notify_all();
      continue;
    }
    auto* c = a->head;
    a->head = c->next;
    if (!a->head) a->tail = nullptr;
    const unsigned pending = a->pending--, live = a->live;
    lock.unlock();
    c->result = attached ? serve(c, pending, live) : ncclUnhandledCudaError;
    lock.lock();
    c->done.store(true, std::memory_order_release);
    a->drained.notify_all();
  }
  lock.unlock();
  if (attached) (void)CUPFN(cuCtxSetCurrent)(nullptr);
}

ncclResult_t ncclPoolJoin(ncclBufferArena* a, int dev, ncclPoolRegistration reg, ncclPoolClient** out) {
  if (!a->mode) return ncclInternalError;
  std::lock_guard<std::mutex> lock(a->mutex);
  auto* d = a->domains;
  while (d && d->dev != dev) d = d->next;
  if (!d) {
    d = new PoolDomain;
    d->dev = dev;
    d->next = a->domains;
    a->domains = d;
  }
  auto* c = new ncclPoolClient;
  c->arena = a;
  c->domain = d;
  c->reg = reg;
  c->member = a->members;
  a->members = c;
  ++d->refs;
  ++a->live;
  *out = c;
  return ncclSuccess;
}

ncclResult_t ncclPoolPoll(ncclPoolClient* c, ncclPoolLease* out, void** mr) {
  if (out->slot) return ncclInternalError;
  if (c->queued) {
    if (!c->done.load(std::memory_order_acquire)) return ncclSuccess;
    c->queued = false;
    if (c->result != ncclSuccess) return c->result;
    *out = c->ready;
    c->ready = {};
  } else if (!tryReady(c, out)) {
    auto* a = c->arena;
    std::lock_guard<std::mutex> lock(a->mutex);
    c->queued = true;
    c->done.store(false, std::memory_order_relaxed);
    c->next = nullptr;
    if (a->tail) a->tail->next = c;
    else a->head = c;
    a->tail = c;
    ++a->pending;
    a->work.notify_one();
    return ncclSuccess;
  }
  *mr = c->handle;
  return ncclSuccess;
}

ncclResult_t ncclPoolLeave(ncclPoolClient* c) {
  auto* a = c->arena;
  std::unique_lock<std::mutex> lock(a->mutex);
  // Progress has stopped. Wait for this endpoint's last callback before
  // closing the network connection. An unposted result can be safely given back.
  auto** member = &a->members;
  while (*member != c) member = &(*member)->member;
  *member = c->member;
  a->drained.wait(lock, [a, c] {
    return a->priming != c && (!c->queued || c->done.load(std::memory_order_acquire));
  });
  if (c->ready.slot) c->ready.retire();
  --a->live;
  auto* d = c->domain;
  ncclResult_t rc = ncclSuccess;
  if (--d->refs == 0) {
    auto** link = &a->domains;
    while (*link != d) link = &(*link)->next;
    *link = d->next;
    lock.unlock();
    for (auto* v = d->views.load(); v;) {
      auto* next = v->next;
      auto r = c->reg.destroy(c->reg.endpoint, v->handle);
      if (r != ncclSuccess) rc = r;
      delete v;
      v = next;
    }
    delete d;
  }
  delete c;
  return rc;
}

void ncclPoolDestroy(ncclContextPages* pages) {
  while (pages && pages->arenas) {
    auto* a = pages->arenas;
    pages->arenas = a->next;
    if (a->worker.joinable()) {
      {
        std::lock_guard<std::mutex> lock(a->mutex);
        a->stopping = true;
        a->work.notify_one();
      }
      a->worker.join();
    }
    unsigned abandoned = 0;
    for (auto* p = a->first.load(); p;) {
      auto* next = p->next;
      for (unsigned i = 0; i < p->count; ++i) abandoned += p->slots[i].generation.load() & 1;
      if (CUPFN(cuMemUnmap)(a->base + p->slots[0].offset, p->count * a->stride) != CUDA_SUCCESS)
        WARN("Pool unmap failed");
      if (CUPFN(cuMemRelease)(p->handle) != CUDA_SUCCESS) WARN("Pool release failed");
      p->allocation.retire();
      delete p;
      p = next;
    }
    INFO(NCCL_ALLOC, "NET_POOL event=destroy count=%u stride=%zu abandoned=%u dir=%s", a->count.load(), a->stride,
         abandoned, a->send ? "send" : "recv");
    if (CUPFN(cuMemAddressFree)(a->base, a->extent) != CUDA_SUCCESS) WARN("Pool VA release failed");
    delete a;
  }
}
#else
ncclResult_t ncclPoolOpen(ncclContextPages*, ncclBufferPreparation*, size_t, int, ncclBufferArena**, char**, bool) {
  return ncclSuccess;
}
ncclResult_t ncclPoolJoin(ncclBufferArena*, int, ncclPoolRegistration, ncclPoolClient**) { return ncclInternalError; }
ncclResult_t ncclPoolLeave(ncclPoolClient*) { return ncclInternalError; }
ncclResult_t ncclPoolPoll(ncclPoolClient*, ncclPoolLease*, void**) { return ncclInternalError; }
ncclResult_t ncclPoolPrepare(ncclBufferArena*, unsigned) { return ncclInternalError; }
ncclResult_t ncclPoolAcquire(ncclBufferArena*, ncclPoolSlot*, ncclPoolLease*) { return ncclInternalError; }
void ncclPoolDestroy(ncclContextPages*) {}
#endif
