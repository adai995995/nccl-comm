// SPDX-License-Identifier: Apache-2.0
#include "comm.h"
#include "alloc.h"
#include "param.h"
#include "fabric/buffer_manager.h"
#include "fabric/buffer_prepare.h"
#include "fabric/buffer_pool.h"
#include <algorithm>
#include <condition_variable>
#include <memory>
#include <thread>

// One physical directory per CUDA context. Access capabilities live on
// views, not on the allocation key. Keep endpoint-private plugins separate.
#if CUDART_VERSION >= 11030
NCCL_PARAM(DevicePoolTrace, "DEVICE_POOL_TRACE", 0);

struct PoolSlab {
  CUmemGenericAllocationHandle handle;
  ncclPreparedPage allocation = {};
  ncclPhysicalBuffer storage;
  ncclBufferRecord* record = nullptr;
  PoolSlab* next;
};

struct PoolView {
  PoolSlab* slab;
  void* handle;
  PoolView* next;
};

// Append-only until the last compatible endpoint leaves. A registration
// cannot cross an IB device, access mode or direction even when the bytes do.
struct PoolDomain {
  int dev, mode;
  bool send;
  unsigned refs = 0;
  std::atomic<PoolView*> views{nullptr};
  std::atomic<bool> requested{false};
  uint64_t id;
  PoolDomain* next;
  uint64_t primed = 0;
};

struct ncclPoolClient {
  ncclBufferArena* arena;
  PoolDomain* domain;
  ncclPoolRegistration reg;
  ncclPoolSlot* preferred = nullptr;
  void* handle = nullptr;
  // Each connector has a private ordered proxy queue. No request, head,
  // tail, step, CUDA stream or proxy state is shared between communicators.
  ncclPoolClient* next;
  ncclPoolClient* member;
  bool queued = false;
  std::atomic<bool> done{false};
  ncclPoolRequest request;
  uint64_t queuedAt = 0; // Only sampled under NCCL_DEVICE_POOL_TRACE.
  ncclPoolLease ready = {};
  ncclResult_t result;
};

struct ncclBufferArena {
  ncclBufferArena* next;
  ncclBufferPreparation* preparation;
  ncclBufferManager* manager;
  CUmemAllocationProp prop = {};
  CUdeviceptr base;
  size_t privateBytes, granularity, extent;
  std::mutex grow;
  std::atomic<PoolSlab*> first{nullptr};
  CUcontext context = nullptr;
  std::thread worker;
  std::mutex mutex;
  std::condition_variable work, drained;
  bool stopping = false, prepare = false, trace = false;
  PoolDomain* domains = nullptr;
  ncclPoolClient *head = nullptr, *tail = nullptr;
  ncclPoolClient *members = nullptr, *priming = nullptr;
  unsigned live = 0, pending = 0;
  uint64_t nextDomain = 0;
  std::atomic<bool> newDomain{false};
  std::atomic<size_t> floor{0}, resident{0}, largest{0};
  // The two high-water marks above only suppress repeated work. Never
  // multiply the largest width of one plan by the demand of another.
  size_t prepareBytes = 0, prepareWidth = 0; // Protected by mutex.
};

static void prepareLoop(ncclBufferArena* a);

static void traceLease(const ncclPoolLease& l, bool take) {
  INFO(NCCL_ALLOC, "DEVICE_POOL event=%s id=%llu offset=%zu gen=%llu bytes=%zu",
       take ? "take" : "return", (unsigned long long)l.slot->owner->id, l.slot->offset,
       (unsigned long long)l.generation, l.bytes);
}

static void traceUse(const ncclPoolLease& l, const ncclPoolRequest& r, const char* path,
                     const PoolDomain* domain = nullptr, uint64_t delay = 0) {
  INFO(NCCL_ALLOC, "DEVICE_POOL event=use id=%llu offset=%zu gen=%llu bytes=%zu path=%s proto=%d comm=%llu work=%llu "
       "domain=%llu wait_ns=%llu",
       (unsigned long long)l.slot->owner->id, l.slot->offset, (unsigned long long)l.generation, l.bytes,
       path, r.protocol, (unsigned long long)r.comm, (unsigned long long)r.work,
       (unsigned long long)(domain ? domain->id : 0), (unsigned long long)delay);
}

ncclResult_t ncclPoolOpen(ncclContextPages* pages, ncclBufferPreparation* prep, size_t privateBytes,
                          ncclBufferArena** arena, char** base) {
  *arena = nullptr;
  *base = nullptr;
  if (!pages || !prep || !ncclCuMemEnable()) return ncclSuccess;
  std::lock_guard<std::mutex> guard(pages->mutex);
  auto* a = pages->arenas;
  while (a && a->privateBytes != privateBytes) a = a->next;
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
    if (!granularity || granularity % ncclPhysicalBuffer::quantum) return ncclSuccess;
    cudaDeviceProp props;
    CUDACHECK(cudaGetDeviceProperties(&props, device));
    a->privateBytes = privateBytes;
    a->granularity = granularity;
    if (!privateBytes) CUCHECK(cuCtxGetCurrent(&a->context));
    a->extent = props.totalGlobalMem / granularity * granularity;
    // Address space only. CUDA Graph captures the stable base, never a
    // ticket. Allocation, access setup and registration are separate.
    if (!a->extent || CUPFN(cuMemAddressReserve)(&a->base, a->extent, granularity, 0, 0) != CUDA_SUCCESS)
      return ncclSuccess;
    a->trace = ncclParamDevicePoolTrace() != 0;
    a->preparation = prep;
    a->manager = pages->manager;
    if (!privateBytes) {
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

// Call with grow held. Never hold the progress queue lock over a driver
// call. A fixed remote binding can reserve a range before publication.
static ncclResult_t addSlab(ncclBufferArena* a, size_t requested, const char* reason,
                            ncclPoolLease* first = nullptr, size_t length = 0) {
  const size_t offset = a->resident.load(std::memory_order_relaxed);
  if (!requested || requested > a->extent - offset) return ncclSystemError;
  const size_t bytes = DIVUP(requested, a->granularity) * a->granularity;
  const auto kind = a->privateBytes ? ncclPrepareNet : ncclPreparePhysical;
  ncclBufferReservation reservation(*a->preparation, {kind, bytes, 1, 0, 0, 1});
  if (!reservation.grow) return ncclSystemError;
  std::unique_ptr<PoolSlab> p(new (std::nothrow) PoolSlab);
  if (!p || !p->storage.init(offset, bytes)) return ncclSystemError;
  CUdeviceptr addr = a->base + offset;
  CUmemAccessDesc access = {};
  access.location = a->prop.location;
  access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  ncclResult_t result;
  uint64_t mappedNs, start = a->trace ? clockNano() : 0;
  CUCHECK(cuMemCreate(&p->handle, bytes, &a->prop, 0));
  uint64_t created = a->trace ? clockNano() : 0;
  CUCHECKGOTO(cuMemMap(addr, bytes, 0, p->handle, 0), result, release);
  CUCHECKGOTO(cuMemSetAccess(addr, bytes, &access, 1), result, unmap);
  mappedNs = a->trace ? clockNano() - created : 0;
  reservation.attach(p->allocation);
  p->storage.id = p->allocation.id;
  if (first && !p->storage.tryRange(length, ncclPhysicalBuffer::quantum, first)) {
    result = ncclInternalError;
    p->allocation.retire();
    goto unmap;
  }
  p->record = ncclBufferRegister(a->manager, reinterpret_cast<char*>(addr), bytes, ncclBufferPhysical,
                                 -1, -1, -1, -1, p.get());
  p->allocation.publish();
  INFO(NCCL_ALLOC, "DEVICE_POOL event=grow id=%llu offset=%zu bytes=%zu resident=%zu reason=%s private=%d "
       "create_ns=%llu map_ns=%llu",
       (unsigned long long)p->allocation.id, offset, bytes, offset + bytes, reason, int(a->privateBytes != 0),
       (unsigned long long)(created - start), (unsigned long long)mappedNs);
  if (a->trace) {
    p->storage.trace = traceLease;
    if (first) traceLease(*first, true);
  }
  p->next = a->first.load(std::memory_order_relaxed);
  a->first.store(p.release(), std::memory_order_release);
  a->resident.store(offset + bytes, std::memory_order_release);
  return ncclSuccess;
unmap:
  (void)CUPFN(cuMemUnmap)(addr, bytes);
release:
  (void)CUPFN(cuMemRelease)(p->handle);
  return result;
}

void ncclPoolNeedView(ncclPoolClient* c) {
  if (!c || !c->domain || c->domain->requested.load(std::memory_order_relaxed)) return;
  if (!c->domain->requested.exchange(true, std::memory_order_release))
    c->arena->newDomain.store(true, std::memory_order_release);
}

ncclResult_t ncclPoolPrepare(ncclBufferArena* a, size_t bytes, size_t largest) {
  if (!a || !largest || largest > bytes || bytes > a->extent) return ncclInvalidArgument;
  if (!a->privateBytes) {
    // A plan is a capacity hint. Replay may grow without another CPU plan.
    if (bytes <= a->floor.load(std::memory_order_relaxed) &&
        largest <= a->largest.load(std::memory_order_relaxed) &&
        !a->newDomain.load(std::memory_order_acquire)) return ncclSuccess;
    std::lock_guard<std::mutex> lock(a->mutex);
    if (a->newDomain.exchange(false, std::memory_order_acquire) || bytes > a->floor || largest > a->largest) {
      if (bytes > a->floor) a->floor = bytes;
      if (largest > a->largest) a->largest = largest;
      if (!a->prepare || bytes > a->prepareBytes ||
          (bytes == a->prepareBytes && largest > a->prepareWidth)) {
        a->prepareBytes = bytes;
        a->prepareWidth = largest;
      }
      a->prepare = true;
      a->work.notify_one();
    }
    return ncclSuccess;
  }
  // Endpoint-private callbacks cannot be moved to the context worker.
  const size_t stride = DIVUP(a->privateBytes, a->granularity) * a->granularity;
  const size_t count = DIVUP(bytes, a->privateBytes);
  if (a->resident.load(std::memory_order_acquire) / stride >= count) return ncclSuccess;
  std::lock_guard<std::mutex> guard(a->grow);
  while (a->resident.load(std::memory_order_relaxed) / stride < count)
    NCCLCHECK(addSlab(a, stride, "private"));
  return ncclSuccess;
}

static PoolSlab* claimAny(ncclBufferArena* a, size_t bytes, ncclPoolLease* out,
                          size_t align = ncclPhysicalBuffer::quantum) {
  for (auto* p = a->first.load(std::memory_order_acquire); p; p = p->next)
    if (p->storage.tryRange(bytes, align, out)) return p;
  return nullptr;
}

// Non-global plugins keep their previous registration and teardown contract.
ncclResult_t ncclPoolAcquire(ncclBufferArena* a, ncclPoolSlot* preferred, ncclPoolLease* out) {
  if (!a->privateBytes || out->slot) return ncclInternalError;
  if ((preferred && preferred->owner->tryAt(preferred, a->privateBytes, out)) ||
      claimAny(a, a->privateBytes, out, a->granularity)) return ncclSuccess;
  std::lock_guard<std::mutex> guard(a->grow);
  if (!claimAny(a, a->privateBytes, out, a->granularity))
    NCCLCHECK(addSlab(a, a->privateBytes, "private", out, a->privateBytes));
  return ncclSuccess;
}

ncclResult_t ncclPoolPinRange(ncclContextPages* pages, ncclBufferPreparation* prep, size_t bytes,
                             size_t align, uint64_t comm, ncclPoolPin* pin) {
  if (pin->lease.slot || !bytes || !align || bytes % align) return ncclInvalidArgument;
  ncclBufferArena* a = nullptr;
  char* base = nullptr;
  NCCLCHECK(ncclPoolOpen(pages, prep, 0, &a, &base));
  if (!a || align % ncclPhysicalBuffer::quantum) return ncclSuccess; // Native fallback before bind
  std::lock_guard<std::mutex> guard(a->grow);
  auto* p = claimAny(a, bytes, &pin->lease, align);
  if (!p) {
    NCCLCHECK(addSlab(a, bytes, "pin", &pin->lease, bytes));
    p = a->first.load();
  }
  p->storage.pinned.fetch_add(bytes, std::memory_order_relaxed);
  pin->ptr = base + pin->lease.slot->offset;
  pin->handle = p->handle;
  pin->offset = pin->lease.slot->offset - p->storage.offset;
  if (a->trace) traceUse(pin->lease, {bytes, comm, 0, NCCL_PROTO_SIMPLE}, "nvls");
  return ncclSuccess;
}

static bool tryReady(ncclPoolClient* c, size_t bytes, ncclPoolLease* out) {
  if (c->preferred && c->preferred->owner->tryAt(c->preferred, bytes, out)) return true;
  if (!c->domain) return claimAny(c->arena, bytes, out) != nullptr;
  for (auto* v = c->domain->views.load(std::memory_order_acquire); v; v = v->next) {
    if (v->slab->storage.tryRange(bytes, ncclPhysicalBuffer::quantum, out)) {
      c->preferred = out->slot;
      c->handle = v->handle;
      return true;
    }
  }
  return false;
}

// Only the worker adds a view. The endpoint remains alive through either
// its queued request or an explicit preparation reference.
static ncclResult_t registerSlab(ncclPoolClient* c, PoolSlab* p, void** out) {
  if (!c->domain) return ncclSuccess;
  auto* a = c->arena;
  auto* list = &c->domain->views;
  auto* v = list->load(std::memory_order_relaxed);
  while (v && v->slab != p) v = v->next;
  if (!v) {
    const auto& b = p->storage;
    void* handle = nullptr;
    const auto start = a->trace ? clockNano() : 0;
    NCCLCHECK(c->reg.create(c->reg.endpoint, reinterpret_cast<char*>(a->base + b.offset), b.bytes, &handle));
    const auto elapsed = a->trace ? clockNano() - start : 0;
    v = new PoolView{p, handle, list->load(std::memory_order_relaxed)};
    INFO(NCCL_ALLOC, "DEVICE_POOL event=view id=%llu dev=%d mode=%d send=%d bytes=%zu domain=%llu reg_ns=%llu",
         (unsigned long long)b.id, c->domain->dev, c->domain->mode, int(c->domain->send), b.bytes,
         (unsigned long long)c->domain->id, (unsigned long long)elapsed);
    list->store(v, std::memory_order_release);
  }
  if (out) *out = v->handle;
  return ncclSuccess;
}

// Count only whole FIFOs of the current width. Fixed views and the tails
// of incompatible slabs cannot absorb operations, even if resident is high.
static size_t capacityFor(ncclBufferArena* a, size_t stride) {
  size_t capacity = 0;
  for (auto* p = a->first.load(std::memory_order_acquire); p; p = p->next)
    capacity += p->storage.reusable(stride);
  return capacity;
}

static ncclResult_t serve(ncclPoolClient* c, unsigned pending, unsigned live, size_t demand) {
  auto* a = c->arena;
  const size_t bytes = c->request.bytes;
  if (tryReady(c, bytes, &c->ready)) return ncclSuccess;
  PoolSlab* p = claimAny(a, bytes, &c->ready);
  if (!p) {
    std::lock_guard<std::mutex> guard(a->grow);
    p = claimAny(a, bytes, &c->ready);
    if (!p) {
      const size_t unit = ncclPhysicalBuffer::quantum;
      const size_t stride = DIVUP(bytes, unit) * unit;
      // A miss can come from a different protocol, Comm, or a graph
      // replay. Bound the refill by measured pressure for this width.
      unsigned work = std::max(pending, unsigned(std::min<size_t>(live, demand / stride)));
      unsigned n = unsigned(std::min<size_t>(live, capacityFor(a, stride) / stride));
      unsigned batch = ncclPoolBatch(n, work, pending, live);
      ncclResult_t rc = addSlab(a, stride * batch, "pressure", &c->ready, bytes);
      if (rc != ncclSuccess && batch > 1) rc = addSlab(a, stride, "single", &c->ready, bytes);
      if (rc != ncclSuccess) return rc;
      p = a->first.load();
    }
  }
  auto rc = registerSlab(c, p, &c->handle);
  if (rc != ncclSuccess) c->ready.retire(); // No grant has been published.
  else c->preferred = c->ready.slot;
  return rc;
}

static void prepareLoop(ncclBufferArena* a) {
  const bool attached = CUPFN(cuCtxSetCurrent)(a->context) == CUDA_SUCCESS;
  std::unique_lock<std::mutex> lock(a->mutex);
  uint64_t epoch = 0;
  for (;;) {
    a->work.wait(lock, [a]{ return a->stopping || a->head || a->prepare; });
    if (a->stopping && !a->head) break;
    if (a->prepare && !a->stopping) {
      a->prepare = false;
      const size_t target = a->prepareBytes, largest = a->prepareWidth;
      lock.unlock();
      if (attached) {
        std::lock_guard<std::mutex> guard(a->grow);
        const auto unit = ncclPhysicalBuffer::quantum;
        const size_t stride = DIVUP(largest, unit) * unit;
        const size_t capacity = capacityFor(a, stride);
        if (capacity < target)
          (void)addSlab(a, DIVUP(target - capacity, stride) * stride, "plan");
      }
      lock.lock();
      // Prime one view per compatible active domain. Yield to real misses.
      // Never traverse an endpoint list across unlock. A later client or
      // different network domain can still obtain a view on a true miss.
      ++epoch;
      while (attached && !a->stopping && !a->head) {
        auto* anchor = a->members;
        while (anchor && (!anchor->domain || anchor->domain->primed == epoch ||
                          !anchor->domain->requested.load(std::memory_order_acquire)))
          anchor = anchor->member;
        if (!anchor) break;
        anchor->domain->primed = epoch;
        a->priming = anchor;
        lock.unlock();
        size_t covered = 0;
        for (auto* p = a->first.load(std::memory_order_acquire); p && covered < target; p = p->next) {
          if (p->storage.reusable(largest) == 0) continue;
          if (registerSlab(anchor, p, nullptr) != ncclSuccess) break;
          covered += p->storage.reusable(largest);
        }
        lock.lock();
        a->priming = nullptr;
        a->drained.notify_all();
      }
      continue;
    }
    auto* c = a->head;
    a->head = c->next;
    if (!a->head) a->tail = nullptr;
    const unsigned pending = a->pending--, live = a->live;
    const size_t demand = a->prepareWidth == c->request.bytes ? a->prepareBytes : 0;
    lock.unlock();
    c->result = attached ? serve(c, pending, live, demand) : ncclUnhandledCudaError;
    lock.lock();
    c->done.store(true, std::memory_order_release);
    a->drained.notify_all();
  }
  lock.unlock();
  if (attached) (void)CUPFN(cuCtxSetCurrent)(nullptr);
}

ncclResult_t ncclPoolJoin(ncclBufferArena* a, int dev, int mode, bool send, ncclPoolRegistration reg,
                          ncclPoolClient** out) {
  if (a->privateBytes || (mode && (!reg.create || !reg.destroy))) return ncclInternalError;
  std::lock_guard<std::mutex> lock(a->mutex);
  PoolDomain* d = nullptr;
  if (mode) {
    d = a->domains;
    while (d && (d->dev != dev || d->mode != mode || d->send != send)) d = d->next;
    if (!d) {
      d = new PoolDomain;
      d->id = ++a->nextDomain;
      d->dev = dev;
      d->mode = mode;
      d->send = send;
      d->next = a->domains;
      a->domains = d;
    }
    ++d->refs;
  }
  auto* c = new ncclPoolClient;
  c->arena = a;
  c->domain = d;
  c->reg = reg;
  c->member = a->members;
  a->members = c;
  ++a->live;
  *out = c;
  return ncclSuccess;
}

ncclResult_t ncclPoolPoll(ncclPoolClient* c, const ncclPoolRequest& r, ncclPoolLease* out, void** mr) {
  auto* a = c->arena;
  if (out->slot || !r.bytes || r.bytes > a->extent) return ncclInternalError;
  if (c->queued) {
    if (!c->done.load(std::memory_order_acquire)) return ncclSuccess;
    if (c->request.bytes != r.bytes || c->request.protocol != r.protocol ||
        c->request.comm != r.comm || c->request.work != r.work) return ncclInternalError;
    c->queued = false;
    if (c->result != ncclSuccess) return c->result;
    *out = c->ready;
    c->ready = {};
  } else if (!tryReady(c, r.bytes, out)) {
    std::lock_guard<std::mutex> lock(a->mutex);
    if (a->trace) c->queuedAt = clockNano();
    c->request = r;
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
  if (a->trace) {
    traceUse(*out, r, c->domain ? (c->domain->send ? "tx" : "rx") : "copy",
             c->domain, c->queuedAt ? clockNano() - c->queuedAt : 0);
    c->queuedAt = 0;
  }
  if (mr) *mr = c->handle;
  return ncclSuccess;
}

ncclResult_t ncclPoolLeave(ncclPoolClient* c) {
  auto* a = c->arena;
  std::unique_lock<std::mutex> lock(a->mutex);
  auto** member = &a->members;
  while (*member != c) member = &(*member)->member;
  *member = c->member;
  a->drained.wait(lock, [a, c] {
    return a->priming != c && (!c->queued || c->done.load(std::memory_order_acquire));
  });
  // An unpublished request can retire. Never recycle a posted lease on abort.
  if (c->ready.slot) c->ready.retire();
  --a->live;
  auto* d = c->domain;
  ncclResult_t rc = ncclSuccess;
  if (d && --d->refs == 0) {
    auto** link = &a->domains;
    while (*link != d) link = &(*link)->next;
    *link = d->next;
    lock.unlock();
    for (auto* v = d->views.load(); v;) {
      auto* next = v->next;
      auto r = c->reg.destroy(c->reg.endpoint, v->handle);
      if (a->trace) INFO(NCCL_ALLOC, "DEVICE_POOL event=unview id=%llu domain=%llu status=%d",
                         (unsigned long long)v->slab->storage.id, (unsigned long long)d->id, int(r));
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
    size_t abandoned = 0;
    for (auto* p = a->first.load(); p;) {
      auto* next = p->next;
      auto& b = p->storage;
      abandoned += b.outstanding();
      if (CUPFN(cuMemUnmap)(a->base + b.offset, b.bytes) != CUDA_SUCCESS) WARN("Pool unmap failed");
      if (CUPFN(cuMemRelease)(p->handle) != CUDA_SUCCESS) WARN("Pool release failed");
      INFO(NCCL_ALLOC, "DEVICE_POOL event=free id=%llu bytes=%zu", (unsigned long long)b.id, b.bytes);
      ncclBufferUnregister(p->record);
      p->allocation.retire();
      delete p;
      p = next;
    }
    INFO(NCCL_ALLOC, "DEVICE_POOL event=destroy resident=%zu floor=%zu abandoned=%zu private=%d",
         a->resident.load(), a->floor.load(), abandoned, int(a->privateBytes != 0));
    if (CUPFN(cuMemAddressFree)(a->base, a->extent) != CUDA_SUCCESS) WARN("Pool VA release failed");
    delete a;
  }
}
#else
ncclResult_t ncclPoolOpen(ncclContextPages*, ncclBufferPreparation*, size_t, ncclBufferArena**, char**) {
  return ncclSuccess;
}
ncclResult_t ncclPoolJoin(ncclBufferArena*, int, int, bool, ncclPoolRegistration, ncclPoolClient**) {
  return ncclInternalError;
}
void ncclPoolNeedView(ncclPoolClient*) {}
ncclResult_t ncclPoolLeave(ncclPoolClient*) { return ncclInternalError; }
ncclResult_t ncclPoolPoll(ncclPoolClient*, const ncclPoolRequest&, ncclPoolLease*, void**) { return ncclInternalError; }
ncclResult_t ncclPoolPrepare(ncclBufferArena*, size_t, size_t) { return ncclInternalError; }
ncclResult_t ncclPoolAcquire(ncclBufferArena*, ncclPoolSlot*, ncclPoolLease*) { return ncclInternalError; }
ncclResult_t ncclPoolPinRange(ncclContextPages*, ncclBufferPreparation*, size_t, size_t, uint64_t, ncclPoolPin*) {
  return ncclSuccess;
}
void ncclPoolDestroy(ncclContextPages*) {}
#endif
