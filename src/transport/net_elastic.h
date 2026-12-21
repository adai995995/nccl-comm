// SPDX-License-Identifier: Apache-2.0
#pragma once

// Included by net.cc after the NET FIFO definitions. The existing ordered
// FIFO remains the progress guarantee. Extra slices are never mandatory:
// the progress thread never waits for a driver call or for a new MR.
NCCL_PARAM(ElasticPool, "ELASTIC_POOL", 0);

#if CUDART_VERSION >= 11030 && defined(NCCL_OS_LINUX)
#include <condition_variable>
#include <chrono>
#include <pthread.h>

struct ncclElasticArena {
  // Address space only. At the ceiling further work uses normal ordering.
  static constexpr unsigned capacity = 256;
  CUmemAllocationProp prop = {};
  CUdeviceptr base = 0;
  size_t stride = 0;
  ncclNetFifoPage* first = nullptr;
  unsigned mapped = 0; // Only the worker appends. Service reads after drain.
  // Only the progress thread samples this owner while the root has
  // an issued ticket. It never uses a GPU step to return network rights.
  volatile uint64_t* gpuStep = nullptr;
  uint64_t endStep = 0;
  uint64_t diverted = 0; // Progress owner, read by service after drain.
  unsigned owners = 0, peakOwners = 0;
};

struct ncclElasticMr {
  ncclElasticMr* next;
  ncclNetFifoPage* page;
  void* handle;
};

struct ncclElasticBinding {
  ncclElasticWorker* worker;
  ncclElasticArena* arena;
  void* netComm;
  ncclTopoGdrMode gdr;
  bool dmaBuf;
  // Immutable list entries, published only after successful registration.
  std::atomic<ncclElasticMr*> ready{nullptr};
  std::atomic<unsigned> target{1};
  // On failure keep the usable subset and allow only larger requests to
  // retry. A failed optimization must not turn polling into an allocation loop.
  unsigned registered = 1;
  ncclElasticBinding* next = nullptr;
  bool pending = false;
};

struct ncclElasticWorker {
  ncclProxyState* state;
  CUcontext context;
  pthread_t thread;
  std::mutex mutex;
  std::condition_variable changed;
  ncclElasticBinding *first = nullptr, *last = nullptr;
  unsigned arenas = 0;
  bool stop = false;
};

static bool elasticMap(ncclProxyState* state, ncclElasticArena* arena, ncclNetFifoPage* page) {
  CUmemGenericAllocationHandle h;
  const size_t size = arena->stride;
  CUdeviceptr ptr = arena->base + size * arena->mapped;
  if (CUPFN(cuMemCreate)(&h, size, &arena->prop, 0) != CUDA_SUCCESS) return false;
  CUmemAccessDesc access = {};
  access.location = arena->prop.location;
  access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  bool mapped = CUPFN(cuMemMap)(ptr, size, 0, h, 0) == CUDA_SUCCESS;
  bool ok = mapped && CUPFN(cuMemSetAccess)(ptr, size, &access, 1) == CUDA_SUCCESS;
  if (ok && state->memManager)
    ok = ncclMemTrack(state->memManager, (void*)ptr, size, h, ncclCuMemHandleType, ncclMemPersist) == ncclSuccess;
  // The mapping retains the backing. Release only this creator's reference.
  CUCHECKIGNORE(cuMemRelease(h));
  if (!ok) {
    if (mapped) CUCHECKIGNORE(cuMemUnmap(ptr, size));
    return false;
  }
  page->base = (char*)ptr;
  ++arena->mapped;
  return true;
}

static ncclResult_t elasticRegister(ncclElasticBinding* b, ncclNetFifoPage* page, void** out) {
  auto* net = b->worker->state->ncclNet;
#if CUDA_VERSION >= 11070
  if (b->dmaBuf) {
    int fd;
    size_t size = page->bytes;
    ALIGN_SIZE(size, ncclOsGetPageSize());
    CUCHECK(cuMemGetHandleForAddressRange((void*)&fd, (CUdeviceptr)page->base, size,
                                         CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, getHandleForAddressRangeFlags(b->gdr)));
    auto ret = net->regMrDmaBuf(b->netComm, page->base, page->bytes, NCCL_PTR_CUDA, 0, fd, out);
    (void)close(fd);
    return ret;
  }
#endif
  return net->regMr(b->netComm, page->base, page->bytes, NCCL_PTR_CUDA, out);
}

static bool elasticGrow(ncclElasticBinding* b, unsigned target) {
  auto* state = b->worker->state;
  auto* arena = b->arena;
  auto* root = arena->first;
  auto* last = b->ready.load(std::memory_order_relaxed);
  auto* page = last ? last->page : root;
  while (b->registered < target) {
    if (!page->nextSlice) {
      ncclBufferReservation reserve(*state->bufferPreparation,
        {root->send ? ncclPrepareNetSend : ncclPrepareNet, root->bytes, 1, 0, 0, 1});
      if (!reserve.grow || arena->mapped >= ncclElasticArena::capacity) return false;
      ncclNetFifoPage* p = nullptr;
      if (ncclCalloc(&p, 1) != ncclSuccess) return false;
      if (!elasticMap(state, arena, p)) {
        free(p);
        return false;
      }
      p->send = root->send;
      p->bytes = root->bytes;
      p->channel = root->channel;
      p->producer = root->producer;
      p->poolLane = root->poolLane;
      reserve.attach(p->allocation);
      p->queue.epoch = p->allocation.id;
      if (state->bufferManager) {
        p->record = ncclBufferRegister(state->bufferManager, p->base, arena->stride,
                      p->send ? ncclBufferNetSharedSend : ncclBufferNetSharedRecv, p->channel, -1, 0, -1);
        if (p->record) ncclBufferRange(p->record, NCCL_PROTO_SIMPLE, p->base, p->bytes);
      }
      p->allocation.publish();
      page->nextSlice = p;
      INFO(NCCL_ALLOC, "ELASTIC grow page=%llu channel=%d send=%d slots=%u bytes=%zu",
           (unsigned long long)root->allocation.id, root->channel, int(root->send), arena->mapped, arena->stride);
    }
    page = page->nextSlice;
    auto* mr = new (std::nothrow) ncclElasticMr{last, page, nullptr};
    if (!mr) return false;
    if (elasticRegister(b, page, &mr->handle) != ncclSuccess) {
      delete mr;
      return false;
    }
    ++b->registered;
    b->ready.store(mr, std::memory_order_release);
    last = mr;
  }
  return true;
}

// One worker per proxy service. Never hold its mutex during VMM or IB work.
static void* elasticRun(void* arg) {
  auto* w = static_cast<ncclElasticWorker*>(arg);
  bool contextReady = CUPFN(cuCtxSetCurrent)(w->context) == CUDA_SUCCESS;
  std::unique_lock<std::mutex> lock(w->mutex);
  while (true) {
    w->changed.wait(lock, [w] { return w->stop || w->first; });
    if (!w->first) break;
    auto* b = w->first;
    w->first = b->next;
    if (!w->first) w->last = nullptr;
    for (;;) {
      const unsigned target = b->target.load(std::memory_order_relaxed);
      lock.unlock();
      auto begin = std::chrono::steady_clock::now();
      const bool ok = contextReady && elasticGrow(b, target);
      const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
                          std::chrono::steady_clock::now() - begin).count();
      INFO(NCCL_ALLOC, "ELASTIC %s page=%llu target=%u registered=%u worker_us=%lld",
           ok ? "ready" : "fallback", (unsigned long long)b->arena->first->allocation.id,
           target, b->registered, (long long)us);
      lock.lock();
      if (target == b->target.load(std::memory_order_relaxed)) break;
    }
    b->pending = false;
    w->changed.notify_all();
  }
  return nullptr;
}

void ncclNetRequestCapacity(ncclProxyConnection* conn, unsigned target) {
  auto* b = conn->elastic;
  if (!b) return;
  if (target > ncclElasticArena::capacity) target = ncclElasticArena::capacity;
  if (target <= b->target.load(std::memory_order_relaxed)) return;
  auto* w = b->worker;
  std::lock_guard<std::mutex> lock(w->mutex);
  if (target <= b->target.load(std::memory_order_relaxed)) return;
  b->target.store(target, std::memory_order_relaxed);
  if (b->pending) return;
  b->pending = true;
  b->next = nullptr;
  if (w->last) w->last->next = b;
  else w->first = b;
  w->last = b;
  w->changed.notify_all();
}

static void elasticStopIdle(ncclElasticWorker*& w) {
  if (w && !w->arenas) {
    {
      std::lock_guard<std::mutex> lock(w->mutex);
      w->stop = true;
      w->changed.notify_all();
    }
    pthread_join(w->thread, nullptr);
    delete w;
    w = nullptr;
  }
}

// Reserve a contiguous virtual FIFO bank once. Physical backing starts at
// one full FIFO per ordered role. No consumer ever observes unmapped space.
static bool elasticInit(ncclProxyState* state, ncclNetFifoPage* page, size_t bytes) {
  if (ncclParamElasticPool() != 1 || state->ncclNet != &ncclNetIb || !ncclCuMemEnable()) return false;
  auto* a = new (std::nothrow) ncclElasticArena;
  if (!a) return false;
  size_t gran = 0;
  a->prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  a->prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  a->prop.location.id = state->cudaDev;
  a->prop.requestedHandleTypes = ncclCuMemHandleType;
  a->prop.allocFlags.gpuDirectRDMACapable = 1;
  if (CUPFN(cuMemGetAllocationGranularity)(&gran, &a->prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS ||
      !gran || !bytes || bytes > SIZE_MAX / a->capacity - gran) {
    delete a;
    return false;
  }
  a->stride = ((bytes + gran - 1) / gran) * gran;
  size_t span = a->stride * a->capacity;
  if (CUPFN(cuMemAddressReserve)(&a->base, span, gran, 0, 0) != CUDA_SUCCESS) {
    delete a;
    return false;
  }
  auto*& w = state->elasticWorker;
  if (!w) {
    w = new (std::nothrow) ncclElasticWorker;
    if (w) {
      w->state = state;
      if (CUPFN(cuCtxGetCurrent)(&w->context) != CUDA_SUCCESS || !w->context ||
          pthread_create(&w->thread, nullptr, elasticRun, w)) {
        delete w;
        w = nullptr;
      }
    }
  }
  if (!w || !elasticMap(state, a, page)) {
    elasticStopIdle(w);
    CUCHECKIGNORE(cuMemAddressFree(a->base, span));
    delete a;
    return false;
  }
  ++w->arenas;
  a->first = page;
  page->arena = a;
  return true;
}

template<class R>
static void elasticBind(ncclProxyState* state, ncclProxyConnection* conn, R* res, void* netComm) {
  auto* arena = res->simple.view->arena;
  if (!arena) return;
  auto* b = new (std::nothrow) ncclElasticBinding;
  if (!b) return;
  b->arena = arena;
  b->worker = state->elasticWorker;
  b->netComm = netComm;
  b->dmaBuf = res->useDmaBuf;
  b->gdr = res->useGdr;
  conn->elastic = b;
}

// Called after the normal progress drain and before closing this netComm.
static ncclResult_t elasticUnbind(ncclProxyConnection* conn) {
  auto* b = conn->elastic;
  if (!b) return ncclSuccess;
  auto* w = b->worker;
  {
    std::unique_lock<std::mutex> lock(w->mutex);
    w->changed.wait(lock, [b] { return !b->pending; });
  }
  while (auto* mr = b->ready.load(std::memory_order_relaxed)) {
    NCCLCHECK(w->state->ncclNet->deregMr(b->netComm, mr->handle));
    b->ready.store(mr->next, std::memory_order_relaxed);
    delete mr;
  }
  conn->elastic = nullptr;
  delete b;
  return ncclSuccess;
}

static ncclResult_t elasticDestroy(ncclProxyState* state, ncclNetFifoPage* root) {
  auto* arena = root->arena;
  INFO(NCCL_ALLOC, "ELASTIC destroy page=%llu channel=%d send=%d slots=%u bytes=%zu diverted=%llu peak=%u active=%u",
       (unsigned long long)root->allocation.id, root->channel, int(root->send), arena->mapped, arena->stride,
       (unsigned long long)arena->diverted, arena->peakOwners, arena->owners);
  for (auto* p = root; p;) {
    auto* next = p->nextSlice;
    CUCHECK(cuMemUnmap((CUdeviceptr)p->base, arena->stride));
    if (state->memManager) NCCLCHECK(ncclMemUntrackPersist(state->memManager, p->base, arena->stride));
    if (p->record) ncclBufferUnregister(p->record);
    p->allocation.retire();
    if (p != root) free(p);
    p = next;
  }
  CUCHECK(cuMemAddressFree(arena->base, arena->stride * arena->capacity));
  delete arena;
  auto*& w = state->elasticWorker;
  --w->arenas;
  elasticStopIdle(w);
  return ncclSuccess;
}

// Called only on the progress thread. A waiter hidden behind the same
// connector's nextPeer cannot run here, so queue depth is not demand.
static void elasticSelect(ncclProxyArgs* args) {
  auto& waiter = args->fifoWaiter;
  auto* conn = args->subs[0].connection;
  auto* b = conn->elastic;
  if (!b || !waiter.queue || args->state != ncclProxyOpReady || args->fifoSelected ||
      waiter.queue->first == &waiter || !waiter.queue->slot.generation || !args->elasticStreamId ||
      waiter.queue->activeStream == args->elasticStreamId) return;
  if (args->pattern != ncclPatternRing && args->pattern != ncclPatternRingTwice &&
      args->pattern != ncclPatternPipelineFrom && args->pattern != ncclPatternPipelineTo) return;
  auto* a = b->arena;
  // Other connections may already have registered additional slices. A
  // connection must have a local MR for the exact chosen slice to use it.
  ncclElasticMr* available = nullptr;
  for (auto* mr = b->ready.load(std::memory_order_acquire); mr; mr = mr->next) {
    auto& q = mr->page->queue;
    if (q.slot.generation && q.activeStream == args->elasticStreamId) return;
    if (!q.first && !q.poisoned) available = mr;
  }
  if (!available) {
    // A synchronized stream can dispatch again before the proxy has
    // retired the previous NIC request. Queue behind that short tail
    // instead of permanently raising the high-water mark.
    if (a->gpuStep && *a->gpuStep >= a->endStep) return;
    ncclNetRequestCapacity(conn, a->owners + 1);
    return;
  }
  // The main FIFO is always available in its original order. Only an
  // unissued operation can move, never a posted request or a retry.
  waiter.queue->remove(&waiter);
  available->page->queue.append(&waiter);
  args->fifoSelected = available->page;
  args->fifoMr = available->handle;
  ++a->diverted;
}

static inline void elasticOwnership(ncclProxyArgs* args, bool acquire) {
  auto* b = args->subs[0].connection->elastic;
  if (!b) return;
  auto* a = b->arena;
  if (!args->fifoSelected) {
    auto& sub = args->subs[0];
    auto* resources = sub.connection->transportResources;
    a->gpuStep = !acquire ? nullptr : sub.connection->send ?
                   &static_cast<sendNetResources*>(resources)->recvMem->tail :
                   &static_cast<recvNetResources*>(resources)->sendMem->head;
    a->endStep = sub.base + sub.nsteps;
  }
  if (acquire) {
    args->fifoWaiter.queue->activeStream = args->elasticStreamId;
    if (++a->owners > a->peakOwners) a->peakOwners = a->owners;
  } else {
    --a->owners;
  }
}

#else
void ncclNetRequestCapacity(ncclProxyConnection*, unsigned) {}
static bool elasticInit(ncclProxyState*, ncclNetFifoPage*, size_t) { return false; }
template<class R>
static void elasticBind(ncclProxyState*, ncclProxyConnection*, R*, void*) {}
static ncclResult_t elasticUnbind(ncclProxyConnection*) { return ncclSuccess; }
static ncclResult_t elasticDestroy(ncclProxyState*, ncclNetFifoPage*) { return ncclInternalError; }
static void elasticSelect(ncclProxyArgs*) {}
static void elasticOwnership(ncclProxyArgs*, bool) {}
#endif

static inline ncclNetFifoPage* selectedFifo(ncclProxyArgs* args, ncclNetFifoPage* root) {
  return args->fifoSelected ? args->fifoSelected : root;
}

static inline ssize_t elasticOffset(ncclProxyArgs* args, ncclNetFifoPage* root, int slot, int stepSize) {
  uintptr_t bytes = (uintptr_t)selectedFifo(args, root)->base - (uintptr_t)root->base;
  return (ssize_t)(bytes + size_t(slot) * stepSize);
}
