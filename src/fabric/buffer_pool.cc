// SPDX-License-Identifier: Apache-2.0
#include "comm.h"
#include "alloc.h"
#include "fabric/buffer_manager.h"
#include "fabric/buffer_prepare.h"
#include "fabric/buffer_pool.h"
#include <memory>

// One memory class for now: device-local, RDMA-capable receive FIFOs.
// No queue pairs, registration handles or Comm pointers live here.
#if CUDART_VERSION >= 11030
struct PoolPage : ncclPoolSlot {
  CUmemGenericAllocationHandle handle;
  ncclPreparedPage allocation = {};
  PoolPage* next;
};

struct ncclBufferArena {
  ncclBufferArena* next;
  ncclBufferPreparation* preparation;
  CUmemAllocationProp prop = {};
  CUdeviceptr base;
  size_t bytes, stride, extent;
  std::mutex grow;
  std::atomic<PoolPage*> first{nullptr};
  std::atomic<unsigned> count{0};
};

ncclResult_t ncclPoolOpen(ncclContextPages* pages, ncclBufferPreparation* prep, size_t bytes,
                          ncclBufferArena** arena, char** base) {
  if (!pages || !prep || !bytes || !ncclCuMemEnable()) return ncclSuccess;
  std::lock_guard<std::mutex> guard(pages->mutex);
  auto* a = pages->arenas;
  while (a && a->bytes != bytes) a = a->next;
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
    a->bytes = bytes;
    a->stride = DIVUP(bytes, granularity) * granularity;
    // Reserve addresses only. Captured work always uses this base plus
    // the existing per-step FIFO offset, even after the arena grows.
    a->extent = props.totalGlobalMem / a->stride * a->stride;
    if (!a->extent || CUPFN(cuMemAddressReserve)(&a->base, a->extent, granularity, 0, 0) != CUDA_SUCCESS)
      return ncclSuccess; // No descriptor has been published. Use the native bank.
    a->preparation = prep;
    a->next = pages->arenas;
    pages->arenas = owner.release();
  }
  *arena = a;
  *base = reinterpret_cast<char*>(a->base);
  return ncclSuccess;
}

// Under grow only. No runtime allocator, default-stream memset or device
// synchronization while the kernel may be waiting for a proxy to post.
static ncclResult_t addPage(ncclBufferArena* a, ncclPoolLease* out) {
  const unsigned n = a->count.load(std::memory_order_relaxed);
  if (n >= a->extent / a->stride) return ncclSystemError;
  ncclBufferReservation reservation(*a->preparation, {ncclPrepareNet, a->stride, 1, 0, 0, 1});
  if (!reservation.grow) return ncclSystemError;
  std::unique_ptr<PoolPage> p(new PoolPage);
  p->offset = n * a->stride;
  CUdeviceptr addr = a->base + p->offset;
  CUmemAccessDesc access = {};
  access.location = a->prop.location;
  access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  ncclResult_t result;
  CUCHECK(cuMemCreate(&p->handle, a->stride, &a->prop, 0));
  CUCHECKGOTO(cuMemMap(addr, a->stride, 0, p->handle, 0), result, release);
  CUCHECKGOTO(cuMemSetAccess(addr, a->stride, &access, 1), result, unmap);
  reservation.attach(p->allocation);
  p->allocation.publish();
  if (out) *out = {p.get(), p->claim()};
  p->next = a->first.load(std::memory_order_relaxed);
  a->first.store(p.release(), std::memory_order_release);
  a->count.store(n + 1, std::memory_order_release);
  INFO(NCCL_ALLOC, "NET_POOL event=grow count=%u stride=%zu demand=%d", n + 1, a->stride, int(out != nullptr));
  return ncclSuccess;
unmap:
  (void)CUPFN(cuMemUnmap)(addr, a->stride);
release:
  (void)CUPFN(cuMemRelease)(p->handle);
  return result;
}

ncclResult_t ncclPoolPrepare(ncclBufferArena* a, unsigned count) {
  if (a->count.load(std::memory_order_acquire) >= count) return ncclSuccess;
  std::lock_guard<std::mutex> guard(a->grow);
  while (a->count.load(std::memory_order_relaxed) < count) NCCLCHECK(addPage(a, nullptr));
  return ncclSuccess;
}

static bool trySlot(ncclPoolSlot* slot, ncclPoolLease* out) {
  uint64_t g = slot->claim();
  if (!g) return false;
  *out = {slot, g};
  return true;
}

static bool tryPages(ncclBufferArena* a, ncclPoolLease* out) {
  for (auto* p = a->first.load(std::memory_order_acquire); p; p = p->next)
    if (trySlot(p, out)) return true;
  return false;
}

ncclResult_t ncclPoolAcquire(ncclBufferArena* a, ncclPoolSlot* preferred, ncclPoolLease* out) {
  if (out->slot) return ncclInternalError;
  if ((preferred && trySlot(preferred, out)) || tryPages(a, out)) return ncclSuccess;
  // Waiting for another proxy to return a slot can deadlock interdependent
  // collectives. Recheck under the growth lock before mapping another FIFO.
  std::lock_guard<std::mutex> guard(a->grow);
  if (tryPages(a, out)) return ncclSuccess;
  return addPage(a, out);
}

void ncclPoolDestroy(ncclContextPages* pages) {
  while (pages && pages->arenas) {
    auto* a = pages->arenas;
    pages->arenas = a->next;
    unsigned abandoned = 0;
    for (auto* p = a->first.load(); p;) {
      auto* next = p->next;
      abandoned += p->generation.load() & 1;
      if (CUPFN(cuMemUnmap)(a->base + p->offset, a->stride) != CUDA_SUCCESS) WARN("Pool unmap failed");
      if (CUPFN(cuMemRelease)(p->handle) != CUDA_SUCCESS) WARN("Pool release failed");
      p->allocation.retire();
      delete p;
      p = next;
    }
    INFO(NCCL_ALLOC, "NET_POOL event=destroy count=%u stride=%zu abandoned=%u", a->count.load(), a->stride, abandoned);
    if (CUPFN(cuMemAddressFree)(a->base, a->extent) != CUDA_SUCCESS) WARN("Pool VA release failed");
    delete a;
  }
}
#else
ncclResult_t ncclPoolOpen(ncclContextPages*, ncclBufferPreparation*, size_t, ncclBufferArena**, char**) {
  return ncclSuccess;
}
ncclResult_t ncclPoolPrepare(ncclBufferArena*, unsigned) { return ncclInternalError; }
ncclResult_t ncclPoolAcquire(ncclBufferArena*, ncclPoolSlot*, ncclPoolLease*) { return ncclInternalError; }
void ncclPoolDestroy(ncclContextPages*) {}
#endif
