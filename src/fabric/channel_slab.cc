/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "fabric/channel_slab.h"
#include "comm.h"
#include "alloc.h"
#include "gdrwrap.h"
#include "strongstream.h"
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

namespace {
constexpr size_t kSlabAlign = 256;
constexpr size_t kControlSlabPageBytes = 2 * 1024 * 1024;
constexpr size_t kControlSlabChunkBytes = 4096;
constexpr int kControlSlabChunksPerPage = (int)(kControlSlabPageBytes / kControlSlabChunkBytes);
constexpr size_t kControlSlabMaxSubAllocBytes = 1024 * 1024;
constexpr size_t kGdrSlotBytes = 64;
constexpr int kGdrSlotsPerPage = (int)(GPU_PAGE_SIZE / kGdrSlotBytes);

inline size_t alignUp(size_t v, size_t a = kSlabAlign) {
  return (v + a - 1) & ~(a - 1);
}

struct ControlSlabDevPage {
  char* devBase = nullptr;
  bool used[kControlSlabChunksPerPage] = {};
  bool dirty[kControlSlabChunksPerPage] = {};
  uint16_t allocChunks[kControlSlabChunksPerPage] = {};
  struct ncclMemManager* ownerManager[kControlSlabChunksPerPage] = {};
  int totalUsedChunks = 0;
};

struct ControlSlabGdrPage {
  char* devBase = nullptr;
  void* hostMap = nullptr;
  size_t mapSize = GPU_PAGE_SIZE;
  ssize_t vaOffset = 0;
  gdr_mh_t mh = {};
  uint32_t pinFlags = 0;
  bool used[kGdrSlotsPerPage] = {};
  struct ncclMemManager* ownerManager[kGdrSlotsPerPage] = {};
  int totalUsedSlots = 0;
};
} // namespace

struct ncclControlSlabPool {
  std::mutex mutex;
  std::vector<ControlSlabDevPage*> devPages;
  std::vector<ControlSlabGdrPage*> gdrPages;
};

static ncclControlSlabPool* getOrCreatePool(struct ncclCudaContext* ctx) {
  if (ctx == nullptr) return nullptr;
  std::lock_guard<std::mutex> lock(ctx->fabricMutex);
  if (ctx->controlSlabPool == nullptr) {
    ctx->controlSlabPool = new (std::nothrow) ncclControlSlabPool();
  }
  return ctx->controlSlabPool;
}

static ncclResult_t allocDevLocked(struct ncclControlSlabPool* pool, void** outPtr, size_t bytes,
                                   size_t alignBytes, cudaStream_t stream, struct ncclMemManager* manager) {
  *outPtr = nullptr;
  if (bytes == 0) return ncclSuccess;
  int nChunks = (int)((bytes + kControlSlabChunkBytes - 1) / kControlSlabChunkBytes);
  if (nChunks <= 0 || nChunks > kControlSlabChunksPerPage) return ncclInternalError;

  ControlSlabDevPage* chosenPage = nullptr;
  int chosenStart = -1;

  for (ControlSlabDevPage* page : pool->devPages) {
    if (page == nullptr || page->devBase == nullptr) continue;
    if (kControlSlabChunksPerPage - page->totalUsedChunks < nChunks) continue;
    for (int start = 0; start <= kControlSlabChunksPerPage - nChunks; start++) {
      if (page->used[start]) continue;
      uintptr_t addr = (uintptr_t)(page->devBase + (size_t)start * kControlSlabChunkBytes);
      if ((addr & (alignBytes - 1)) != 0) continue;
      bool ok = true;
      for (int i = 1; i < nChunks; i++) {
        if (page->used[start + i]) {
          start += i;
          ok = false;
          break;
        }
      }
      if (ok) {
        chosenPage = page;
        chosenStart = start;
        break;
      }
    }
    if (chosenPage != nullptr) break;
  }

  if (chosenPage == nullptr) {
    ControlSlabDevPage* newPage = new (std::nothrow) ControlSlabDevPage();
    if (newPage == nullptr) return ncclSystemError;
    ncclResult_t ret = ncclCudaCalloc(&newPage->devBase, kControlSlabPageBytes, nullptr);
    if (ret != ncclSuccess || newPage->devBase == nullptr) {
      delete newPage;
      return ret != ncclSuccess ? ret : ncclSystemError;
    }
    for (int start = 0; start <= kControlSlabChunksPerPage - nChunks; start++) {
      uintptr_t addr = (uintptr_t)(newPage->devBase + (size_t)start * kControlSlabChunkBytes);
      if ((addr & (alignBytes - 1)) == 0) {
        chosenStart = start;
        break;
      }
    }
    if (chosenStart < 0) {
      (void)ncclCudaFree(newPage->devBase, nullptr);
      delete newPage;
      return ncclInternalError;
    }
    pool->devPages.push_back(newPage);
    chosenPage = newPage;
  }

  bool needsZero = false;
  for (int i = 0; i < nChunks; i++) {
    chosenPage->used[chosenStart + i] = true;
    if (chosenPage->dirty[chosenStart + i]) {
      needsZero = true;
      chosenPage->dirty[chosenStart + i] = false;
    }
  }
  chosenPage->allocChunks[chosenStart] = (uint16_t)nChunks;
  chosenPage->ownerManager[chosenStart] = manager;
  chosenPage->totalUsedChunks += nChunks;

  char* ptr = chosenPage->devBase + (size_t)chosenStart * kControlSlabChunkBytes;
  size_t allocBytes = (size_t)nChunks * kControlSlabChunkBytes;

  if (needsZero) {
    if (stream != nullptr) {
      cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
      CUDACHECK(cudaThreadExchangeStreamCaptureMode(&mode));
      cudaError_t memsetErr = cudaMemsetAsync(ptr, 0, allocBytes, stream);
      CUDACHECK(cudaThreadExchangeStreamCaptureMode(&mode));
      CUDACHECK(memsetErr);
    } else {
      cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
      CUDACHECK(cudaThreadExchangeStreamCaptureMode(&mode));
      cudaError_t memsetErr = cudaMemset(ptr, 0, allocBytes);
      CUDACHECK(cudaThreadExchangeStreamCaptureMode(&mode));
      CUDACHECK(memsetErr);
    }
  }

  if (manager != nullptr) {
    (void)ncclMemTrack(manager, ptr, allocBytes, 0, ncclCuMemHandleType, ncclMemPersist);
  }
  *outPtr = ptr;
  return ncclSuccess;
}

static bool freeDevLocked(struct ncclControlSlabPool* pool, void* ptr, struct ncclMemManager* manager) {
  if (pool == nullptr || ptr == nullptr) return false;
  char* cptr = (char*)ptr;
  for (size_t idx = 0; idx < pool->devPages.size(); idx++) {
    ControlSlabDevPage* page = pool->devPages[idx];
    if (page == nullptr || page->devBase == nullptr) continue;
    if (cptr >= page->devBase && cptr < page->devBase + kControlSlabPageBytes) {
      size_t diff = (size_t)(cptr - page->devBase);
      if (diff % kControlSlabChunkBytes != 0) return false;
      int start = (int)(diff / kControlSlabChunkBytes);
      int nChunks = page->allocChunks[start];
      if (nChunks <= 0) return true;
      struct ncclMemManager* trackedMgr = page->ownerManager[start] ? page->ownerManager[start] : manager;
      page->allocChunks[start] = 0;
      page->ownerManager[start] = nullptr;
      for (int i = 0; i < nChunks; i++) {
        page->used[start + i] = false;
        page->dirty[start + i] = true;
      }
      page->totalUsedChunks -= nChunks;
      if (trackedMgr != nullptr) {
        (void)ncclMemUntrackPersist(trackedMgr, ptr, (size_t)nChunks * kControlSlabChunkBytes);
      }
      if (page->totalUsedChunks <= 0) {
        (void)ncclCudaFree(page->devBase, nullptr);
        delete page;
        pool->devPages.erase(pool->devPages.begin() + idx);
      }
      return true;
    }
  }
  return false;
}

ncclResult_t ncclControlSlabAllocDev(struct ncclCudaContext* ctx, void** outPtr, size_t bytes,
                                     cudaStream_t stream, struct ncclMemManager* manager) {
  *outPtr = nullptr;
  if (bytes == 0) return ncclSuccess;
  struct ncclControlSlabPool* pool = getOrCreatePool(ctx);
  if (pool == nullptr || bytes > kControlSlabMaxSubAllocBytes) {
    char* fallback = nullptr;
    if (stream != nullptr) {
      NCCLCHECK(ncclCudaCallocAsync(&fallback, bytes, stream, manager, ncclMemPersist));
    } else {
      NCCLCHECK(ncclCudaCalloc(&fallback, bytes, manager, ncclMemPersist));
    }
    *outPtr = fallback;
    return ncclSuccess;
  }
  std::lock_guard<std::mutex> lock(pool->mutex);
  return allocDevLocked(pool, outPtr, bytes, kControlSlabChunkBytes, stream, manager);
}

ncclResult_t ncclControlSlabFreeDev(struct ncclCudaContext* ctx, void* ptr,
                                    struct ncclMemManager* manager) {
  if (ptr == nullptr) return ncclSuccess;
  if (ctx != nullptr && ctx->controlSlabPool != nullptr) {
    std::lock_guard<std::mutex> lock(ctx->controlSlabPool->mutex);
    if (freeDevLocked(ctx->controlSlabPool, ptr, manager)) {
      return ncclSuccess;
    }
  }
  return ncclCudaFree(ptr, manager);
}

ncclResult_t ncclControlSlabAllocGdr(struct ncclCudaContext* ctx, void** outHostPtr, void** outDevPtr,
                                     size_t bytes, void** outGdrHandle, struct ncclMemManager* manager,
                                     uint32_t pinFlags) {
  if (ctx == nullptr || bytes == 0 || bytes > 4096 || ncclGdrCopy == nullptr) return ncclInternalError;
  struct ncclControlSlabPool* pool = getOrCreatePool(ctx);
  if (pool == nullptr) return ncclSystemError;

  int nSlots = (int)((bytes + kGdrSlotBytes - 1) / kGdrSlotBytes);
  if (nSlots <= 0 || nSlots > kGdrSlotsPerPage) return ncclInternalError;

  std::lock_guard<std::mutex> lock(pool->mutex);
  int chosenPageIdx = -1;
  int chosenSlot = -1;

  for (size_t idx = 0; idx < pool->gdrPages.size(); idx++) {
    ControlSlabGdrPage* gpage = pool->gdrPages[idx];
    if (gpage == nullptr || gpage->hostMap == nullptr || gpage->pinFlags != pinFlags) continue;
    if (kGdrSlotsPerPage - gpage->totalUsedSlots < nSlots) continue;
    for (int s = 0; s <= kGdrSlotsPerPage - nSlots; s++) {
      if (gpage->used[s]) continue;
      bool ok = true;
      for (int i = 1; i < nSlots; i++) {
        if (gpage->used[s + i]) {
          s += i;
          ok = false;
          break;
        }
      }
      if (ok) {
        chosenPageIdx = (int)idx;
        chosenSlot = s;
        break;
      }
    }
    if (chosenPageIdx >= 0) break;
  }

  if (chosenPageIdx < 0) {
    void* devSlice = nullptr;
    NCCLCHECK(allocDevLocked(pool, &devSlice, GPU_PAGE_SIZE, GPU_PAGE_SIZE, nullptr, nullptr));
    uint64_t alignedAddr = (uint64_t)(uintptr_t)devSlice;
    gdr_mh_t mh = {};
    void* gdrMap = nullptr;
    ncclGdrInfo_t info = {};
    ncclResult_t ret = ncclGdrCudaMapAligned(alignedAddr, GPU_PAGE_SIZE, &mh, &gdrMap, &info, pinFlags);
    if (ret != ncclSuccess) {
      (void)freeDevLocked(pool, devSlice, nullptr);
      return ret;
    }
    ControlSlabGdrPage* gpage = new (std::nothrow) ControlSlabGdrPage();
    if (gpage == nullptr) {
      (void)ncclGdrCudaUnmapPointer(mh, gdrMap, GPU_PAGE_SIZE);
      (void)freeDevLocked(pool, devSlice, nullptr);
      return ncclSystemError;
    }
    gpage->devBase = (char*)devSlice;
    gpage->hostMap = gdrMap;
    gpage->mapSize = GPU_PAGE_SIZE;
    gpage->vaOffset = (ssize_t)(info.va - alignedAddr);
    gpage->mh = mh;
    gpage->pinFlags = pinFlags;

    int freeIdx = -1;
    for (size_t idx = 0; idx < pool->gdrPages.size(); idx++) {
      if (pool->gdrPages[idx] == nullptr) {
        freeIdx = (int)idx;
        break;
      }
    }
    if (freeIdx >= 0) {
      pool->gdrPages[freeIdx] = gpage;
      chosenPageIdx = freeIdx;
    } else {
      pool->gdrPages.push_back(gpage);
      chosenPageIdx = (int)pool->gdrPages.size() - 1;
    }
    chosenSlot = 0;
  }

  ControlSlabGdrPage* gpage = pool->gdrPages[chosenPageIdx];
  for (int i = 0; i < nSlots; i++) gpage->used[chosenSlot + i] = true;
  gpage->ownerManager[chosenSlot] = manager;
  gpage->totalUsedSlots += nSlots;

  size_t slotOffset = (size_t)chosenSlot * kGdrSlotBytes;
  char* hostPtr = (char*)gpage->hostMap + gpage->vaOffset + slotOffset;
  char* devPtr = gpage->devBase + gpage->vaOffset + slotOffset;
  size_t allocBytes = (size_t)nSlots * kGdrSlotBytes;

  memset(hostPtr, 0, allocBytes);
  wc_store_fence();

  gdr_mem_desc_t* md = nullptr;
  NCCLCHECK(ncclCalloc(&md, 1));
  md->gdrDevMem = devPtr;
  md->gdrMap = hostPtr;
  md->gdrMapSize = allocBytes;
  md->gdrOffset = gpage->vaOffset + slotOffset;
  md->gdrMh = gpage->mh;
  md->slabCtx = ctx;
  md->slabPinFlags = pinFlags;
  md->slabPageIdx = chosenPageIdx;
  md->slabSlotIdx = chosenSlot;
  md->slabSlotCount = nSlots;

  if (manager != nullptr) {
    (void)ncclMemTrack(manager, devPtr, allocBytes, 0, ncclCuMemHandleType, ncclMemPersist);
  }

  *outHostPtr = hostPtr;
  if (outDevPtr) *outDevPtr = devPtr;
  *outGdrHandle = md;
  return ncclSuccess;
}

ncclResult_t ncclControlSlabFreeGdr(void* gdrHandle, struct ncclMemManager* manager) {
  gdr_mem_desc_t* md = (gdr_mem_desc_t*)gdrHandle;
  if (md == nullptr) return ncclSuccess;
  struct ncclCudaContext* ctx = md->slabCtx;
  if (ctx != nullptr && ctx->controlSlabPool != nullptr) {
    struct ncclControlSlabPool* pool = ctx->controlSlabPool;
    std::lock_guard<std::mutex> lock(pool->mutex);
    if (md->slabPageIdx >= 0 && (size_t)md->slabPageIdx < pool->gdrPages.size()) {
      ControlSlabGdrPage* gpage = pool->gdrPages[md->slabPageIdx];
      if (gpage != nullptr) {
        struct ncclMemManager* trackedMgr =
          gpage->ownerManager[md->slabSlotIdx] ? gpage->ownerManager[md->slabSlotIdx] : manager;
        gpage->ownerManager[md->slabSlotIdx] = nullptr;
        for (int i = 0; i < md->slabSlotCount; i++) {
          gpage->used[md->slabSlotIdx + i] = false;
        }
        gpage->totalUsedSlots -= md->slabSlotCount;
        if (trackedMgr != nullptr) {
          (void)ncclMemUntrackPersist(trackedMgr, md->gdrDevMem, (size_t)md->slabSlotCount * kGdrSlotBytes);
        }
        if (gpage->totalUsedSlots <= 0) {
          (void)ncclGdrCudaUnmapPointer(gpage->mh, gpage->hostMap, gpage->mapSize);
          (void)freeDevLocked(pool, gpage->devBase, nullptr);
          delete gpage;
          pool->gdrPages[md->slabPageIdx] = nullptr;
        }
      }
    }
  }
  free(md);
  return ncclSuccess;
}

void ncclControlSlabPoolDestroy(struct ncclCudaContext* ctx) {
  if (ctx == nullptr || ctx->controlSlabPool == nullptr) return;
  struct ncclControlSlabPool* pool = ctx->controlSlabPool;
  ctx->controlSlabPool = nullptr;
  for (ControlSlabGdrPage* gpage : pool->gdrPages) {
    if (gpage != nullptr) {
      if (gpage->hostMap != nullptr) {
        (void)ncclGdrCudaUnmapPointer(gpage->mh, gpage->hostMap, gpage->mapSize);
      }
      delete gpage;
    }
  }
  for (ControlSlabDevPage* page : pool->devPages) {
    if (page != nullptr) {
      if (page->devBase != nullptr) {
        (void)ncclCudaFree(page->devBase, nullptr);
      }
      delete page;
    }
  }
  delete pool;
}

ncclResult_t ncclChannelSlabAlloc(struct ncclComm* comm) {
  static_assert(MAXCHANNELS <= 64, "ncclCommDevMetaSlab assumes MAXCHANNELS <= 64");
  if (comm->devMetaSlab != nullptr) return ncclSuccess;

  ncclResult_t ret = ncclSuccess;
  cudaStream_t deviceStream;
  NCCLCHECK(ncclStrongStreamAcquire(ncclCudaGraphNone(comm->config.graphUsageMode), &comm->sharedRes->deviceStream,
                                    /*concurrent=*/false, &deviceStream));

  // Sub-allocate sharedRes->devPeers[0..MAXCHANNELS-1] from the per-context ControlSlabPool
  // so it shares a single 2 MiB VMM page with devMetaSlab and nvlsDevPeersSlab.
  if (!comm->sharedRes->dynamicPeers && comm->sharedRes->devPeers[0] == nullptr) {
    size_t totalSharedPeers = (size_t)MAXCHANNELS * (size_t)comm->sharedRes->tpNRanks;
    NCCLCHECKGOTO(ncclControlSlabAllocDev(comm->context, (void**)&comm->sharedRes->devPeersSlab,
                                          totalSharedPeers * sizeof(struct ncclDevChannelPeer),
                                          deviceStream, comm->memManager),
                  ret, exit);
    for (int c = 0; c < MAXCHANNELS; c++) {
      comm->sharedRes->devPeers[c] = comm->sharedRes->devPeersSlab + (size_t)c * comm->sharedRes->tpNRanks;
    }
  }

  {
    struct ncclCommDevMetaSlab* slab = nullptr;
    NCCLCHECKGOTO(ncclCalloc(&slab, 1), ret, exit);

    const int nRanks = comm->nRanks;
    const int nPeers = nRanks + 1 /* CollNet */ + comm->localRanks /* NVLS */;
    slab->nPeersPerChannel = nPeers;

    size_t cursor = 0;
    slab->offCommAndChans = cursor;
    cursor = alignUp(cursor + sizeof(struct ncclKernelCommAndChannels));

    slab->offRankToLocalRank = cursor;
    cursor = alignUp(cursor + sizeof(int) * nRanks);

    if (comm->denseToUserRank != nullptr) {
      slab->offDenseToUserRank = cursor;
      cursor = alignUp(cursor + sizeof(int) * nRanks);
    }

    for (int c = 0; c < MAXCHANNELS; c++) {
      slab->offChanDevPeers[c] = cursor;
      cursor = alignUp(cursor + sizeof(struct ncclDevChannelPeer*) * nPeers);
    }
    for (int c = 0; c < MAXCHANNELS; c++) {
      slab->offChanRingUserRanks[c] = cursor;
      cursor = alignUp(cursor + sizeof(int) * nRanks);
    }
    slab->totalBytes = cursor;

    NCCLCHECKGOTO(ncclCalloc(&slab->hostStaging, slab->totalBytes), ret, fail_slab);
    NCCLCHECKGOTO(ncclControlSlabAllocDev(comm->context, (void**)&slab->devBase, slab->totalBytes,
                                          deviceStream, comm->memManager),
                  ret, fail_slab);
    comm->devMetaSlab = slab;
    goto exit;

  fail_slab:
    free(slab->hostStaging);
    free(slab);
  }

exit:
  NCCLCHECK(ncclStrongStreamRelease(ncclCudaGraphNone(comm->config.graphUsageMode), &comm->sharedRes->deviceStream,
                                    /*concurrent=*/false));
  return ret;
}

ncclResult_t ncclChannelSlabFlushToDevice(struct ncclComm* comm,
                                          const struct ncclKernelCommAndChannels* commAndChans,
                                          cudaStream_t deviceStream) {
  struct ncclCommDevMetaSlab* slab = comm->devMetaSlab;
  if (slab == nullptr || slab->hostStaging == nullptr) return ncclInternalError;

  const int nRanks = comm->nRanks;
  const int nPeers = slab->nPeersPerChannel;

  memcpy(slab->hostStaging + slab->offCommAndChans, commAndChans, sizeof(*commAndChans));
  memcpy(slab->hostStaging + slab->offRankToLocalRank, comm->rankToLocalRank, sizeof(int) * nRanks);
  if (comm->denseToUserRank != nullptr) {
    memcpy(slab->hostStaging + slab->offDenseToUserRank, comm->denseToUserRank, sizeof(int) * nRanks);
  }

  for (int c = 0; c < MAXCHANNELS; c++) {
    const struct ncclChannel* ch = &comm->channels[c];
    if (ch->id == -1) continue;
    if (ch->devPeersHostPtr != nullptr) {
      memcpy(slab->hostStaging + slab->offChanDevPeers[c], ch->devPeersHostPtr,
             sizeof(struct ncclDevChannelPeer*) * nPeers);
    }
    if (ch->ring.userRanks != nullptr) {
      memcpy(slab->hostStaging + slab->offChanRingUserRanks[c], ch->ring.userRanks, sizeof(int) * nRanks);
    }
  }

  NCCLCHECK(ncclCudaMemcpyAsync(slab->devBase, slab->hostStaging, slab->totalBytes, deviceStream));
  return ncclSuccess;
}

void ncclChannelSlabDestroyHost(struct ncclComm* comm) {
  if (comm->devMetaSlab != nullptr) {
    if (comm->devMetaSlab->devBase != nullptr) {
      (void)ncclControlSlabFreeDev(comm->context, comm->devMetaSlab->devBase, comm->memManager);
      comm->devMetaSlab->devBase = nullptr;
    }
    free(comm->devMetaSlab->hostStaging);
    comm->devMetaSlab->hostStaging = nullptr;
    free(comm->devMetaSlab);
    comm->devMetaSlab = nullptr;
  }
}
