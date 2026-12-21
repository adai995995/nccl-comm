/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2016-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "checks.h"
#include "comm.h"
#include "graph.h"
#include "utils.h"
#include "shmutils.h"
#include "p2p.h"
#include "p2p_recv_layout.h"
#include "transport.h"
#include "fabric/buffer_manager.h"
#include "fabric/p2p_pool.h"
#include "fabric/resource_registry.h"
#include "fabric/virtual_buffer.h"
#include "bootstrap.h"
#include "mem_manager.h"
#include "shm.h"
#include "register_inline.h"
#include <atomic>
#include <vector>

enum p2pType {
  P2P_DIRECT,
  P2P_INTERMEDIATE,
  P2P_IPC,
  P2P_CUMEM
};

struct ncclP2pBuff {
  void* directPtr;
  size_t size;
  ncclIpcDesc ipcDesc;
  int headerIndex; // One-based control slice, zero for a dedicated buffer.
  uint64_t generation; // Distinguish successive control pages at the same VA.
};

struct ncclP2pRecvReply {
  ncclP2pBuff data;
  ncclP2pBuff header;
};

struct ncclP2pRequest {
  size_t size;
  int refcount;
  int peerRank;
  bool directMap;
  int headerPeer; // One-based proxy-local peer ID. Never sent to the remote rank.
};

struct p2pConnectInfo {
  int rank;
  uint16_t read;
  uint8_t deferSimple; // Receiver omits SIMPLE from the original allocation.
  uint8_t poolChannel; // One-based channel for a pre-mapped slice, zero otherwise.
  struct ncclP2pBuff p2pBuff;
  // CE send and a direct cuMem receiver never use this field together.
  union {
    ncclShmIpcDesc_t desc;
    ncclP2pBuff recvHeader;
  };
};
static_assert(sizeof(struct p2pConnectInfo) <= CONNECT_SIZE, "p2pConnectInfo is too large");

struct p2pIpcExpInfo {
  ncclIpcDesc ipcDesc;
  bool legacyIpcCap;
  ncclIpcFd impFd;
  size_t size;
  uintptr_t offset;
};

struct p2pShm {
  struct ncclSendMem sendMem;
  struct ncclRecvMem recvMem;
};
struct p2pShmProxyInfo {
  // Shared memory between proxy and receiving GPU
  struct p2pShm* shm;
  struct p2pShm* devShm;
  ncclShmIpcDesc_t desc;

  // Intermediate step for sender
  struct ncclRecvMem* ceRecvMem;
  char* ceDevBuff;

  // Receiver buffer
  char* recvFifo;

  // Used by CE memcpy progress only
  uint64_t step;
  cudaStream_t stream;
  cudaEvent_t events[NCCL_STEPS];
};
static_assert(sizeof(p2pConnectInfo) <= CONNECT_SIZE, "P2P Connect info is too large");

// One mapping per remote control page. The owner VA alone is not unique across processes.
struct ncclP2pHeaderImport {
  ncclP2pHeaderImport* next;
  int peer;
  int refs;
  uint64_t generation;
  void* ownerBase;
  void* base;
};

struct ncclP2pSimplePage {
  ncclPreparedPage allocation;
  void* base;
  void* owner; // Imported pages validate all slices against the same exporter.
  size_t bytes;
  int refs;
  ncclBufferRecord* record;
  // Set only for pages held by a Fabric slot.
  ncclP2pSimplePage* next;
  int physicalPeer;
  bool imported;
  uint64_t channels;
  size_t slice;

  void retain() { ncclAtomicRefCountIncrement(&refs); }

  uint64_t readyChannels(int peer, bool send, size_t length) const {
    return physicalPeer == peer && imported == send && slice == length ? channels : 0;
  }
};

struct p2pResources {
  // Stable private protocol ranges, plus an optional separate SIMPLE view.
  ncclP2pRecvLayout<NCCL_NUM_PROTOCOLS> recvData;
  ncclVirtualBuffer<ncclP2pSimplePage> simple;
  bool deferred;
  ncclP2pHeaderImport* headerImport;
  enum p2pType type;
  union {
    struct ncclSendMem* sendDevMem;
    struct ncclRecvMem* recvDevMem;
  };
  void* sendMemIpc;
  int sendMemSameProc;
  void* recvMemIpc;
  int recvMemSameProc;
  // CE memcpy support
  struct p2pShmProxyInfo proxyInfo;
  struct p2pShm* shm;
  struct p2pShm* devShm;
  ncclShmIpcDesc_t desc;
};

// cuMem API support
struct p2pCuMemProxyInfo {
  struct ncclP2pBuff p2pBuff;
  p2pCuMemProxyInfo* next;
  p2pCuMemProxyInfo* recvHeader; // One control-page reference held by this data allocation.
  ncclBufferRecord* headerPage;
  int headerPeer;
  int refs;
};

#include <sys/types.h>

NCCL_PARAM(LegacyCudaRegister, "LEGACY_CUDA_REGISTER", 0);
#define NCCL_P2P_MAX_PHYSICAL_SEGMENTS 8192

/* Convert a PCI busId string into a local cudaDev device index (cf. CUDA_VISIBLE_DEVICES) */
static int busIdToCudaDev(int64_t busId) {
  int ndev;
  if (!CUDASUCCESS(cudaGetDeviceCount(&ndev))) return -1;
  for (int i = 0; i < ndev; i++) {
    char devBusIdStr[NVML_DEVICE_PCI_BUS_ID_BUFFER_SIZE];
    if (!CUDASUCCESS(cudaDeviceGetPCIBusId(devBusIdStr, NVML_DEVICE_PCI_BUS_ID_BUFFER_SIZE, i))) return -1;
    int64_t devBusId;
    NCCLCHECK(busIdToInt64(devBusIdStr, &devBusId));
    if (busId == devBusId) return i;
  }
  // BusId was not found in our locally visible CUDA devices
  return -1;
}

// CE memcpy support
NCCL_PARAM(P2pUseCudaMemcpy, "P2P_USE_CUDA_MEMCPY", 0);
static int useMemcpy = 0;
static void initCeOperation();

extern int64_t ncclParamMNNVLEnable();
#ifdef NCCL_P2P_CREDITS
extern int64_t ncclParamP2pSimpleGrant();
extern int64_t ncclParamP2pSimpleAlias();
NCCL_PARAM(P2pSimpleAliasDisjoint, "P2P_SIMPLE_ALIAS_DISJOINT", 0);
#endif

/* Determine if two peers can communicate through p2p */
ncclResult_t p2pCanConnect(int* ret, struct ncclComm* comm, struct ncclTopoGraph* graph, struct ncclPeerInfo* info1,
                           struct ncclPeerInfo* info2) {
  initCeOperation();

  // Check topology / p2p level.
  int intermediateRank;
  int isCrossClique;
  NCCLCHECK(ncclTopoCheckP2p(comm, comm->topo, info1->rank, info2->rank, ret, NULL, &intermediateRank, NULL,
                             &isCrossClique));
  if (*ret == 0) return ncclSuccess;
  if (intermediateRank != -1) {
    if (useMemcpy) *ret = 0;
    return ncclSuccess;
  }

  // Cross-clique MNNVL is preferred because its peer is absent from this rank's topology.
  if (!isCrossClique) {
    int useNet = 0;
    NCCLCHECK(ncclTopoCheckNet(comm->topo, info1->rank, info2->rank, &useNet));
    if (useNet) {
      *ret = 0;
      return ncclSuccess;
    }
  }

  if (info1->hostHash != comm->peerInfo[comm->rank].hostHash || info1->hostHash != info2->hostHash) {
    // If either peer is non-local then we are done.
    return ncclSuccess;
  }

  // Convert the peer's busId into a local cudaDev index (cf. CUDA_VISIBLE_DEVICES)
  int cudaDev1 = busIdToCudaDev(info1->busId);
  int cudaDev2 = busIdToCudaDev(info2->busId);
  if (cudaDev1 == -1 || cudaDev2 == -1) {
#if CUDART_VERSION >= 10010
    // CUDA 10.1 and later can use P2P with invisible devices.
    return ncclSuccess;
#else
    // Peer's CUDA device is not visible in this process : we can't communicate with it.
    *ret = 0;
    return ncclSuccess;
#endif
  }

  // Check that CUDA can do P2P
  int p2p;
  if (cudaDev1 == cudaDev2) {
    // This is useful for multi-rank GPUs. cudaDeviceCanAccessPeer would indicate that it is not allowed.
    p2p = 1;
  } else if (!CUDASUCCESS(cudaDeviceCanAccessPeer(&p2p, cudaDev1, cudaDev2))) {
    INFO(NCCL_INIT | NCCL_P2P, "peer query failed between dev %d(=%lx) and dev %d(=%lx)", cudaDev1, info1->busId,
         cudaDev2, info2->busId);
    *ret = 0;
    return ncclSuccess;
  }

  // This will always fail when using NCCL_CUMEM_ENABLE=1
  if (p2p != 0 && !ncclCuMemEnable()) {
    // Cached result of the legacyIPC detection
    static int legacyIPC = -1;
    if (legacyIPC >= 0) {
      *ret = legacyIPC;
      return ncclSuccess;
    }
    // Check that legacy IPC support is available (WSL WAR)
    char* dummy;
    cudaIpcMemHandle_t ipc;
    NCCLCHECK(ncclCudaMalloc(&dummy, CUDA_IPC_MIN, comm->memManager, ncclMemOffload));
    if (!CUDASUCCESS(cudaIpcGetMemHandle(&ipc, dummy))) {
      INFO(NCCL_INIT | NCCL_P2P, "Legacy IPC not supported");
      *ret = 0;
    }
    NCCLCHECK(ncclCudaFree(dummy, comm->memManager));
    legacyIPC = *ret;
    return ncclSuccess;
  }

  if (p2p == 0) {
    INFO(NCCL_INIT | NCCL_P2P, "Could not enable P2P between dev %d(=%lx) and dev %d(=%lx)", cudaDev1, info1->busId,
         cudaDev2, info2->busId);
    *ret = 0;
    return ncclSuccess;
  }
  return ncclSuccess;
}

#define TRACE_DUMP_IPC(DEVIPC) \
  do { \
    unsigned long* devIpc = (unsigned long*)(DEVIPC); \
    TRACE(P2P, "IPC: %016lx %016lx %016lx %016lx", devIpc[0], devIpc[1], devIpc[2], devIpc[3]); \
    TRACE(P2P, "IPC: %016lx %016lx %016lx %016lx", devIpc[4], devIpc[5], devIpc[6], devIpc[7]); \
  } while (0)

#if CUDART_VERSION >= 11030
static ncclResult_t exportP2pHandle(ncclIpcDesc* desc, CUmemGenericAllocationHandle handle,
                                    CUmemAllocationHandleType type) {
  if (type == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
    // The peer obtains the file descriptor over UDS.
    memcpy(&desc->cuDesc.data, &handle, sizeof(handle));
  } else {
    CUCHECK(cuMemExportToShareableHandle(&desc->cuDesc, handle, type, 0));
  }
  return ncclSuccess;
}
#endif

// cuMem API support
ncclResult_t ncclP2pAllocateShareableBuffer(size_t size, int refcount, ncclIpcDesc* ipcDesc, void** ptr, int peerRank,
                                            struct ncclMemManager* manager, ncclMemType_t memtype,
                                            bool skipLegacyIpcExport) {
  if (ncclCuMemEnable()) {
#if CUDART_VERSION >= 11030
    CUmemAllocationHandleType type = ncclCuMemHandleType;

    // cuMem API support
    CUmemGenericAllocationHandle handle;
    NCCLCHECK(ncclCuMemAlloc(ptr, &handle, type, size, manager, memtype));
    if (manager != nullptr && peerRank >= 0 && memtype != ncclMemPersist) {
      NCCLCHECK(ncclDynMemMarkExportToPeer(manager, *ptr, peerRank));
    }
    NCCLCHECK(exportP2pHandle(ipcDesc, handle, type));
    if (refcount) {
      memcpy(&ipcDesc->memHandle, &handle, sizeof(handle));
      for (int r = 0; r < refcount; ++r) CUCHECK(cuMemRetainAllocationHandle(&handle, *ptr));
    }
#else
    return ncclInternalError;
#endif
  } else {
    // Allocate a CUDA buffer and generate an IPC handle for it
    NCCLCHECK(ncclCudaCalloc((char**)ptr, size, manager));
    // Intra-process P2P/direct mappings consume directPtr and do not need a
    // legacy IPC handle. Exporting one invalidates peer access on Windows MCDM.
    if (!skipLegacyIpcExport) {
      cudaError_t res = cudaIpcGetMemHandle(&ipcDesc->devIpc, *ptr);
      if (res != cudaSuccess) {
        WARN("cudaIpcGetMemHandle failed : %s", cudaGetErrorString(res));
        ncclCudaFree(*ptr, manager);
        CUDACHECK(res);
      }
    }
  }
  INFO_LOC(NCCL_P2P | NCCL_ALLOC, "Allocated shareable buffer %p size %zu ipcDesc %p", *ptr, size, ipcDesc);

  return ncclSuccess;
}

ncclResult_t ncclP2pFreeShareableBuffer(ncclIpcDesc* ipcDesc) {
  return ncclSuccess;
}

ncclResult_t ncclP2pImportShareableBuffer(struct ncclComm* comm, int peer, size_t size, ncclIpcDesc* ipcDesc,
                                          void** devMemPtr, void* ownerPtr, ncclMemType_t memType) {
  if (ncclCuMemEnable()) {
#if CUDART_VERSION >= 11030
    // cuMem API support
    CUdeviceptr dptr = 0;
    CUmemAllocationHandleType type = ncclCuMemHandleType;
    CUmemGenericAllocationHandle handle;
    ncclCuDesc* cuDesc = &ipcDesc->cuDesc;
    CUmemAllocationProp prop = {};
    size_t granularity = 0;

    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.requestedHandleTypes = type;
    prop.location.id = comm->cudaDev;
    CUCHECK(cuMemGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    ALIGN_SIZE(size, granularity);

    // Import and map the remote memory descriptor to the local GPU
    if (type == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
      // UDS fd support
      ncclIpcFd fd = NCCL_INVALID_IPC_FD;
      // Send cuMem handle to remote for conversion to an fd
      NCCLCHECK(ncclProxyClientGetFdBlocking(comm, peer, &cuDesc->data, &fd));
      INFO(NCCL_P2P, "UDS converted handle 0x%lx to fd %lld on remote peer %d", *(uint64_t*)&cuDesc->data,
           (long long)fd, peer);
      ncclResult_t ret = ncclSuccess;
      CUCHECKGOTO(cuMemImportFromShareableHandle(&handle, (void*)(uintptr_t)fd, type), ret, closeFd);
    closeFd:
      SYSCHECK(ncclIpcFdClose(fd), "close");
      NCCLCHECK(ret);
    } else {
      CUCHECK(cuMemImportFromShareableHandle(&handle, cuDesc, type));
    }
    CUCHECK(cuMemAddressReserve(&dptr, size, /* alignment */ 0, /* addr */ 0, /* flags */ 0));
    CUCHECK(cuMemMap(dptr, size, /* offset */ 0, handle, /* flags */ 0));

    TRACE(NCCL_P2P, "Imported shareable buffer size %zu handle 0x%llx dptr %p", size, handle, (void*)dptr);

    // Allow access by the local GPU
    CUmemAccessDesc accessDesc = {};
    accessDesc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    accessDesc.location.id = comm->cudaDev;
    accessDesc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    CUCHECK(cuMemSetAccess(dptr, size, &accessDesc, 1));
    TRACE(NCCL_P2P, "Set Access for %p size %zu on dev %d", (void*)dptr, size, accessDesc.location.id);

    *devMemPtr = (void*)dptr;

    // Track imported buffer
    NCCLCHECK(ncclMemTrackImportFromPeer(comm->memManager, (void*)dptr, size, handle, type, memType, peer,
                                         comm->peerInfo[peer].cudaDev, ownerPtr));
#else
    return ncclInternalError;
#endif
  } else {
    // Legacy CUDA IPC
    CUDACHECK(cudaIpcOpenMemHandle(devMemPtr, ipcDesc->devIpc, cudaIpcMemLazyEnablePeerAccess));
  }

  INFO_LOC(NCCL_P2P, "Imported shareable buffer device %d size %zu ptr %p", comm->cudaDev, size, *devMemPtr);

  return ncclSuccess;
}

// Setting this to non zero causes P2P to use Reads rather than Writes
NCCL_PARAM(P2pReadEnable, "P2P_READ_ENABLE", -2);
NCCL_PARAM(P2pDirectDisable, "P2P_DIRECT_DISABLE", 0);

#define P2P_SAME_PID(MYINFO, PEERINFO) \
  ((MYINFO->hostHash == PEERINFO->hostHash) && (MYINFO->pidHash == PEERINFO->pidHash))

static ncclResult_t p2pGetInfo(struct ncclComm* comm, struct ncclPeerInfo* info1, struct ncclPeerInfo* info2, int* read,
                               int* intermediateRank) {
  int p2p;
  // Queries the topology to see if the GPUs are Ampere and
  // connected via NVLink, if so we enable P2P Read by default
  NCCLCHECK(ncclTopoCheckP2p(comm, comm->topo, info1->rank, info2->rank, &p2p, read, intermediateRank, NULL));

  int readEnable = ncclParamP2pReadEnable();
  if (readEnable != -2) *read = readEnable;
  return ncclSuccess;
}

static ncclResult_t p2pMap(struct ncclComm* comm, struct ncclProxyConnector* proxyConn, struct ncclPeerInfo* myInfo,
                           struct ncclPeerInfo* peerInfo, struct ncclP2pBuff* p2pBuff, void** devMem, void** ipcPtr) {
  if (P2P_SAME_PID(myInfo, peerInfo)) {
    if (peerInfo->cudaDev != myInfo->cudaDev) {
      // Same PID different GPUs, enable P2P access
      if (!ncclCuMemEnable()) {
        // Legacy CUDA IPC
        cudaError_t err = cudaDeviceEnablePeerAccess(peerInfo->cudaDev, 0);
        if (err == cudaErrorPeerAccessAlreadyEnabled) {
          cudaGetLastError();
        } else if (err != cudaSuccess) {
          WARN("failed to peer with device %d(=%lx): %d %s", peerInfo->cudaDev, peerInfo->busId, err,
               cudaGetErrorString(err));
          return ncclInternalError;
        }
        *devMem = p2pBuff->directPtr;
        *ipcPtr = NULL;
      } else {
        // CUMEM -- cuMemSetAccess will be invoked by ncclCuMemAllocAddr
        // for intra-process ranks, we should map memHandle of the peers to increase refcount.
        // Otherwise, if peers abort and free the buffer, the rank can suffer invalid access.
        NCCLCHECK(ncclCuMemAllocAddr(devMem, &p2pBuff->ipcDesc.memHandle, p2pBuff->size));
        CUCHECK(cuMemRelease(p2pBuff->ipcDesc.memHandle));
        *ipcPtr = *devMem;

        // Track as imported peer memory for dynamic memory management.
        // Pass handle=0 since we already released the reference above; suspend shouldn't release again.
        NCCLCHECK(ncclMemTrackImportFromPeer(comm->memManager, *devMem, p2pBuff->size, 0, ncclCuMemHandleType,
                                             ncclMemOffload, peerInfo->rank, peerInfo->cudaDev, p2pBuff->directPtr));
      }
    } else {
      *devMem = p2pBuff->directPtr;
      *ipcPtr = NULL;
    }
  } else {
    // Different PID
    // Pass p2pBuff->directPtr as ownerPtr for P2P handle exchange during restore
    NCCLCHECK(ncclP2pImportShareableBuffer(comm, peerInfo->rank, p2pBuff->size, &p2pBuff->ipcDesc, devMem,
                                           p2pBuff->directPtr, ncclMemOffload));
    *ipcPtr = *devMem;
  }
  return ncclSuccess;
}

#ifdef NCCL_P2P_CREDITS
static_assert(offsetof(ncclSendMem, head) == 0 && offsetof(ncclSendMem, simpleGrant) == sizeof(uint64_t) &&
              offsetof(ncclSendMem, simpleBegin) == 2 * sizeof(uint64_t) &&
              offsetof(ncclSendMem, simpleTicket) == 3 * sizeof(uint64_t),
              "P2P grant must occupy the send header padding");
#endif
static constexpr int headersPerPage = CUDA_IPC_MIN / sizeof(ncclSendMem);
static_assert(CUDA_IPC_MIN % sizeof(ncclSendMem) == 0, "Invalid P2P control page layout");
static_assert(sizeof(ncclSendMem) == sizeof(ncclRecvMem), "Control pages require equal slot sizes");

static int headerPeerId(ncclComm* comm, int rank) {
  return comm->sharedRes->dynamicPeers ? comm->peerIds[rank] : comm->topParentRanks[rank];
}

static bool canSplitSimple(ncclComm* comm, ncclPeerInfo* me, ncclPeerInfo* peer, int read, int intermediate) {
  return !read && intermediate == -1 && !useMemcpy && !comm->MNNVL && ncclCuMemEnable() &&
         !P2P_SAME_PID(me, peer) && me->hostHash == peer->hostHash;
}

// The receiver chooses the layout. A sender must use the matching import even
// when another communicator created it with a different rank numbering.
static ncclResult_t bindPoolSlice(ncclComm* comm, int peer, int channel, bool send, p2pResources* r) {
  auto* shared = comm->sharedRes;
  if (!comm->peerInfo[comm->rank].p2pSimplePool || !shared->dynamicPeers || channel < 0 || channel >= MAXCHANNELS)
    return ncclSuccess;
  const int id = comm->peerIds[peer];
  const size_t bytes = comm->buffSizes[NCCL_PROTO_SIMPLE];
  std::lock_guard<std::mutex> lock(shared->p2pHeaderMutex);
  for (auto* p = shared->p2pPoolPages; p; p = p->next) {
    if (!(p->readyChannels(id, send, bytes) & (1ULL << channel))) continue;
    const size_t offset = ncclP2pPoolPlan::ordinal(p->channels, channel) * bytes;
    if (!r->simple.tryBind(p, offset, bytes)) return ncclInternalError;
    INFO(NCCL_ALLOC, "P2P_POOL bind peer=%d channel=%d send=%d offset=%zu", peer, channel, int(send), offset);
    break;
  }
  return ncclSuccess;
}

// Only the allocating proxy owns a record. The setup RPC carries an aligned size,
// so the read/write layout cannot in general be reconstructed from its request.
// Fill in the actual slices for a local owner once the service publishes setup.
static void describeP2pBuffer(ncclComm* comm, ncclProxyConnector* proxy, p2pConnectInfo* info,
                              int channel, int peer, int index) {
  if (!comm->proxyState->bufferManager || !proxy->initialized || !proxy->sameProcess || proxy->rank != comm->rank)
    return;
  ncclProxyConnection* connection = proxy->connection;
  if (!connection || COMPILER_ATOMIC_LOAD(&connection->state, std::memory_order_acquire) != connSetupDone ||
      !connection->sameProcess || connection->transport != TRANSPORT_P2P)
    return;
  auto* record = connection->p2pBuffer;
  if (!record) return; // Includes slices of an already registered control page.
  ncclBufferEndpoint(record, channel, headerPeerId(comm, peer), index);
  if (connection->send && useMemcpy) return; // CE staging layout is known to the proxy.
  char* base = static_cast<char*>(info->p2pBuff.directPtr);
  char* cursor = base;
  if (connection->send) cursor += sizeof(ncclSendMem);
  else if (!info->recvHeader.headerIndex) cursor += sizeof(ncclRecvMem);
  for (int p = 0; p < NCCL_NUM_PROTOCOLS; ++p) {
    // P2P Read places SIMPLE on the sender. All other slices belong to the receiver.
    if (info->deferSimple && p == NCCL_PROTO_SIMPLE) continue;
    if (bool(connection->send) != (info->read && p == NCCL_PROTO_SIMPLE)) continue;
    ncclBufferRange(record, p, cursor, comm->buffSizes[p]);
    cursor += comm->buffSizes[p];
  }
}

template<class Header>
static ncclResult_t importHeader(ncclComm* comm, int rank, ncclP2pBuff* buff, p2pResources* resources,
                                 Header** header) {
  if (buff->size != CUDA_IPC_MIN || !buff->generation || buff->headerIndex < 1 || buff->headerIndex > headersPerPage)
    return ncclInternalError;
  auto* shared = comm->sharedRes;
  const int peer = headerPeerId(comm, rank);
  std::lock_guard<std::mutex> lock(shared->p2pHeaderMutex);
  auto* page = shared->p2pHeaderImports;
  while (page && (page->peer != peer || page->ownerBase != buff->directPtr ||
                  page->generation != buff->generation))
    page = page->next;
  if (!page) {
    NCCLCHECK(ncclCalloc(&page, 1));
    ncclResult_t res = ncclP2pImportShareableBuffer(comm, rank, buff->size, &buff->ipcDesc, &page->base,
                                                    buff->directPtr, ncclMemOffload);
    if (res != ncclSuccess) {
      free(page);
      return res;
    }
    page->peer = peer;
    page->generation = buff->generation;
    page->ownerBase = buff->directPtr;
    page->next = shared->p2pHeaderImports;
    shared->p2pHeaderImports = page;
    INFO(NCCL_P2P, "P2P control page imported for peer %d", peer);
  }
  page->refs++;
  resources->headerImport = page;
  *header = static_cast<Header*>(page->base) + (buff->headerIndex - 1);
  return ncclSuccess;
}

static ncclResult_t releaseHeaderImport(ncclComm* comm, ncclP2pHeaderImport* page) {
  auto* shared = comm->sharedRes;
  {
    std::lock_guard<std::mutex> lock(shared->p2pHeaderMutex);
    if (--page->refs) return ncclSuccess;
    auto** link = &shared->p2pHeaderImports;
    while (*link != page) link = &(*link)->next;
    *link = page->next;
  }
  ncclResult_t res = ncclCudaFree(page->base, comm->memManager);
  free(page);
  return res;
}

/* Send: Create and return connect structures for this peer to connect to me */
ncclResult_t p2pSendSetup(struct ncclComm* comm, struct ncclTopoGraph* graph, struct ncclPeerInfo* myInfo,
                          struct ncclPeerInfo* peerInfo, struct ncclConnect* connectInfo, struct ncclConnector* send,
                          int channelId, int connIndex) {
  struct p2pResources* resources;
  struct ncclP2pRequest req;
  NCCLCHECK(ncclCalloc(&resources, 1));
  send->transportResources = resources;
  int useRead, intermediateRank;
  NCCLCHECK(p2pGetInfo(comm, myInfo, peerInfo, &useRead, &intermediateRank));
  if (useMemcpy) useRead = 0;

  static_assert(sizeof(struct p2pConnectInfo) <= sizeof(struct ncclConnect), "p2p Connect Info is too big");
  struct p2pConnectInfo* info = (struct p2pConnectInfo*)connectInfo;
  info->read = useRead;
  info->deferSimple = 0;
  info->poolChannel = 0;
  // For CollNet, use write for scatter-reduce (conn 1), read for broadcast-gather (conn 0)
  if (graph && connIndex == 1) info->read = 0;
  const char* useReadStr = info->read ? "/read" : "";

  int sendSize = sizeof(struct ncclSendMem);
  // For P2P Read the SIMPLE buffer is tagged on the end of the ncclSendMem structure
  if (info->read) sendSize += comm->buffSizes[NCCL_PROTO_SIMPLE];
  ALIGN_SIZE(sendSize, CUDA_IPC_MIN);

  if (intermediateRank == -1) {
    info->rank = myInfo->rank;
    if (P2P_SAME_PID(myInfo, peerInfo) && ncclParamP2pDirectDisable() == 0 && useMemcpy == 0) {
      resources->type = P2P_DIRECT;
      INFO(NCCL_INIT | NCCL_P2P, "Channel %02d/%01d : %d[%d] -> %d[%d] via P2P/direct pointer%s", channelId, connIndex,
           myInfo->rank, myInfo->nvmlDev, peerInfo->rank, peerInfo->nvmlDev, useReadStr);
    } else {
      // cuMem API support
      if (ncclCuMemEnable()) {
        resources->type = P2P_CUMEM;
        const char* MNNVL = comm->MNNVL ? "MNNVL" : "CUMEM";
        INFO(NCCL_INIT | NCCL_P2P, "Channel %02d/%01d : %d[%d] -> %d[%d] via P2P/%s%s%s", channelId, connIndex,
             myInfo->rank, myInfo->nvmlDev, peerInfo->rank, peerInfo->nvmlDev, MNNVL, useReadStr,
             useMemcpy ? "/CE" : "");
      } else {
        // Legacy CUDA IPC
        resources->type = P2P_IPC;
        INFO(NCCL_INIT | NCCL_P2P, "Channel %02d/%01d : %d[%d] -> %d[%d] via P2P/IPC%s%s", channelId, connIndex,
             myInfo->rank, myInfo->nvmlDev, peerInfo->rank, peerInfo->nvmlDev, useReadStr, useMemcpy ? "/CE" : "");
      }
    }
    send->conn.flags |= info->read ? NCCL_P2P_READ : NCCL_P2P_WRITE;
  } else {
    resources->type = P2P_INTERMEDIATE;
    info->rank = intermediateRank;
    INFO(NCCL_INIT | NCCL_P2P, "Channel %02d/%01d : %d[%d] -> %d[%d] via P2P/indirect/%d[%d]%s", channelId, connIndex,
         myInfo->rank, myInfo->nvmlDev, peerInfo->rank, peerInfo->nvmlDev, intermediateRank,
         comm->peerInfo[intermediateRank].nvmlDev, useReadStr);
  }

  memset(&req, '\0', sizeof(req));
  req.size = sendSize;
  // Only a direct, inter-process write has a pure sender control header.
  if (!info->read && !useMemcpy && resources->type == P2P_CUMEM && !comm->MNNVL &&
      !P2P_SAME_PID(myInfo, peerInfo)) {
    req.headerPeer = headerPeerId(comm, peerInfo->rank) + 1;
  }
  req.directMap = resources->type == P2P_DIRECT;
  req.refcount = 0;
  req.peerRank = peerInfo->rank;  // Track which peer will import this buffer
  if (P2P_SAME_PID((comm->peerInfo + info->rank), peerInfo) &&
      (comm->peerInfo[info->rank].cudaDev != peerInfo->cudaDev)) {
    req.refcount++;
  }
  if (P2P_SAME_PID((comm->peerInfo + info->rank), myInfo) && (comm->peerInfo[info->rank].cudaDev != myInfo->cudaDev)) {
    req.refcount++;
  }
  NCCLCHECK(ncclProxyConnect(comm, TRANSPORT_P2P, 1, info->rank, &send->proxyConn));
  if (useMemcpy) {
    NCCLCHECK(ncclProxyCallBlocking(comm, &send->proxyConn, ncclProxyMsgSetup, NULL, 0, &resources->proxyInfo,
                                    sizeof(struct p2pShmProxyInfo)));
    memcpy(&info->desc, &resources->proxyInfo.desc, sizeof(ncclShmIpcDesc_t));
  } else {
    NCCLCHECK(ncclProxyCallBlocking(comm, &send->proxyConn, ncclProxyMsgSetup, &req, sizeof(struct ncclP2pRequest),
                                    &info->p2pBuff, sizeof(struct ncclP2pBuff)));
    INFO(NCCL_ALLOC, "P2P_LINK connector=%p proxyConn=%p dir=send ownerBase=%p bytes=%zu slice=%d",
         send, send->proxyConn.connection, info->p2pBuff.directPtr, info->p2pBuff.size,
         info->p2pBuff.headerIndex);
    NCCLCHECK(p2pMap(comm, &send->proxyConn, myInfo, comm->peerInfo + info->rank, &info->p2pBuff,
                     (void**)&resources->sendDevMem, &resources->sendMemIpc));
    if (info->p2pBuff.headerIndex) resources->sendDevMem += info->p2pBuff.headerIndex - 1;
    resources->sendMemSameProc = P2P_SAME_PID(myInfo, (comm->peerInfo + info->rank));
  }
  describeP2pBuffer(comm, &send->proxyConn, info, channelId, peerInfo->rank, connIndex);

  return ncclSuccess;
}

/* Create and return connect structures for this peer to connect to me */
ncclResult_t p2pRecvSetup(struct ncclComm* comm, struct ncclTopoGraph* graph, struct ncclPeerInfo* myInfo,
                          struct ncclPeerInfo* peerInfo, struct ncclConnect* connectInfo, struct ncclConnector* recv,
                          int channelId, int connIndex) {
  struct p2pResources* resources;
  struct ncclP2pRequest req;
  NCCLCHECK(ncclCalloc(&resources, 1));
  recv->transportResources = resources;
  int useRead, intermediateRank;
  NCCLCHECK(p2pGetInfo(comm, myInfo, peerInfo, &useRead, &intermediateRank));

  static_assert(sizeof(struct p2pConnectInfo) <= sizeof(struct ncclConnect), "p2p Connect Info is too big");
  struct p2pConnectInfo* info = (struct p2pConnectInfo*)connectInfo;
  info->read = useRead;
  info->deferSimple = 0;
  info->poolChannel = 0;
  // For CollNet, use write for scatter-reduce (conn 1), read for broadcast-gather (conn 0)
  if (graph && connIndex == 1) info->read = 0;

  // Limit the split to local direct interprocess cuMem writes. Other layouts
  // retain the original memory, lifetime and registration contract.
  if (connIndex == 0 && canSplitSimple(comm, myInfo, peerInfo, info->read, intermediateRank)) {
#ifdef NCCL_P2P_CREDITS
    // An alias is a property of the prepared operation, never of the
    // generic connector. Leave its ordinary FIFO deferred for other users.
    const bool alias = graph == &comm->graphs[NCCL_ALGO_RING] && !comm->p2pRingPrivate &&
                       comm->channels[channelId].ringRecvSlice && comm->channels[channelId].ring.prev == peerInfo->rank;
#else
    constexpr bool alias = false;
#endif
    if (!alias) NCCLCHECK(bindPoolSlice(comm, peerInfo->rank, channelId, false, resources));
    if (resources->simple.view) info->poolChannel = channelId + 1;
    info->deferSimple = alias || comm->p2pSetupDefer || info->poolChannel;
    resources->deferred = info->deferSimple && !info->poolChannel;
  }
  // The receiver chooses the layout. Only the direct interprocess cuMem
  // write path uses a second descriptor. A P2P Read keeps SIMPLE on the sender.
  const bool split = canSplitSimple(comm, myInfo, peerInfo, info->read, intermediateRank);
  const int omitted = info->read || info->deferSimple ? NCCL_PROTO_SIMPLE : -1;
  if (!resources->recvData.prepare(comm->buffSizes, omitted, split ? 0 : sizeof(ncclRecvMem)))
    return ncclInvalidArgument;
  size_t recvSize = resources->recvData.used;
  if (!recvSize || recvSize > SIZE_MAX - (CUDA_IPC_MIN - 1)) return ncclInvalidArgument;
  ALIGN_SIZE(recvSize, CUDA_IPC_MIN);

  if (intermediateRank == -1) {
    info->rank = myInfo->rank;
    if (P2P_SAME_PID(myInfo, peerInfo) && ncclParamP2pDirectDisable() == 0 && useMemcpy == 0) {
      resources->type = P2P_DIRECT;
    } else {
      if (ncclCuMemEnable()) {
        // cuMem API support
        resources->type = P2P_CUMEM;
        TRACE(NCCL_INIT | NCCL_P2P, "Ring %02d : %d[%d] <- %d[%d] via P2P/CUMEM", channelId, myInfo->rank,
              myInfo->nvmlDev, peerInfo->rank, peerInfo->nvmlDev);
      } else {
        // Legacy CUDA IPC
        resources->type = P2P_IPC;
      }
    }
    recv->conn.flags |= info->read ? NCCL_P2P_READ : NCCL_P2P_WRITE;
  } else {
    resources->type = P2P_INTERMEDIATE;
    info->rank = intermediateRank;
  }

  memset(&req, '\0', sizeof(req));
  req.size = recvSize;
  if (split) req.headerPeer = headerPeerId(comm, peerInfo->rank) + 1;
  req.directMap = resources->type == P2P_DIRECT;
  req.refcount = 0;
  req.peerRank = peerInfo->rank;  // Track which peer will import this buffer
  if (P2P_SAME_PID((comm->peerInfo + info->rank), peerInfo) &&
      (comm->peerInfo[info->rank].cudaDev != peerInfo->cudaDev)) {
    req.refcount++;
  }
  if (P2P_SAME_PID((comm->peerInfo + info->rank), myInfo) && (comm->peerInfo[info->rank].cudaDev != myInfo->cudaDev)) {
    req.refcount++;
  }
  NCCLCHECK(ncclProxyConnect(comm, TRANSPORT_P2P, 0, info->rank, &recv->proxyConn));
  ncclP2pRecvReply reply = {};
  NCCLCHECK(ncclProxyCallBlocking(comm, &recv->proxyConn, ncclProxyMsgSetup, &req, sizeof(struct ncclP2pRequest),
                                  &reply, sizeof(reply)));
  info->p2pBuff = reply.data;
  info->recvHeader = reply.header;
  if (split != bool(info->recvHeader.headerIndex)) return ncclInternalError;

  INFO(NCCL_ALLOC, "P2P_LINK connector=%p proxyConn=%p dir=recv ownerBase=%p bytes=%zu slice=%d",
       recv, recv->proxyConn.connection, info->p2pBuff.directPtr, info->p2pBuff.size,
       info->p2pBuff.headerIndex);
  void* data = nullptr;
  NCCLCHECK(p2pMap(comm, &recv->proxyConn, myInfo, comm->peerInfo + info->rank, &info->p2pBuff,
                   &data, &resources->recvMemIpc));
  if (!resources->recvData.bind(data, info->p2pBuff.size)) return ncclInternalError;
  if (split) {
    // The allocating proxy is local to the receiving GPU.
    const auto& h = info->recvHeader;
    resources->recvDevMem = static_cast<ncclRecvMem*>(h.directPtr) + (h.headerIndex - 1);
    INFO(NCCL_ALLOC, "P2P control recv page=%p generation=%llu slot=%d data=%p",
         h.directPtr, (unsigned long long)h.generation, h.headerIndex, data);
  } else {
    resources->recvDevMem = static_cast<ncclRecvMem*>(data);
  }
  resources->recvMemSameProc = P2P_SAME_PID(myInfo, (comm->peerInfo + info->rank));
  describeP2pBuffer(comm, &recv->proxyConn, info, channelId, peerInfo->rank, connIndex);
  return ncclSuccess;
}

/* Connect/Send to this peer */
static ncclResult_t p2pSendConnect(struct ncclComm* comm, struct ncclConnect* connectInfo, int nranks, int rank,
                                   struct ncclConnector* send) {
  struct p2pResources* resources = (struct p2pResources*)send->transportResources;
  struct ncclRecvMem* remDevMem = NULL;
  struct p2pConnectInfo* info = (struct p2pConnectInfo*)connectInfo;

  void* data = nullptr;
  NCCLCHECK(p2pMap(comm, &send->proxyConn, comm->peerInfo + rank, comm->peerInfo + info->rank, &info->p2pBuff,
                   &data, &resources->recvMemIpc));
  resources->recvMemSameProc = P2P_SAME_PID((comm->peerInfo + rank), (comm->peerInfo + info->rank));
  const bool split = info->recvHeader.headerIndex != 0;
  const int omitted = info->read || info->deferSimple ? NCCL_PROTO_SIMPLE : -1;
  if (!resources->recvData.prepare(comm->buffSizes, omitted, split ? 0 : sizeof(ncclRecvMem)) ||
      !resources->recvData.bind(data, info->p2pBuff.size))
    return ncclInternalError;
  if (split) {
    if (info->read || useMemcpy || resources->recvMemSameProc) return ncclInternalError;
    NCCLCHECK(importHeader(comm, info->rank, &info->recvHeader, resources, &remDevMem));
  } else {
    remDevMem = static_cast<ncclRecvMem*>(data);
  }

  if (info->poolChannel) {
    NCCLCHECK(bindPoolSlice(comm, info->rank, info->poolChannel - 1, true, resources));
    if (!resources->simple.view) return ncclInternalError; // Receiver already committed to the pool.
  }
  resources->deferred = info->deferSimple && !info->poolChannel;
  for (int p = 0; p < NCCL_NUM_PROTOCOLS; p++) {
    if (info->deferSimple && p == NCCL_PROTO_SIMPLE) {
      auto& slot = send->conn.buffs[p];
      slot = nullptr; // A deferred connection is populated by ncclP2pPublishSimple.
      if (resources->simple.view && !resources->simple.publish(slot, comm->buffSizes[p])) return ncclInternalError;
    } else if (info->read && p == NCCL_PROTO_SIMPLE) {
      /* For P2P Read the SIMPLE buffer is local (ncclSendMem) */
      if (resources->sendDevMem == NULL) return ncclInternalError; // We should not use read + memcpy
      send->conn.buffs[p] = (char*)(resources->sendDevMem + 1);
    } else {
      send->conn.buffs[p] = resources->recvData.address(p);
    }
  }
  send->conn.stepSize = comm->buffSizes[NCCL_PROTO_SIMPLE] / NCCL_STEPS;

  if (useMemcpy) {
    send->conn.tail = &resources->proxyInfo.ceRecvMem->tail;
    send->conn.connFifo = resources->proxyInfo.ceRecvMem->connFifo;
    send->conn.head = &resources->proxyInfo.devShm->sendMem.head;
    // Send SIMPLE buff to proxy, and replace it by local buffer
    NCCLCHECK(ncclProxyCallBlocking(comm, &send->proxyConn, ncclProxyMsgConnect, &send->conn.buffs[NCCL_PROTO_SIMPLE],
                                    sizeof(void*), NULL, 0));
    send->conn.buffs[NCCL_PROTO_SIMPLE] = resources->proxyInfo.ceDevBuff;
  } else {
    send->conn.tail = &remDevMem->tail;
    send->conn.head = &resources->sendDevMem->head;
#ifdef NCCL_P2P_CREDITS
    send->conn.simpleGrantOffset = info->poolChannel ? offsetof(ncclSendMem, simpleGrant) : 0;
#endif
    send->conn.ptrExchange = &resources->sendDevMem->ptrExchange;
    send->conn.redOpArgExchange = resources->sendDevMem->redOpArgExchange;
  }
  // We must assign the proxyConn's proxyProgress property for proper checking at enqueue-time
  send->proxyConn.proxyProgress = p2pTransport.send.proxyProgress;
  return ncclSuccess;
}

/* Connect/Recv from this peer */
ncclResult_t p2pRecvConnect(struct ncclComm* comm, struct ncclConnect* connectInfo, int nranks, int rank,
                            struct ncclConnector* recv) {
  struct p2pResources* resources = (struct p2pResources*)recv->transportResources;
  struct p2pConnectInfo* info = (struct p2pConnectInfo*)connectInfo;

  struct ncclSendMem* remDevMem = NULL;

  if (useMemcpy) {
    // Attach to peer's SHM segment
    NCCLCHECK(ncclShmImportShareableBuffer(comm, info->rank, &info->desc, (void**)&resources->shm,
                                           (void**)&resources->devShm, &resources->desc));

    recv->conn.tail = &resources->devShm->recvMem.tail;
    recv->conn.head = &resources->devShm->sendMem.head;
  } else {
    if (info->p2pBuff.headerIndex) {
      NCCLCHECK(importHeader(comm, info->rank, &info->p2pBuff, resources, &remDevMem));
    } else {
      NCCLCHECK(p2pMap(comm, &recv->proxyConn, comm->peerInfo + rank, comm->peerInfo + info->rank, &info->p2pBuff,
                       (void**)&remDevMem, &resources->sendMemIpc));
      resources->sendMemSameProc = P2P_SAME_PID((comm->peerInfo + rank), (comm->peerInfo + info->rank));
    }

    struct ncclRecvMem* devMem = resources->recvDevMem;
    recv->conn.tail = &devMem->tail;
    recv->conn.head = &remDevMem->head;
#ifdef NCCL_P2P_CREDITS
    recv->conn.simpleGrantOffset = resources->simple.view ? offsetof(ncclSendMem, simpleGrant) : 0;
#endif
    recv->conn.ptrExchange = &remDevMem->ptrExchange;
    recv->conn.redOpArgExchange = remDevMem->redOpArgExchange;
  }
  recv->conn.stepSize = comm->buffSizes[NCCL_PROTO_SIMPLE] / NCCL_STEPS;

  for (int p = 0; p < NCCL_NUM_PROTOCOLS; p++) {
    if ((resources->deferred || resources->simple.view) && p == NCCL_PROTO_SIMPLE) {
      auto& slot = recv->conn.buffs[p];
      slot = nullptr; // A deferred connection is populated by ncclP2pPublishSimple.
      if (resources->simple.view && !resources->simple.publish(slot, comm->buffSizes[p])) return ncclInternalError;
    } else if (info->read && p == NCCL_PROTO_SIMPLE) {
      if (remDevMem == NULL) return ncclInternalError; // We should not use read + memcpy
      /* For P2P Read the SIMPLE buffer is remote (ncclSendMem) */
      recv->conn.buffs[p] = (char*)(remDevMem + 1);
    } else {
      recv->conn.buffs[p] = resources->recvData.address(p);
    }
  }
  // Record the receiver's published slice once. The send-side import
  // contributes no allocation to the sender's context.
  const auto& simple = resources->simple;
  if (simple.view && simple.view->allocation.published) {
    comm->context->resourceRegistry.bind(recv, simple.view->allocation.id, NCCL_PROTO_SIMPLE,
                                         simple.offset, simple.bytes);
  }
  return ncclSuccess;
}

bool ncclP2pCanRelease(ncclConnector* connector) {
  auto* r = static_cast<p2pResources*>(connector->transportResources);
  return !useMemcpy && r && r->type == P2P_CUMEM && !(r->sendMemSameProc && r->recvMemSameProc);
}

static ncclResult_t releaseSimplePage(ncclComm* comm, ncclP2pSimplePage* page) {
  if (!page || COMPILER_ATOMIC_SUB_FETCH(&page->refs, 1, std::memory_order_acq_rel) != 0) return ncclSuccess;
  ncclResult_t result = ncclCudaFree(page->base, comm->memManager);
  if (result == ncclSuccess) {
    page->allocation.retire();
    ncclBufferUnregister(page->record);
  }
  free(page);
  return result;
}

ncclResult_t p2pSendFree(struct ncclComm* comm, struct ncclConnector* send) {
  struct p2pResources* resources = (struct p2pResources*)send->transportResources;
  if (resources) {
    NCCLCHECK(releaseSimplePage(comm, resources->simple.detach()));
    if (resources->headerImport) NCCLCHECK(releaseHeaderImport(comm, resources->headerImport));
    if (ncclCuMemEnable()) {
      // cuMem API support
      if (resources->sendMemIpc) {
        if (resources->sendMemSameProc) {
          NCCLCHECK(ncclCuMemFreeAddr(resources->sendMemIpc, comm->memManager));
        } else {
          NCCLCHECK(ncclCudaFree(resources->sendMemIpc, comm->memManager));
        }
      }

      if (resources->recvMemIpc) {
        if (resources->recvMemSameProc) {
          NCCLCHECK(ncclCuMemFreeAddr(resources->recvMemIpc, comm->memManager));
        } else {
          NCCLCHECK(ncclCudaFree(resources->recvMemIpc, comm->memManager));
        }
      }
    } else {
      if (resources->sendMemIpc) CUDACHECK(cudaIpcCloseMemHandle(resources->sendMemIpc));
      if (resources->recvMemIpc) CUDACHECK(cudaIpcCloseMemHandle(resources->recvMemIpc));
    }
    free(resources);
  }
  return ncclSuccess;
}

ncclResult_t p2pRecvFree(struct ncclComm* comm, struct ncclConnector* recv) {
  struct p2pResources* resources = (struct p2pResources*)recv->transportResources;
  if (resources) {
    NCCLCHECK(releaseSimplePage(comm, resources->simple.detach()));
    if (resources->headerImport) NCCLCHECK(releaseHeaderImport(comm, resources->headerImport));
    if (ncclCuMemEnable()) {
      // cuMem API support
      if (resources->sendMemIpc) {
        if (resources->sendMemSameProc) {
          NCCLCHECK(ncclCuMemFreeAddr(resources->sendMemIpc, comm->memManager));
        } else {
          NCCLCHECK(ncclCudaFree(resources->sendMemIpc, comm->memManager));
        }
      }

      if (resources->recvMemIpc) {
        if (resources->recvMemSameProc) {
          NCCLCHECK(ncclCuMemFreeAddr(resources->recvMemIpc, comm->memManager));
        } else {
          NCCLCHECK(ncclCudaFree(resources->recvMemIpc, comm->memManager));
        }
      }
    } else {
      if (resources->sendMemIpc) CUDACHECK(cudaIpcCloseMemHandle(resources->sendMemIpc));
      if (resources->recvMemIpc) CUDACHECK(cudaIpcCloseMemHandle(resources->recvMemIpc));
    }
    if (useMemcpy) {
      NCCLCHECK(ncclShmIpcClose(&resources->desc));
    }
    free(resources);
  }
  return ncclSuccess;
}

// Match the mapped size for cuMem, including any device-specific rounding.
// For legacy allocations only the requested extent is known.
static size_t p2pBufferBytes(void* ptr, size_t requested) {
#if CUDART_VERSION >= 11030
  if (ncclCuMemEnable()) {
    size_t bytes = 0;
    if (CUPFN(cuMemGetAddressRange)(nullptr, &bytes, (CUdeviceptr)ptr) != CUDA_SUCCESS) return requested;
    return bytes;
  }
#endif
  return requested;
}

bool ncclP2pMissingSimple(const ncclConnector* connector) {
  if (connector->transportComm != &p2pTransport.recv && connector->transportComm != &p2pTransport.send) return false;
  auto* resources = static_cast<p2pResources*>(connector->transportResources);
  return resources && resources->deferred;
}

bool ncclP2pCheckFixedBuffer(const ncclConnector* connector, size_t bytes, bool* fixed) {
  const auto* r = static_cast<const p2pResources*>(connector->transportResources);
  *fixed = r && r->simple.view;
  return !*fixed || r->simple.matches(connector->conn.fixedBuffer<NCCL_PROTO_SIMPLE>(), bytes);
}

const void* ncclP2pSimpleOwner(const ncclConnector* connector) {
  auto* r = static_cast<p2pResources*>(connector->transportResources);
  return r ? r->simple.view : nullptr;
}

static ncclResult_t allocateSimplePage(ncclComm* comm, int peer, size_t slice, int count,
                                       ncclP2pBuff* buff, ncclP2pSimplePage** out,
                                       ncclMemType_t type = ncclMemOffload) {
  buff->size = slice * count;
  ncclP2pSimplePage* page = nullptr;
  NCCLCHECK(ncclCalloc(&page, 1));
  ncclResult_t ret = ncclP2pAllocateShareableBuffer(buff->size, 0, &buff->ipcDesc, &page->base,
                                                   peer, comm->memManager, type);
  if (ret != ncclSuccess) {
    if (page->base) ncclCudaFree(page->base, comm->memManager);
    free(page);
    return ret;
  }
  buff->directPtr = page->base;
  page->bytes = buff->size;
  page->refs = 1; // Creator reference. The slot may keep it after preparation.
  auto* manager = comm->context ? comm->context->bufferManager : nullptr;
  if (manager) {
    page->record = ncclBufferRegister(manager, page->base, p2pBufferBytes(page->base, buff->size),
                                       ncclBufferP2pRecv, -1, peer < 0 ? -1 : headerPeerId(comm, peer), 0, -1, page);
    if (page->record) {
      ncclBufferRange(page->record, NCCL_PROTO_SIMPLE, page->base, buff->size);
      if (count > 1 && !ncclBufferSplitRange(page->record, NCCL_PROTO_SIMPLE, slice))
        ncclBufferRecordError(manager);
    }
  }
  *out = page;
  return ncclSuccess;
}

static ncclResult_t importSimplePage(ncclComm* comm, int peer, ncclP2pBuff* buff, ncclP2pSimplePage** out,
                                       ncclMemType_t type = ncclMemOffload) {
  ncclP2pSimplePage* page = nullptr;
  NCCLCHECK(ncclCalloc(&page, 1));
  ncclResult_t ret = ncclP2pImportShareableBuffer(comm, peer, buff->size, &buff->ipcDesc, &page->base,
                                                 buff->directPtr, type);
  if (ret != ncclSuccess) {
    if (page->base) {
      if (type == ncclMemPersist) ncclCuMemFreeImported(page->base, comm->memManager);
      else ncclCudaFree(page->base, comm->memManager);
    }
    free(page);
    return ret;
  }
  page->owner = buff->directPtr;
  page->bytes = buff->size;
  *out = page;
  return ncclSuccess;
}

// A local ring can contain several physical neighbours. Announce at most one
// extra page per neighbour. Only the receiver chooses the physical offsets.
namespace {
struct PoolOffer {
  uint64_t channels;
  ncclP2pBuff buff;
};

struct PoolPeer {
  uint64_t recv = 0, send = 0, candidates = 0;
  unsigned bound = 0;
  ncclP2pSimplePage* pending = nullptr;
};

struct PoolSetup {
  ncclComm* comm;
  std::vector<PoolPeer> peers;
  bool active;

  explicit PoolSetup(ncclComm* c) : comm(c), peers(c->localRanks) {
    std::lock_guard<std::mutex> guard(c->sharedRes->p2pHeaderMutex);
    active = !c->sharedRes->p2pPoolPreparing;
    if (active) c->sharedRes->p2pPoolPreparing = true;
  }
  ~PoolSetup() {
    if (!active) return;
    for (auto& p : peers) if (p.pending) (void)releaseSimplePage(comm, p.pending);
    std::lock_guard<std::mutex> guard(comm->sharedRes->p2pHeaderMutex);
    comm->sharedRes->p2pPoolPreparing = false;
  }

  uint64_t existing(int peer, bool imported) {
    uint64_t mask = 0;
    const int id = comm->peerIds[peer];
    for (auto* p = comm->sharedRes->p2pPoolPages; p; p = p->next) {
      mask |= p->readyChannels(id, imported, comm->buffSizes[NCCL_PROTO_SIMPLE]);
    }
    return mask;
  }

  void publish(ncclP2pSimplePage* page, int peer, bool imported, uint64_t mask) {
    page->channels = mask;
    page->physicalPeer = comm->peerIds[peer];
    page->slice = comm->buffSizes[NCCL_PROTO_SIMPLE];
    page->imported = imported;
    auto* shared = comm->sharedRes;
    std::lock_guard<std::mutex> guard(shared->p2pHeaderMutex);
    page->next = shared->p2pPoolPages;
    shared->p2pPoolPages = page;
  }
};
} // namespace

#ifdef NCCL_P2P_CREDITS
#include "p2p_alias.h"
#endif

ncclResult_t ncclP2pPoolPrepare(ncclComm* comm) {
  // A stable physical peer registry is necessary for cached imports. The
  // decision to exchange offers is independent of local hits and eligibility.
  if (!comm->sharedRes->dynamicPeers || !comm->peerIds || comm->localRanks < 2 || comm->MNNVL)
    return ncclSuccess;
  for (int rank = 0; rank < comm->nRanks; ++rank)
    if (!comm->peerInfo[rank].p2pSimplePool) return ncclSuccess;

  PoolSetup setup(comm);
  auto& peers = setup.peers;
  auto* me = &comm->peerInfo[comm->rank];
  const size_t slice = comm->buffSizes[NCCL_PROTO_SIMPLE];
  for (int c = 0; c < comm->nChannels; ++c) {
    const auto& ring = comm->channels[c].ring;
    if (comm->rankToNode[ring.prev] == comm->node)
      peers[comm->rankToLocalRank[ring.prev]].recv |= 1ULL << c;
    if (comm->rankToNode[ring.next] == comm->node)
      peers[comm->rankToLocalRank[ring.next]].send |= 1ULL << c;
  }

#ifdef NCCL_P2P_CREDITS
  bool alias = true;
  for (int r = 0; r < comm->nRanks; r++) alias &= comm->peerInfo[r].p2pSimpleAlias;
  if (alias) return prepareAliases(comm, setup);
#endif

  ncclP2pPoolPlan plan = {};
  bool enabled = false;
  constexpr int ringSimple = NCCL_ALGO_RING * NCCL_NUM_PROTOCOLS + NCCL_PROTO_SIMPLE;
  for (int f = 0; f < NCCL_NUM_FUNCTIONS; ++f) enabled |= comm->tuningContext.enabled[ringSimple][f] != 0;
  unsigned covered = 0;
  if (setup.active && enabled) {
    // Resident slices limit growth. Only matching views cover this endpoint.
    for (auto* p = comm->sharedRes->p2pPoolPages; p; p = p->next)
      if (!p->imported && p->slice == slice) plan.resident += __builtin_popcountll(p->channels);
    for (int i = 0; i < comm->localRanks; ++i) {
      auto& peer = peers[i];
      if (!peer.recv) continue;
      const int rank = comm->localRankToRank[i];
      auto* other = &comm->peerInfo[rank];
      if (P2P_SAME_PID(me, other)) continue;
      int can = 0, read = 0, intermediate = -1;
      NCCLCHECK(p2pCanConnect(&can, comm, &comm->graphs[NCCL_ALGO_RING], me, other));
      if (!can) continue;
      NCCLCHECK(p2pGetInfo(comm, me, other, &read, &intermediate));
      if (!canSplitSimple(comm, me, other, read, intermediate)) continue;
      plan.demand += __builtin_popcountll(peer.recv);
      const uint64_t ready = peer.recv & setup.existing(rank, false);
      peer.bound = __builtin_popcountll(ready);
      covered += peer.bound;
      peer.candidates = peer.recv & ~ready;
      // Never change a live connection's layout, including an existing
      // deferred edge that another comm might upgrade.
      for (int c = 0; c < comm->nChannels; ++c)
        if ((peer.candidates & (1ULL << c)) && comm->channels[c].peers[rank]->recv[0].connected)
          peer.candidates &= ~(1ULL << c);
    }
  }

  // Send an explicit empty offer for hits, unsupported transports, and when
  // another setup owns this slot. No communicator-wide runtime collective.
  constexpr int offerTag = 1 << 26, ackTag = offerTag + 1;
  for (int i = 0; i < comm->localRanks; ++i) {
    auto& peer = peers[i];
    if (!peer.recv) continue;
    const int rank = comm->localRankToRank[i];
    PoolOffer offer = {};
    if (peer.bound || peer.candidates) {
      const unsigned count = peer.bound + __builtin_popcountll(peer.candidates);
      ncclBufferReservation reservation(comm->context->bufferPreparation,
        {ncclPrepareP2p, slice, count, peer.bound, 0, plan.headroom()});
      offer.channels = plan.reserve(peer.candidates, reservation.grow);
      if (offer.channels) {
        const int n = __builtin_popcountll(offer.channels);
        if (allocateSimplePage(comm, rank, slice, n, &offer.buff, &peer.pending) != ncclSuccess) {
          plan.resident -= n;
          INFO(NCCL_ALLOC, "P2P_POOL fallback peer=%d allocation failed", rank);
          offer = {};
        } else {
          reservation.attach(peer.pending->allocation);
          peer.pending->channels = offer.channels;
          INFO(NCCL_ALLOC, "P2P_POOL prepare peer=%d channels=%d bytes=%zu", rank, n, offer.buff.size);
        }
      }
    }
    NCCLCHECK(bootstrapSend(comm->bootstrap, rank, offerTag, &offer, sizeof(offer)));
  }
  for (int i = 0; i < comm->localRanks; ++i) {
    if (!peers[i].send) continue;
    const int rank = comm->localRankToRank[i];
    PoolOffer offer = {};
    NCCLCHECK(bootstrapRecv(comm->bootstrap, rank, offerTag, &offer, sizeof(offer)));
    if (!offer.channels) continue;
    const int n = __builtin_popcountll(offer.channels);
    int accepted = 0;
    if (setup.active && !(offer.channels & ~peers[i].send) && !(offer.channels & setup.existing(rank, true)) &&
        offer.buff.directPtr && offer.buff.size == slice * n) {
      ncclP2pSimplePage* page = nullptr;
      if (importSimplePage(comm, rank, &offer.buff, &page) == ncclSuccess) {
        page->refs = 1;
        setup.publish(page, rank, true, offer.channels);
        accepted = 1;
        INFO(NCCL_ALLOC, "P2P_POOL import peer=%d channels=%d bytes=%zu", rank, n, offer.buff.size);
      }
    }
    NCCLCHECK(bootstrapSend(comm->bootstrap, rank, ackTag, &accepted, sizeof(accepted)));
  }
  unsigned added = 0;
  for (int i = 0; i < comm->localRanks; ++i) {
    auto*& p = peers[i].pending;
    if (!p) continue;
    const int rank = comm->localRankToRank[i];
    int accepted = 0;
    NCCLCHECK(bootstrapRecv(comm->bootstrap, rank, ackTag, &accepted, sizeof(accepted)));
    if (accepted) {
      p->allocation.publish(); // Import confirmed. Rejected offers retire in ~PoolSetup.
      setup.publish(p, rank, false, p->channels);
      added += __builtin_popcountll(p->channels);
      p = nullptr;
    }
  }
  INFO(NCCL_ALLOC, "P2P_POOL prepared rank=%d demand=%u added=%u ready=%u", comm->rank, plan.demand, added,
       covered + added);
  return ncclSuccess;
}

void ncclP2pPoolDestroy(ncclComm* comm) {
#ifdef NCCL_P2P_CREDITS
  destroyAliases(comm);
#endif
  auto*& head = comm->sharedRes->p2pPoolPages;
  while (head) {
    auto* p = head;
    head = p->next;
    (void)releaseSimplePage(comm, p);
  }
}

// One setup round may upgrade many channels between the same two endpoints.
// Map once per peer and keep disjoint, permanently assigned FIFO slices.
// Use the same compact ordering (including ordinary connections) as transport.cc.
struct SimpleDescriptor {
  ncclP2pBuff buff;
  size_t offset;
  size_t slice;
};
static_assert(sizeof(SimpleDescriptor) <= CONNECT_SIZE, "SIMPLE descriptor too large");

ncclResult_t ncclP2pPrepareSimple(ncclComm* comm, int peer, uint64_t mask, ncclConnect* data) {
  uint64_t pending = 0;
  int count = 0;
  for (int c = 0; c < MAXCHANNELS; ++c) {
    if (!(mask & (1ULL << c))) continue;
    auto* conn = &comm->channels[c].peers[peer]->recv[0];
    if (conn->connected && ncclP2pMissingSimple(conn)) {
      pending |= 1ULL << c;
      ++count;
    }
  }
  if (!count) return ncclSuccess;

  SimpleDescriptor desc = {};
  desc.slice = comm->buffSizes[NCCL_PROTO_SIMPLE];
  ncclP2pSimplePage* page = nullptr;
  NCCLCHECK(allocateSimplePage(comm, peer, desc.slice, count, &desc.buff, &page));

  for (int c = 0; c < MAXCHANNELS; ++c) {
    if (!(mask & (1ULL << c))) continue;
    if (pending & (1ULL << c)) {
      auto* r = static_cast<p2pResources*>(comm->channels[c].peers[peer]->recv[0].transportResources);
      if (!r->simple.tryBind(page, desc.offset, desc.slice)) {
        (void)releaseSimplePage(comm, page);
        return ncclInternalError;
      }
      memcpy(data, &desc, sizeof(desc));
      desc.offset += desc.slice;
    }
    ++data;
  }
  INFO(NCCL_ALLOC, "P2P_SIMPLE prepare peer=%d channels=%d bytes=%zu", peer, count, desc.buff.size);
  return releaseSimplePage(comm, page); // Each bound connector now holds its own reference.
}

ncclResult_t ncclP2pPublishSimple(ncclComm* comm, ncclConnector* connector, ncclConnect* data, int channel,
                                  int peer, ncclP2pSimpleImport* imported, cudaStream_t stream) {
  auto* r = static_cast<p2pResources*>(connector->transportResources);
  if (!r || !r->deferred) return ncclInternalError;
  const bool send = imported != nullptr;
  if (send) {
    SimpleDescriptor desc;
    memcpy(&desc, data, sizeof(desc));
    if (!desc.buff.directPtr || !desc.slice || desc.slice != size_t(comm->buffSizes[NCCL_PROTO_SIMPLE]) ||
        desc.buff.size > MAXCHANNELS * desc.slice || desc.buff.size % desc.slice ||
        desc.offset >= desc.buff.size || desc.offset % desc.slice) return ncclInternalError;
    if (desc.offset != imported->nextOffset || r->simple.view) return ncclInternalError;
    if (!imported->page) NCCLCHECK(importSimplePage(comm, peer, &desc.buff, &imported->page));
    auto* page = imported->page;
    if (page->owner != desc.buff.directPtr || page->bytes != desc.buff.size ||
        !r->simple.tryBind(page, desc.offset, desc.slice)) return ncclInternalError;
    imported->nextOffset += desc.slice;
  }
  if (!r->simple.view) return ncclInternalError;
  // Never overwrite the GPU's step counter or the other protocol pointers.
  // The normal setup stream dependency orders publication before first use.
  auto* devPeer = comm->channels[channel].devPeersHostPtr[peer];
  auto& dst = send ? devPeer->send[0] : devPeer->recv[0];
  auto& src = connector->conn.buffs[NCCL_PROTO_SIMPLE];
  if (!r->simple.publish(src, comm->buffSizes[NCCL_PROTO_SIMPLE])) return ncclInternalError;
  CUDACHECK(cudaMemcpyAsync(&dst.buffs[NCCL_PROTO_SIMPLE], &src, sizeof(src), cudaMemcpyHostToDevice, stream));
  r->deferred = false;
  INFO(NCCL_ALLOC, "P2P_SIMPLE ready channel=%d peer=%d send=%d offset=%zu", channel, peer, int(send), r->simple.offset);
  return ncclSuccess;
}

static void registerP2pBuffer(ncclProxyState* state, ncclProxyConnection* connection, void* ptr, size_t requested,
                              bool separateHeader = false) {
  if (!state->bufferManager || !ptr) return;
  auto kind = connection->send ? ncclBufferP2pSend : ncclBufferP2pRecv;
  connection->p2pBuffer = ncclBufferRegister(state->bufferManager, ptr, p2pBufferBytes(ptr, requested),
                                             kind, -1, -1, -1, -1, connection);
  if (!connection->p2pBuffer) return;
  if (connection->send && useMemcpy) {
    ncclBufferRange(connection->p2pBuffer, NCCL_PROTO_SIMPLE, ptr, requested);
  } else if (!separateHeader) {
    ncclBufferRange(connection->p2pBuffer, ncclBufferControl, ptr,
                    connection->send ? sizeof(ncclSendMem) : sizeof(ncclRecvMem));
  }
}

#ifdef NCCL_P2P_CREDITS
static ncclResult_t clearHeaderPage(const ncclP2pBuff& buf) {
  cudaStream_t stream;
  CUDACHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  ncclResult_t res = ncclCudaMemsetSync(buf.directPtr, 0, buf.size, stream);
  CUDACHECK(cudaStreamDestroy(stream));
  return res;
}
#endif

// The proxy service serializes setup and teardown. Never recycle a slice while
// the page is live: other connectors and captured graphs keep their addresses.
static ncclResult_t setupHeader(ncclProxyState* state, const ncclP2pRequest* req, ncclP2pBuff* buff,
                                p2pCuMemProxyInfo** owner) {
  if (req->refcount || req->directMap || !req->headerPeer) return ncclInternalError;
  auto* page = state->p2pHeaderPages;
  while (page && (page->headerPeer != req->headerPeer || page->p2pBuff.headerIndex == headersPerPage))
    page = page->next;
  if (!page) {
    NCCLCHECK(ncclCalloc(&page, 1));
    auto& buf = page->p2pBuff;
    buf.size = CUDA_IPC_MIN;
    ncclResult_t res = ncclP2pAllocateShareableBuffer(buf.size, 0, &buf.ipcDesc, &buf.directPtr, req->peerRank,
                                                      state->memManager, ncclMemOffload);
#ifdef NCCL_P2P_CREDITS
    // An early sender must see zero until the first receive grant. Clear
    // all slots once, before the proxy publishes this new page to either
    // endpoint. Never touch counters in a page that already has users.
    if (res == ncclSuccess && (ncclParamDevicePool() == 1 || ncclParamP2pSimpleGrant() == 1 || ncclParamP2pSimpleAlias() == 1))
      res = clearHeaderPage(buf);
#endif
    if (res != ncclSuccess) {
      if (buf.directPtr) ncclCudaFree(buf.directPtr, state->memManager);
      free(page);
      return res;
    }
    page->headerPeer = req->headerPeer;
    // The exporter assigns this identity once. Repeated IPC imports of
    // this page share it, including those made after a suspend/resume.
    static std::atomic<uint64_t> generations{0};
    buf.generation = generations.fetch_add(1, std::memory_order_relaxed) + 1;
    page->next = state->p2pHeaderPages;
    state->p2pHeaderPages = page;
    if (state->bufferManager) {
      size_t bytes = p2pBufferBytes(buf.directPtr, buf.size);
      page->headerPage = ncclBufferRegister(state->bufferManager, buf.directPtr, bytes, ncclBufferP2pHeader,
                                            -1, req->headerPeer - 1, -1, -1);
      if (page->headerPage) ncclBufferRange(page->headerPage, ncclBufferControl, buf.directPtr, buf.size);
    }
    INFO(NCCL_P2P, "P2P control page allocated for peer %d size %zu", req->headerPeer - 1, buf.size);
  } else {
#if CUDART_VERSION >= 11030
    // Resume can change the backing allocation without changing the page VA.
    CUmemGenericAllocationHandle handle;
    auto& buf = page->p2pBuff;
    CUCHECK(cuMemRetainAllocationHandle(&handle, buf.directPtr));
    ncclResult_t res = exportP2pHandle(&buf.ipcDesc, handle, ncclCuMemHandleType);
    CUCHECK(cuMemRelease(handle));
    NCCLCHECK(res);
#endif
  }
  ++page->refs;
  ++page->p2pBuff.headerIndex;
  *buff = page->p2pBuff;
  *owner = page;
  return ncclSuccess;
}

static ncclResult_t p2pSendProxySetup(struct ncclProxyConnection* connection, struct ncclProxyState* proxyState,
                                      void* reqBuff, int reqSize, void* respBuff, int respSize, int* done) {
  if (useMemcpy) {
    // CE memcpy support
    struct p2pShmProxyInfo* proxyInfo;
    size_t shmSize;

    if (respSize != sizeof(struct p2pShmProxyInfo)) return ncclInternalError;
    NCCLCHECK(ncclCalloc(&proxyInfo, 1));
    connection->transportResources = proxyInfo;

    NCCLCHECK(ncclCudaCalloc(&proxyInfo->ceDevBuff, proxyState->buffSizes[NCCL_PROTO_SIMPLE], proxyState->memManager));
    registerP2pBuffer(proxyState, connection, proxyInfo->ceDevBuff, proxyState->buffSizes[NCCL_PROTO_SIMPLE]);

    // Create a SHM segment for the peer to attach to
    shmSize = sizeof(struct ncclSendMem) + sizeof(struct ncclRecvMem);
    NCCLCHECK(ncclShmAllocateShareableBuffer(shmSize, !proxyState->cuMemHostEnabled, &proxyInfo->desc,
                                             (void**)&proxyInfo->shm, (void**)&proxyInfo->devShm));

    NCCLCHECK(ncclCudaHostCalloc(&proxyInfo->ceRecvMem, 1));
    memcpy(respBuff, proxyInfo, sizeof(struct p2pShmProxyInfo));
  } else {
    struct ncclP2pRequest* req = (struct ncclP2pRequest*)reqBuff;
    if (reqSize != sizeof(struct ncclP2pRequest)) return ncclInternalError;
    int size = req->size;
    if (respSize != sizeof(struct ncclP2pBuff)) return ncclInternalError;
    struct ncclP2pBuff* p2pBuff = (struct ncclP2pBuff*)respBuff;
    if (req->headerPeer) {
      if (req->size != CUDA_IPC_MIN) return ncclInternalError;
      p2pCuMemProxyInfo* page = nullptr;
      NCCLCHECK(setupHeader(proxyState, req, p2pBuff, &page));
      connection->transportResources = page;
      *done = 1;
      return ncclSuccess;
    }
    p2pBuff->headerIndex = 0;
    NCCLCHECK(ncclP2pAllocateShareableBuffer(size, req->refcount, &p2pBuff->ipcDesc, &p2pBuff->directPtr, req->peerRank,
                                             proxyState->memManager, ncclMemOffload, req->directMap));
    p2pBuff->size = size;
    if (ncclCuMemEnable()) {
      // cuMem API support
      struct p2pCuMemProxyInfo* proxyInfo;
      NCCLCHECK(ncclCalloc(&proxyInfo, 1));
      memcpy(&proxyInfo->p2pBuff, p2pBuff, sizeof(*p2pBuff));
      connection->transportResources = proxyInfo;
    } else {
      connection->transportResources = p2pBuff->directPtr;
    }
    registerP2pBuffer(proxyState, connection, p2pBuff->directPtr, p2pBuff->size);
  }
  *done = 1;
  return ncclSuccess;
}

static ncclResult_t p2pRecvProxySetup(struct ncclProxyConnection* connection, struct ncclProxyState* proxyState,
                                      void* reqBuff, int reqSize, void* respBuff, int respSize, int* done) {
  struct ncclP2pRequest* req = (struct ncclP2pRequest*)reqBuff;
  if (reqSize != sizeof(ncclP2pRequest) || respSize != sizeof(ncclP2pRecvReply)) return ncclInternalError;
  const bool cuMem = ncclCuMemEnable();
  if (req->headerPeer && !cuMem) return ncclInternalError;
  auto* reply = static_cast<ncclP2pRecvReply*>(respBuff);
  *reply = {};
  auto& data = reply->data;
  data.size = req->size;
  p2pCuMemProxyInfo* proxyInfo = nullptr;
  if (cuMem) NCCLCHECK(ncclCalloc(&proxyInfo, 1));
  ncclResult_t result = ncclP2pAllocateShareableBuffer(data.size, req->refcount, &data.ipcDesc, &data.directPtr,
                                                       req->peerRank, proxyState->memManager, ncclMemOffload, req->directMap);
  if (result == ncclSuccess && req->headerPeer)
    result = setupHeader(proxyState, req, &reply->header, &proxyInfo->recvHeader);
  if (result != ncclSuccess) {
    if (cuMem && data.directPtr) ncclCudaFree(data.directPtr, proxyState->memManager);
    free(proxyInfo);
    return result;
  }
  if (cuMem) {
    proxyInfo->p2pBuff = data;
    connection->transportResources = proxyInfo;
  } else {
    connection->transportResources = data.directPtr;
  }
  registerP2pBuffer(proxyState, connection, data.directPtr, data.size, req->headerPeer != 0);
  *done = 1;
  return ncclSuccess;
}

static ncclResult_t p2pSendProxyConnect(struct ncclProxyConnection* connection, struct ncclProxyState* proxyState,
                                        void* reqBuff, int reqSize, void* respBuff, int respSize, int* done) {
  struct p2pShmProxyInfo* proxyInfo = (struct p2pShmProxyInfo*)connection->transportResources;

  if (reqSize != sizeof(void*)) return ncclInternalError;
  proxyInfo->recvFifo = *((char**)reqBuff);

  CUDACHECK(cudaStreamCreateWithFlags(&proxyInfo->stream, cudaStreamNonBlocking));
  for (int i = 0; i < NCCL_STEPS; i++) {
    CUDACHECK(cudaEventCreate(proxyInfo->events + i));
  }
  connection->proxyAppendPtr = &connection->proxyAppend;
  return ncclSuccess;
}

static ncclResult_t p2pDeregisterMemHandle(struct ncclProxyConnection* connection, struct ncclProxyState* proxyState,
                                           struct ncclIpcImpInfo* ipcInfo) {
  if (ipcInfo->legacyIpcCap) {
    CUDACHECK(cudaIpcCloseMemHandle((void*)((uintptr_t)ipcInfo->rmtRegAddr - ipcInfo->offset)));
  } else {
    if (connection->sameProcess) {
      NCCLCHECK(ncclCuMemFreeAddr((void*)((uintptr_t)ipcInfo->rmtRegAddr - ipcInfo->offset), nullptr,
                                  ipcInfo->numSegments));
    } else {
      NCCLCHECK(ncclCudaFree((void*)((uintptr_t)ipcInfo->rmtRegAddr - ipcInfo->offset), nullptr, ipcInfo->numSegments));
    }
  }
  return ncclSuccess;
}

// Preserve best-effort transport teardown if CUDA has already shut down.
static void freeP2pBuffer(ncclProxyState* state, void* ptr, ncclBufferRecord*& record) {
  if (ncclCudaFree(ptr, state->memManager) == ncclSuccess) ncclBufferUnregister(record);
}

// Send connections hold a page reference directly. A split receive owns its
// private protocol storage and holds a second reference to a control page.
static void releaseHeader(ncclProxyState* state, p2pCuMemProxyInfo* page) {
  if (!page || --page->refs) return;
  auto** link = &state->p2pHeaderPages;
  while (*link != page) link = &(*link)->next;
  *link = page->next;
  auto& buff = page->p2pBuff;
  INFO(NCCL_ALLOC, "P2P_OWNER event=free ownerBase=%p bytes=%zu", buff.directPtr, buff.size);
  ncclP2pFreeShareableBuffer(&buff.ipcDesc);
  freeP2pBuffer(state, buff.directPtr, page->headerPage);
  free(page);
}

static ncclResult_t p2pSendProxyFree(struct ncclProxyConnection* connection, struct ncclProxyState* proxyState) {
  while (!ncclIntruQueueEmpty(&connection->proxyMemHandleQueue)) {
    struct proxyMemHandle* memHandle = ncclIntruQueueDequeue(&connection->proxyMemHandleQueue);
    p2pDeregisterMemHandle(connection, proxyState, (struct ncclIpcImpInfo*)memHandle->handle);
    free(memHandle->handle);
    free(memHandle);
  }

  // CE memcpy support
  if (useMemcpy) {
    struct p2pShmProxyInfo* proxyInfo = (struct p2pShmProxyInfo*)connection->transportResources;
    if (proxyInfo) {
      NCCLCHECK(ncclShmIpcClose(&proxyInfo->desc));
      NCCLCHECK(ncclCudaHostFree(proxyInfo->ceRecvMem));
      NCCLCHECK(ncclCudaFree(proxyInfo->ceDevBuff, proxyState->memManager));
      ncclBufferUnregister(connection->p2pBuffer);
      CUDACHECK(cudaStreamDestroy(proxyInfo->stream));
      for (int i = 0; i < NCCL_STEPS; i++) {
        CUDACHECK(cudaEventDestroy(proxyInfo->events[i]));
      }
      free(proxyInfo);
    }
  } else {
    if (ncclCuMemEnable()) {
      // cuMem API support
      struct p2pCuMemProxyInfo* proxyInfo = (struct p2pCuMemProxyInfo*)connection->transportResources;
      if (proxyInfo) {
        if (proxyInfo->headerPeer) {
          releaseHeader(proxyState, proxyInfo);
          return ncclSuccess;
        }
        struct ncclP2pBuff* p2pBuff = &proxyInfo->p2pBuff;
        INFO(NCCL_ALLOC, "P2P_OWNER event=free ownerBase=%p bytes=%zu", p2pBuff->directPtr, p2pBuff->size);
        ncclP2pFreeShareableBuffer(&p2pBuff->ipcDesc);
        freeP2pBuffer(proxyState, p2pBuff->directPtr, connection->p2pBuffer);
        free(proxyInfo);
      }
    } else {
      freeP2pBuffer(proxyState, connection->transportResources, connection->p2pBuffer);
    }
  }
  return ncclSuccess;
}

static ncclResult_t p2pRecvProxyFree(struct ncclProxyConnection* connection, struct ncclProxyState* proxyState) {
  while (!ncclIntruQueueEmpty(&connection->proxyMemHandleQueue)) {
    struct proxyMemHandle* memHandle = ncclIntruQueueDequeue(&connection->proxyMemHandleQueue);
    p2pDeregisterMemHandle(connection, proxyState, (struct ncclIpcImpInfo*)memHandle->handle);
    free(memHandle->handle);
    free(memHandle);
  }

  if (ncclCuMemEnable()) {
    struct p2pCuMemProxyInfo* proxyInfo = (struct p2pCuMemProxyInfo*)connection->transportResources;
    if (proxyInfo) {
      releaseHeader(proxyState, proxyInfo->recvHeader);
      struct ncclP2pBuff* p2pBuff = &proxyInfo->p2pBuff;
      INFO(NCCL_ALLOC, "P2P_OWNER event=free ownerBase=%p bytes=%zu", p2pBuff->directPtr, p2pBuff->size);
      ncclP2pFreeShareableBuffer(&p2pBuff->ipcDesc);
      freeP2pBuffer(proxyState, p2pBuff->directPtr, connection->p2pBuffer);
      free(proxyInfo);
    }
  } else {
    freeP2pBuffer(proxyState, connection->transportResources, connection->p2pBuffer);
  }
  return ncclSuccess;
}

// CE memcpy support
static ncclResult_t p2pSendProxyProgress(struct ncclProxyState* proxyState, struct ncclProxyArgs* args) {
  if (args->state == ncclProxyOpReady) {
    for (int s = 0; s < args->nsubs; s++) {
      struct ncclProxySubArgs* sub = args->subs + s;
      struct p2pShmProxyInfo* resources = (struct p2pShmProxyInfo*)(sub->connection->transportResources);
      // Round to next multiple of sliceSteps
      sub->base = ROUNDUP(resources->step, args->chunkSteps);
      sub->posted = sub->transmitted = sub->done = 0;
    }
    args->state = ncclProxyOpProgress;
  }
  args->idle = 1;
  if (args->state == ncclProxyOpProgress) {
    int p = args->protocol;
    int stepSize = proxyState->buffSizes[p] / NCCL_STEPS;
    for (int s = 0; s < args->nsubs; s++) {
      struct ncclProxySubArgs* sub = args->subs + s;
      struct p2pShmProxyInfo* resources = (struct p2pShmProxyInfo*)(sub->connection->transportResources);
      if (p != NCCL_PROTO_SIMPLE) {
        // Only Simple uses cudaMemcpy
        resources->step = sub->base + sub->nsteps;
        args->done++;
        continue;
      }
      if (sub->transmitted < sub->done + NCCL_STEPS && sub->transmitted < sub->nsteps) {
        int buffSlot = (sub->base + sub->transmitted) % NCCL_STEPS;
        volatile struct ncclConnFifo* connFifo = resources->ceRecvMem->connFifo;
        volatile uint64_t* recvTail = &resources->ceRecvMem->tail;
        // Check GPU has sent everything
        if ((*recvTail > sub->base + sub->transmitted)) {
          int size = connFifo[buffSlot].size;
          CUDACHECK(cudaMemcpyAsync(resources->recvFifo + buffSlot * stepSize,
                                    resources->ceDevBuff + buffSlot * stepSize, size, cudaMemcpyDeviceToDevice,
                                    resources->stream));
          CUDACHECK(cudaEventRecord(resources->events[buffSlot], resources->stream));
          sub->transmitted += args->sliceSteps;
        }
      }
      if (sub->done < sub->transmitted) {
        int buffSlot = (sub->base + sub->done) % NCCL_STEPS;
        cudaError_t res = CUDACLEARERROR(cudaEventQuery(resources->events[buffSlot]));
        if (res != cudaErrorNotReady) CUDACHECK(res);
        if (res == cudaSuccess) {
          sub->done += args->sliceSteps;
          // Notify SHM
          resources->shm->recvMem.tail = sub->base + sub->done;
        }
        if (sub->done == sub->nsteps) {
          resources->step = sub->base + sub->nsteps;
          args->done++;
        }
      }
    }
    if (args->done == args->nsubs) {
      args->state = ncclProxyOpNone;
    }
  }
  return ncclSuccess;
}

ncclResult_t ipcHandleMultiSegmentRegistration(CUdeviceptr userBuff, size_t userBuffSize, ncclComm* comm,
                                               struct ncclProxyConnector* proxyConn, size_t* totalMappedBufferSize,
                                               int* numSegments, struct p2pIpcExpInfo** ipcInfos) {
  ncclResult_t ret = ncclSuccess;
  *totalMappedBufferSize = 0;
  *numSegments = 0;
  CUdeviceptr userBuffStart = userBuff;
  CUdeviceptr userBuffEnd = userBuffStart + userBuffSize;
  CUdeviceptr mappedPtrEnd = userBuffStart;
  CUdeviceptr tmpBase;
  size_t tmpBaseSize;
  CUmemGenericAllocationHandle* segmentHandles = nullptr;
  ncclIpcFd* expFds = nullptr;
  ncclIpcFd* impFds = nullptr;
  int capacity = 2;
  *ipcInfos = nullptr;
  // Minimum of two segments in this codepath
  NCCLCHECK(ncclCalloc(ipcInfos, capacity));
  if (ncclCuMemHandleType == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
    NCCLCHECKGOTO(ncclCalloc(&expFds, capacity), ret, fail);
    for (int idx = 0; idx < capacity; idx++) {
      expFds[idx] = NCCL_INVALID_IPC_FD;
    }
  }
  NCCLCHECKGOTO(ncclCalloc(&segmentHandles, capacity), ret, fail);

  while (mappedPtrEnd < userBuffEnd) {
    int segment = *numSegments;
    if (segment == capacity) {
      capacity = capacity * 2;
      NCCLCHECKGOTO(ncclRealloc(ipcInfos, segment, capacity), ret, fail);
      if (ncclCuMemHandleType == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
        NCCLCHECKGOTO(ncclRealloc(&expFds, segment, capacity), ret, fail);
        for (int idx = segment; idx < capacity; idx++) {
          expFds[idx] = NCCL_INVALID_IPC_FD;
        }
      }
      NCCLCHECKGOTO(ncclRealloc(&segmentHandles, segment, capacity), ret, fail);
    }
    struct p2pIpcExpInfo* ipcInfo = *ipcInfos + segment;
    CUCHECKGOTO(cuMemGetAddressRange(&tmpBase, &tmpBaseSize, mappedPtrEnd), ret, fail);
    ipcInfo->size = tmpBaseSize;
    CUCHECKGOTO(cuMemRetainAllocationHandle(&segmentHandles[segment], (void*)tmpBase), ret, fail);
    // Increment numSegments here so that retained handles are released if exporting a segment fails
    *numSegments = *numSegments + 1;
    if (*numSegments > NCCL_P2P_MAX_PHYSICAL_SEGMENTS) {
      INFO(NCCL_REG,
           "Number of segments exceeded maximum number of supported physical segments for p2p (%d). Skipping "
           "multi-segment registration.",
           NCCL_P2P_MAX_PHYSICAL_SEGMENTS);
      ret = ncclInternalError;
      goto fail;
    }
    if (proxyConn->sameProcess) {
      memcpy(&ipcInfo->ipcDesc.memHandle, &segmentHandles[segment], sizeof(CUmemGenericAllocationHandle));
    } else {
      if (ncclCuMemHandleType == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
        CUCHECKGOTO(cuMemExportToShareableHandle(&expFds[segment], segmentHandles[segment], ncclCuMemHandleType, 0),
                    ret, fail);
      } else {
        CUCHECKGOTO(cuMemExportToShareableHandle(&ipcInfo->ipcDesc.cuDesc.handle, segmentHandles[segment],
                                                 ncclCuMemHandleType, 0),
                    ret, fail);
      }
    }

    *totalMappedBufferSize += tmpBaseSize;
    mappedPtrEnd = tmpBase + tmpBaseSize;
  }

  if (ncclCuMemHandleType == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
    NCCLCHECKGOTO(ncclCalloc(&impFds, *numSegments), ret, fail);
    NCCLCHECKGOTO(ncclProxyClientBatchQueryFdBlocking(comm, proxyConn, expFds, impFds, *numSegments), ret, fail);
  }
  for (int segment = 0; segment < *numSegments; segment++) {
    struct p2pIpcExpInfo* ipcInfo = *ipcInfos + segment;
    if (!proxyConn->sameProcess) {
      if (ncclCuMemHandleType == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
        ipcInfo->impFd = impFds[segment];
        ncclIpcFdClose(expFds[segment]);
        expFds[segment] = NCCL_INVALID_IPC_FD;
      }
    }
    CUCHECKGOTO(cuMemRelease(segmentHandles[segment]), ret, fail);
  }

  TRACE(NCCL_REG, "Populated multi-segment IPC infos. totalMappedBufferSize : %zu, Num segments : %d",
        *totalMappedBufferSize, *numSegments);

exit:
  free(expFds);
  free(impFds);
  free(segmentHandles);
  return ret;
fail:
  if (ipcInfos && *ipcInfos) {
    free(*ipcInfos);
    *ipcInfos = nullptr;
  }
  for (int segment = 0; segment < *numSegments; segment++) {
    if (ncclCuMemHandleType == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
      if (expFds[segment] != NCCL_INVALID_IPC_FD) {
        ncclIpcFdClose(expFds[segment]);
        expFds[segment] = NCCL_INVALID_IPC_FD;
      }
    }
    CUCHECKIGNORE(cuMemRelease(segmentHandles[segment]));
  }
  goto exit;
}

static ncclResult_t ipcRegisterBuffer(ncclComm* comm, const void* userbuff, size_t buffSize, int* peerRanks, int nPeers,
                                      ncclIpcRegType type, struct ncclReg* regRecord, int* regBufFlag,
                                      uintptr_t* offsetOut, uintptr_t** peerRmtAddrsOut, bool* isLegacyIpc) {
  ncclResult_t ret = ncclSuccess;
  struct p2pIpcExpInfo* ipcInfo = nullptr;
  struct ncclIpcRegInfo* newInfo = NULL;
  uintptr_t* peerRmtAddrs = NULL;
  int legacyIpcCap = 0;
  size_t baseSize = 0;
  size_t totalMappedSize = 0;
  void* baseAddr = NULL;
  bool needUpdate = false;
  // For cross-clique P2P, use peerRank as index and nRanks for array size
  int ipcIndexSize = comm->p2pCrossClique ? comm->nRanks : comm->localRanks;

  *regBufFlag = 0;
  *offsetOut = 0;
  *peerRmtAddrsOut = NULL;
  if (isLegacyIpc) *isLegacyIpc = false;
  if (regRecord && type != NCCL_IPC_COLLECTIVE && nPeers != 1) {
    WARN("P2P IPC registration expected 1 peer, got %d", nPeers);
    ret = ncclInternalError;
    goto fail;
  }
  if (regRecord) {
    // buffer was registered by users, we need to start to register or reuse it
    int peerIndex = -1;

    // Allocate or resize ipcInfos array if needed
    if (regRecord->ipcInfos == NULL || regRecord->ipcInfosSize < ipcIndexSize) {
      NCCLCHECKGOTO(ncclRealloc(&regRecord->ipcInfos, regRecord->ipcInfosSize, ipcIndexSize), ret, fail);
      regRecord->ipcInfosSize = ipcIndexSize;
    }

    for (int p = 0; p < nPeers; p++) {
      int peerRank = peerRanks[p];
      if (peerRank < 0 || peerRank >= comm->nRanks) {
        WARN("rank %d invalid IPC peerRank %d nRanks %d", comm->rank, peerRank, comm->nRanks);
        ret = ncclInternalError;
        goto fail;
      }
      // For cross-clique P2P, use peerRank directly to avoid localRank conflicts between cliques
      peerIndex = comm->p2pCrossClique ? peerRank : comm->rankToLocalRank[peerRank];
      if (peerIndex < 0 || peerIndex >= ipcIndexSize) {
        WARN("rank %d invalid IPC peerIndex %d for peerRank %d ipcIndexSize %d ipcInfosSize %d p2pCrossClique %d",
             comm->rank, peerIndex, peerRank, ipcIndexSize, regRecord->ipcInfosSize, comm->p2pCrossClique);
        ret = ncclInternalError;
        goto fail;
      }
      if (regRecord->ipcInfos[peerIndex]) {
        // We already have IPC info for this peer, no need to register it, we can reuse it
        *regBufFlag = 1;
        if (isLegacyIpc) *isLegacyIpc = regRecord->ipcInfos[peerIndex]->impInfo.legacyIpcCap;
        INFO(NCCL_REG,
             "rank %d - IPC reuse buffer %p size %zu (baseAddr %p size %zu numSegments %d) to peer %d regAddr %p",
             comm->rank, userbuff, buffSize, (void*)regRecord->begAddr, regRecord->endAddr - regRecord->begAddr,
             regRecord->ipcInfos[peerIndex]->impInfo.numSegments, peerRank,
             regRecord->ipcInfos[peerIndex]->impInfo.rmtRegAddr);
      } else {
        // Register buffer with peerLocalRank
        struct ncclProxyConnector* proxyConn = NULL;
        int numSegments = 1;
        bool multiSegment = false;

        // Register the whole record, not just the segment under userbuff, so a
        // later reuse of this import for a different segment stays in bounds.
        void* regBeg = (void*)regRecord->begAddr;
        size_t regSize = (size_t)(regRecord->endAddr - regRecord->begAddr);

        if (baseAddr == NULL) {
          CUCHECKGOTO(cuMemGetAddressRange((CUdeviceptr*)&baseAddr, &baseSize, (CUdeviceptr)regBeg), ret, fail);
          CUCHECKGOTO(cuPointerGetAttribute((void*)&legacyIpcCap, CU_POINTER_ATTRIBUTE_IS_LEGACY_CUDA_IPC_CAPABLE,
                                            (CUdeviceptr)baseAddr),
                      ret, fail);
        }

        if ((uint64_t)baseAddr + baseSize < (uint64_t)regBeg + regSize) multiSegment = true;
        if (multiSegment && (!ncclCuMemEnable() || !ncclParamMultiSegmentRegister())) goto exit;

        if (!multiSegment) {
          NCCLCHECKGOTO(ncclCalloc(&ipcInfo, 1), ret, fail);
          totalMappedSize = baseSize;
        }

        if (comm->gproxyConn[peerRank].initialized == false) {
          NCCLCHECKGOTO(ncclProxyConnect(comm, TRANSPORT_P2P, 1, peerRank, &comm->gproxyConn[peerRank]), ret, fail);
        }
        proxyConn = &comm->gproxyConn[peerRank];

        // Get the mem handle for that buffer. It may have been allocated through cudaMalloc in which case we'll
        // get the CUDA legacy mem handle, or through cuMem*.
        if (ncclCuMemEnable()) {
          if (multiSegment) {
            NCCLCHECKGOTO(ipcHandleMultiSegmentRegistration((CUdeviceptr)regBeg, regSize, comm, proxyConn,
                                                            &totalMappedSize, &numSegments, &ipcInfo),
                          ret, fail);
          } else {
            CUmemGenericAllocationHandle handle;
            if (CUPFN(cuMemRetainAllocationHandle(&handle, baseAddr)) != CUDA_SUCCESS) {
              // if cuMem* export fails, retry legacy export
              if (comm->directMode || !ncclParamLegacyCudaRegister()) goto fail;
              CUDACHECKGOTO(cudaIpcGetMemHandle(&ipcInfo->ipcDesc.devIpc, baseAddr), ret, fail);
              ipcInfo->legacyIpcCap = true;
              if (isLegacyIpc) *isLegacyIpc = true;
            } else {
              ipcInfo->legacyIpcCap = false;
              if (isLegacyIpc) *isLegacyIpc = false;
              // cuMem* export to file descriptor or fabric handle
              if (proxyConn->sameProcess) {
                memcpy(&ipcInfo->ipcDesc.memHandle, &handle, sizeof(CUmemGenericAllocationHandle));
              } else {
                if (ncclCuMemHandleType == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
                  ncclIpcFd expFd = NCCL_INVALID_IPC_FD;
                  CUCHECKGOTO(cuMemExportToShareableHandle(&expFd, handle, ncclCuMemHandleType, 0), ret, fail);
                  NCCLCHECKGOTO(ncclProxyClientQueryFdBlocking(comm, proxyConn, expFd, &ipcInfo->impFd), ret, fail);
                  SYSCHECKGOTO(ncclIpcFdClose(expFd), "close", ret, fail);
                } else {
                  // Allow this to silently fail for cases where the user buff cannot be registered
                  if (CUPFN(cuMemExportToShareableHandle(&ipcInfo->ipcDesc.cuDesc.handle, handle, ncclCuMemHandleType,
                                                         0)) != CUDA_SUCCESS) {
                    CUCHECKGOTO(cuMemRelease(handle), ret, fail);
                    goto fail;
                  }
                }
              }
              CUCHECKGOTO(cuMemRelease(handle), ret, fail);
            }
          }
        } else if (legacyIpcCap) {
          // legacy export
          if (comm->directMode || !ncclParamLegacyCudaRegister()) goto fail;
          CUDACHECKGOTO(cudaIpcGetMemHandle(&ipcInfo->ipcDesc.devIpc, baseAddr), ret, fail);
          ipcInfo->legacyIpcCap = true;
          if (isLegacyIpc) *isLegacyIpc = true;
        } else {
          // nothing works, just return
          goto fail;
        }

        void* rmtRegAddr = NULL;
        if (!multiSegment) {
          ipcInfo->size = totalMappedSize;
        }
        ipcInfo->offset = regRecord->begAddr - (uintptr_t)baseAddr;
        // Now ipcInfo contains all necessary registration info. Start to register buffer on proxy side
        // and get the remote register address back.
        if (proxyConn) {
          INFO(NCCL_REG,
               "rank %d - IPC registering buffer %p size %zu (baseAddr %p totalSize %zu numSegments %d) to peer %d",
               comm->rank, userbuff, buffSize, (void*)regRecord->begAddr, totalMappedSize, numSegments, peerRank);
          NCCLCHECKGOTO(ncclProxyCallBlocking(comm, proxyConn, ncclProxyMsgRegister, ipcInfo,
                                              sizeof(p2pIpcExpInfo) * numSegments, &rmtRegAddr, sizeof(void*)),
                        ret, fail);
        }
        if (rmtRegAddr) {
          NCCLCHECKGOTO(ncclCalloc(&newInfo, 1), ret, fail);
          if (regRecord->ipcInfos[peerIndex] != NULL) {
            WARN("IPC registration already exists for peerRank %d peerIndex %d", peerRank, peerIndex);
            ret = ncclInternalError;
            goto fail;
          }
          regRecord->state |= IPC_REG_COMPLETE;
          newInfo->peerRank = peerRank;
          newInfo->baseAddr = baseAddr;
          newInfo->impInfo.rmtRegAddr = rmtRegAddr;
          newInfo->impInfo.offset = ipcInfo->offset;
          newInfo->impInfo.legacyIpcCap = ipcInfo->legacyIpcCap;
          newInfo->impInfo.numSegments = numSegments;
          newInfo->ipcProxyconn = proxyConn;
          regRecord->ipcInfos[peerIndex] = newInfo;
          if (regRecord->regIpcAddrs.hostPeerRmtAddrs == NULL) {
            NCCLCHECKGOTO(ncclCalloc(&regRecord->regIpcAddrs.hostPeerRmtAddrs, ipcIndexSize), ret, fail);
          }
          regRecord->regIpcAddrs.hostPeerRmtAddrs[peerIndex] = (uintptr_t)rmtRegAddr;
          needUpdate = true;
          *regBufFlag = 1;
          INFO(NCCL_REG,
               "rank %d - IPC register buffer %p size %zu (baseAddr %p totalSize %zu numSegments %d) to peer %d "
               "regAddr %p offsetOut %ld",
               comm->rank, userbuff, buffSize, (void*)regRecord->begAddr, totalMappedSize, numSegments, peerRank,
               rmtRegAddr, (uintptr_t)userbuff - regRecord->begAddr);
        }
      }
    }

    if (*regBufFlag) {
      if (needUpdate) {
        cudaStream_t hostStream, deviceStream;
        NCCLCHECKGOTO(ncclStrongStreamAcquire(ncclCudaGraphNone(comm->config.graphUsageMode),
                                              &comm->exec->hostStream, /*concurrent=*/false, &hostStream),
                      ret, fail);
        NCCLCHECKGOTO(ncclStrongStreamAcquire(ncclCudaGraphNone(comm->config.graphUsageMode),
                                              &comm->exec->deviceStream, /*concurrent=*/false, &deviceStream),
                      ret, fail);
        if (regRecord->regIpcAddrs.devPeerRmtAddrs == NULL) {
          NCCLCHECKGOTO(ncclCudaCallocAsync(&regRecord->regIpcAddrs.devPeerRmtAddrs, ipcIndexSize, hostStream,
                                            comm->memManager),
                        ret, fail);
        }
        NCCLCHECKGOTO(ncclCudaMemcpyAsync(regRecord->regIpcAddrs.devPeerRmtAddrs,
                                          regRecord->regIpcAddrs.hostPeerRmtAddrs, ipcIndexSize, hostStream),
                      ret, fail);
        NCCLCHECKGOTO(ncclStreamWaitStream(deviceStream, hostStream, comm->exec->scratchEvent), ret, fail);
        NCCLCHECKGOTO(ncclStrongStreamRelease(ncclCudaGraphNone(comm->config.graphUsageMode),
                                              &comm->exec->hostStream, /*concurrent=*/false),
                      ret, fail);
        NCCLCHECKGOTO(ncclStrongStreamRelease(ncclCudaGraphNone(comm->config.graphUsageMode),
                                              &comm->exec->deviceStream, /*concurrent=*/false),
                      ret, fail);
      }
      if (type == NCCL_IPC_COLLECTIVE) {
        // for collective, registered remote buffers are copied to dev memory for future reference
        peerRmtAddrs = regRecord->regIpcAddrs.devPeerRmtAddrs;
      } else {
        // p2p always returns remote addr here since remote buffer addr is passed in ncclDevWorkP2p struct
        peerRmtAddrs = (uintptr_t*)regRecord->regIpcAddrs.hostPeerRmtAddrs[peerIndex];
      }
      *offsetOut = (uintptr_t)userbuff - regRecord->begAddr;
      *peerRmtAddrsOut = peerRmtAddrs;
    }
  }
exit:
  free(ipcInfo);
  return ret;
fail:
  *regBufFlag = 0;
  *offsetOut = 0;
  *peerRmtAddrsOut = NULL;
  free(newInfo);
  INFO(NCCL_REG, "rank %d failed to IPC register userbuff %p buffSize %ld nPeers %d isLegacyIpc %d type %s", comm->rank,
       userbuff, buffSize, nPeers, isLegacyIpc ? *isLegacyIpc : -1,
       ncclCuMemHandleType == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR ? "POSIX_FD" : "FABRIC");
  goto exit;
}

ncclResult_t ncclIpcLocalRegisterBuffer(ncclComm* comm, const void* userbuff, size_t buffSize, int* peerRanks,
                                        int nPeers, ncclIpcRegType type, int* regBufFlag, uintptr_t* offsetOut,
                                        uintptr_t** peerRmtAddrsOut) {
  ncclResult_t ret = ncclSuccess;
  struct ncclReg* regRecord = NULL;
  bool isValid = false;
  *regBufFlag = 0;
  *offsetOut = 0;
  *peerRmtAddrsOut = NULL;
  if (comm && userbuff && buffSize > 0 && nPeers > 0) {
    NCCLCHECKGOTO(ncclRegFind(comm, userbuff, buffSize, &regRecord), ret, fail);
    NCCLCHECKGOTO(ncclRegLocalIsValid(regRecord, &isValid), ret, fail);
    if (isValid) {
      NCCLCHECKGOTO(ipcRegisterBuffer(comm, userbuff, buffSize, peerRanks, nPeers, type, regRecord, regBufFlag,
                                      offsetOut, peerRmtAddrsOut, NULL),
                    ret, fail);
    }
  }

exit:
  return ret;
fail:
  *regBufFlag = 0;
  *offsetOut = 0;
  *peerRmtAddrsOut = NULL;
  goto exit;
}

struct ncclIpcCleanupCallback {
  struct ncclCommCallback base;
  struct ncclComm* comm;
  struct ncclReg* reg;
};

static ncclResult_t cleanupIpc(struct ncclComm* comm, struct ncclCommCallback* cb) {
  struct ncclIpcCleanupCallback* obj = (struct ncclIpcCleanupCallback*)cb;
  NCCLCHECK(ncclCommGraphDeregister(obj->comm, obj->reg));
  free(obj);
  return ncclSuccess;
}

ncclResult_t ncclIpcGraphRegisterBuffer(ncclComm* comm, const void* userbuff, size_t buffSize, int* peerRanks,
                                        int nPeers, ncclIpcRegType type, int* regBufFlag, uintptr_t* offsetOut,
                                        uintptr_t** peerRmtAddrsOut, void* cleanupQueuePtr, int* nCleanupQueueElts) {
  ncclResult_t ret = ncclSuccess;
  void* baseAddr;
  size_t baseSize;
  struct ncclIntruQueue<struct ncclCommCallback, &ncclCommCallback::next>* cleanupQueue =
    reinterpret_cast<struct ncclIntruQueue<struct ncclCommCallback, &ncclCommCallback::next>*>(cleanupQueuePtr);
  bool isLegacyIpc = false;
  struct ncclReg* regRecord = NULL;

  *regBufFlag = 0;
  *offsetOut = 0;
  *peerRmtAddrsOut = NULL;
  if (comm && userbuff && buffSize > 0 && nPeers > 0) {
    NCCLCHECKGOTO(ncclCuMemGetAddressRange((CUdeviceptr)userbuff, buffSize, (CUdeviceptr*)&baseAddr, &baseSize, NULL),
                  ret, fail);
    NCCLCHECKGOTO(ncclCommGraphRegister(comm, baseAddr, baseSize, (void**)&regRecord), ret, fail);
    NCCLCHECKGOTO(ipcRegisterBuffer(comm, userbuff, buffSize, peerRanks, nPeers, type, regRecord, regBufFlag, offsetOut,
                                    peerRmtAddrsOut, &isLegacyIpc),
                  ret, fail);
    if (*regBufFlag) {
      struct ncclIpcCleanupCallback* record;
      NCCLCHECKGOTO(ncclCalloc(&record, 1), ret, fail);
      record->base.fn = cleanupIpc;
      record->comm = comm;
      record->reg = regRecord;
      if (isLegacyIpc) {
        ncclIntruQueueEnqueue(&comm->legacyRegCleanupQueue, (struct ncclCommCallback*)record);
      } else {
        ncclIntruQueueEnqueue(cleanupQueue, (struct ncclCommCallback*)record);
        if (nCleanupQueueElts) *nCleanupQueueElts += 1;
      }
    } else {
      NCCLCHECKGOTO(ncclCommGraphDeregister(comm, regRecord), ret, fail);
    }
  }

exit:
  // coverity[leaked_storage:FALSE] => normally, addrsRecord is added to the cleanupQueue
  return ret;
fail:
  *regBufFlag = 0;
  *offsetOut = 0;
  *peerRmtAddrsOut = NULL;
  goto exit;
}

ncclResult_t ncclIpcDeregBuffer(struct ncclComm* comm, struct ncclIpcRegInfo* regInfo) {
  NCCLCHECK(ncclProxyCallBlocking(comm, regInfo->ipcProxyconn, ncclProxyMsgDeregister, &regInfo->impInfo,
                                  sizeof(struct ncclIpcImpInfo), NULL, 0));
  INFO(NCCL_REG, "rank %d - IPC deregistered buffer %p peer %d ipc remote buffer %p", comm->rank, regInfo->baseAddr,
       regInfo->peerRank, regInfo->impInfo.rmtRegAddr);
  return ncclSuccess;
}

static ncclResult_t p2pProxyRegister(struct ncclProxyConnection* connection, struct ncclProxyState* proxyState,
                                     void* reqBuff, int reqSize, void* respBuff, int respSize, int* done) {
  struct p2pIpcExpInfo* ipcExpInfo = (struct p2pIpcExpInfo*)reqBuff;
  void* regAddr = NULL;
  ncclResult_t ret = ncclSuccess;
  if (reqSize % sizeof(struct p2pIpcExpInfo) != 0) {
    WARN("Invalid P2P IPC register request size %d, expected multiple of %zu", reqSize, sizeof(struct p2pIpcExpInfo));
    return ncclInternalError;
  }
  if (respSize != sizeof(void*)) {
    WARN("Invalid P2P IPC register response size %d, expected %zu", respSize, sizeof(void*));
    return ncclInternalError;
  }
  int numSegments = reqSize / sizeof(struct p2pIpcExpInfo);
  bool* mapped = nullptr;
  bool* imported = nullptr;
  CUmemGenericAllocationHandle* segmentHandles = nullptr;
  size_t totalSize = 0;
  NCCLCHECKGOTO(ncclCalloc(&segmentHandles, numSegments), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&mapped, numSegments), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&imported, numSegments), ret, fail);
  for (int segment = 0; segment < numSegments; segment++) {
    totalSize += ipcExpInfo[segment].size;
  }

  INFO(NCCL_REG,
       "Proxy rank %d register reqBuff %p size %zu offset %ld legacyIpcCap %d sameProcess %d, totalSize : %zu",
       proxyState->tpRank, reqBuff, ipcExpInfo->size, ipcExpInfo->offset, ipcExpInfo->legacyIpcCap,
       connection->sameProcess, totalSize);

  // request peer passes all necessary buffer info to import. The proxy thread would register
  // the buffer locally and return register addr back
  if (ipcExpInfo->legacyIpcCap) {
    // legacy import
    CUDACHECKGOTO(cudaIpcOpenMemHandle(&regAddr, ipcExpInfo->ipcDesc.devIpc, cudaIpcMemLazyEnablePeerAccess), ret,
                  fail);
    regAddr = (void*)((uintptr_t)regAddr + ipcExpInfo->offset);
  } else {
    CUCHECKGOTO(cuMemAddressReserve((CUdeviceptr*)&regAddr, totalSize, /* alignment */ 0, /* addr */ 0, /* flags */ 0),
                ret, fail);
    size_t offset = 0;
    for (int segment = 0; segment < numSegments; segment++) {
      // cuMem import
      if (connection->sameProcess) {
        // if proxy is same process as request peer, we just need to map the handle.
        memcpy(&segmentHandles[segment], &ipcExpInfo[segment].ipcDesc.memHandle, sizeof(CUmemGenericAllocationHandle));
      } else {
        if (ncclCuMemHandleType == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
          CUCHECKGOTO(cuMemImportFromShareableHandle(&segmentHandles[segment],
                                                     (void*)(uintptr_t)ipcExpInfo[segment].impFd, ncclCuMemHandleType),
                      ret, fail);
          SYSCHECKGOTO(ncclIpcFdClose(ipcExpInfo[segment].impFd), "close", ret, fail);
        } else {
          CUCHECKGOTO(cuMemImportFromShareableHandle(&segmentHandles[segment],
                                                     (void*)&ipcExpInfo[segment].ipcDesc.cuDesc.handle,
                                                     ncclCuMemHandleType),
                      ret, fail);
        }
      }
      imported[segment] = true;
      CUCHECKGOTO(cuMemMap((CUdeviceptr)regAddr + offset, ipcExpInfo[segment].size, /* offset */ 0,
                           segmentHandles[segment], /* flags */ 0),
                  ret, fail);
      offset += ipcExpInfo[segment].size;
      mapped[segment] = true;
    }
    // Allow access by the local GPU
    CUmemAccessDesc accessDesc = {};
    accessDesc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    accessDesc.location.id = proxyState->cudaDev;
    accessDesc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    CUCHECKGOTO(cuMemSetAccess((CUdeviceptr)regAddr, totalSize, &accessDesc, 1), ret, fail);
    regAddr = (void*)((uintptr_t)regAddr + ipcExpInfo[0].offset);
  }
  INFO(NCCL_REG, "Proxy rank %d register success regAddr %p size %ld offset %ld legacyIpcCap %d sameProcess %d",
       proxyState->tpRank, regAddr, ipcExpInfo->size, ipcExpInfo->offset, ipcExpInfo->legacyIpcCap,
       connection->sameProcess);

exit:
  if (regAddr) {
    struct proxyMemHandle* memHandle;
    struct ncclIpcImpInfo* ipcInfo;
    NCCLCHECK(ncclCalloc(&memHandle, 1));
    NCCLCHECK(ncclCalloc(&ipcInfo, 1));
    ipcInfo->rmtRegAddr = regAddr;
    ipcInfo->offset = ipcExpInfo[0].offset;
    ipcInfo->legacyIpcCap = ipcExpInfo->legacyIpcCap;
    ipcInfo->numSegments = numSegments;
    memHandle->handle = (void*)ipcInfo;
    ncclIntruQueueEnqueue(&connection->proxyMemHandleQueue, memHandle);
  }
  memcpy(respBuff, (void*)&regAddr, sizeof(void*));
  *done = 1;
  free(mapped);
  free(imported);
  free(segmentHandles);
  return ret;
fail:
  if (!ipcExpInfo->legacyIpcCap) {
    size_t offset = 0;
    for (int segment = 0; segment < numSegments; segment++) {
      if (mapped[segment]) {
        CUCHECKIGNORE(cuMemUnmap((CUdeviceptr)regAddr + offset, ipcExpInfo[segment].size));
      }
      if (imported[segment]) {
        CUCHECKIGNORE(cuMemRelease(segmentHandles[segment]));
      }
    }
    if (regAddr) CUCHECKIGNORE(cuMemAddressFree((CUdeviceptr)regAddr, totalSize));
  }
  regAddr = NULL;
  goto exit;
}

static bool p2pHandleCmp(struct proxyMemHandle* a, struct proxyMemHandle* b) {
  struct ncclIpcImpInfo* ipcInfoA = (struct ncclIpcImpInfo*)a->handle;
  struct ncclIpcImpInfo* ipcInfoB = (struct ncclIpcImpInfo*)b->handle;
  return ipcInfoA->rmtRegAddr == ipcInfoB->rmtRegAddr && ipcInfoA->offset == ipcInfoB->offset &&
         ipcInfoA->legacyIpcCap == ipcInfoB->legacyIpcCap && ipcInfoA->numSegments == ipcInfoB->numSegments;
}

static ncclResult_t p2pProxyDeregister(struct ncclProxyConnection* connection, struct ncclProxyState* proxyState,
                                       void* reqBuff, int reqSize, int* done) {
  ncclResult_t ret = ncclSuccess;
  struct ncclIpcImpInfo* ipcInfo = (struct ncclIpcImpInfo*)reqBuff;
  if (reqSize != sizeof(struct ncclIpcImpInfo)) {
    WARN("Invalid P2P IPC deregister request size %d, expected %zu", reqSize, sizeof(struct ncclIpcImpInfo));
    return ncclInternalError;
  }

  struct proxyMemHandle memHandle = {};
  struct proxyMemHandle* deletedHandle;
  memHandle.handle = (void*)ipcInfo;
  deletedHandle = ncclIntruQueueDelete(&connection->proxyMemHandleQueue, &memHandle, p2pHandleCmp);
  if (deletedHandle == NULL) {
    WARN("P2P IPC deregister handle %p not found on connection %p", ipcInfo->rmtRegAddr, connection);
    ret = ncclInternalError;
    goto fail;
  }
  free(deletedHandle->handle);
  free(deletedHandle);

  NCCLCHECKGOTO(p2pDeregisterMemHandle(connection, proxyState, ipcInfo), ret, fail);

exit:
  *done = 1;
  return ret;
fail:
  goto exit;
}

struct ncclTransport p2pTransport = {"P2P",
                                     p2pCanConnect,
                                     {p2pSendSetup, p2pSendConnect, p2pSendFree, NULL, p2pSendProxySetup, NULL,
                                      p2pSendProxyFree, NULL, p2pProxyRegister, p2pProxyDeregister},
                                     {p2pRecvSetup, p2pRecvConnect, p2pRecvFree, NULL, p2pRecvProxySetup, NULL,
                                      p2pRecvProxyFree, NULL, p2pProxyRegister, p2pProxyDeregister}};

static void initCeOperation() {
  static int init = 0;
  if (!init) {
    useMemcpy = ncclParamP2pUseCudaMemcpy();
    if (useMemcpy) {
      p2pTransport.send.proxyConnect = p2pSendProxyConnect;
      p2pTransport.send.proxyProgress = p2pSendProxyProgress;
    }
    init = 1;
  }
}

// Function to check if P2P is using memcpy (for registration optimization)
bool ncclP2pUsesMemcpy() {
  initCeOperation(); // Ensure initialization
  return useMemcpy != 0;
}
