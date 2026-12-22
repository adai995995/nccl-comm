/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2016-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "comm.h"
#include "fabric/buffer_manager.h"
#include "fabric/buffer_pool.h"
#include "fabric/net_recv_trace.h"
#include "fabric/net_protocol.h"
#include "fabric/resource_registry.h"
#include "fabric/virtual_buffer.h"
#include "net.h"
#include "graph.h"
#include "proxy.h"
#include "collectives.h"
#include "gdrwrap.h"
#include "shmutils.h"
#include "p2p.h"
#include "profiler.h"
#include "transport.h"
#include "shm.h"
#include "compiler.h"
#include <new>
#include "register_inline.h"
#ifdef NCCL_BUFFER_FOOTPRINT_TRACE
#include "os.h"
#include "param.h"
#include <atomic>
#include <cstdio>
#include <ctime>
struct NetFootprint;
#endif

static_assert(sizeof(ncclNetHandle_t) <= CONNECT_SIZE, "NET Connect info is too large");

#define NCCL_NET_MAP_HOSTMEM 0
#define NCCL_NET_MAP_DEVMEM 1
#define NCCL_NET_MAP_SHARED_HOSTMEM 2
#define NCCL_NET_MAP_SHARED_DEVMEM 3
#define NCCL_NET_MAP_GDCMEM 4
#define NCCL_NET_MAP_MEMS 5

#define NCCL_NET_MAP_MASK_DEVMEM 0x40000000
#define NCCL_NET_MAP_MASK_SHARED 0x80000000
#define NCCL_NET_MAP_MASK_USED 0x20000000
#define NCCL_NET_MAP_MASK_OFFSET 0x1fffffff

#define NCCL_NET_MAP_OFFSET_BANK(mapStruct, offsetName) ((mapStruct)->offsets.offsetName >> 30)

#define NCCL_NET_MAP_OFFSET_NULL(mapStruct, offsetName) (((mapStruct)->offsets.offsetName >> 29) == 0)

#define NCCL_NET_MAP_GET_POINTER(mapStruct, cpuOrGpu, offsetName) \
  (NCCL_NET_MAP_OFFSET_NULL(mapStruct, offsetName) ? \
     NULL : \
     (mapStruct)->mems[NCCL_NET_MAP_OFFSET_BANK(mapStruct, offsetName)].cpuOrGpu##Ptr + \
       ((mapStruct)->offsets.offsetName & NCCL_NET_MAP_MASK_OFFSET))

#define NCCL_NET_MAP_DEV_MEM(mapStruct, offsetName) (((mapStruct)->offsets.offsetName & NCCL_NET_MAP_MASK_DEVMEM) != 0)

#define NCCL_NET_MAP_ADD_POINTER(mapStruct, shared, dev, memSize, offsetName) \
  do { \
    int bank = NCCL_NET_MAP_MASK_USED + (dev) * NCCL_NET_MAP_MASK_DEVMEM + (shared) * NCCL_NET_MAP_MASK_SHARED; \
    if ((shared) == 0) { \
      if (dev) { \
        (mapStruct)->offsets.offsetName = bank + (mapStruct)->mems[NCCL_NET_MAP_DEVMEM].size; \
        (mapStruct)->mems[NCCL_NET_MAP_DEVMEM].size += memSize; \
      } else { \
        (mapStruct)->offsets.offsetName = bank + (mapStruct)->mems[NCCL_NET_MAP_HOSTMEM].size; \
        (mapStruct)->mems[NCCL_NET_MAP_HOSTMEM].size += memSize; \
      } \
    } else { \
      (mapStruct)->offsets.offsetName = bank; \
    } \
  } while (0);

struct connectMapMem {
  char* gpuPtr;
  char* cpuPtr;
  ssize_t size;
  ncclIpcDesc ipcDesc;
  ncclShmIpcDesc_t attachDesc;
  ncclShmIpcDesc_t createDesc;
};

struct connectMap {
  char* local[NCCL_NUM_PROTOCOLS]; // Same-process fixed slices outside the legacy banks.
  bool pooledSend; // The proxy publishes each SIMPLE offset before granting credit.
  bool pooledRecv; // Stable address, execution-scoped SIMPLE receive offset.
  int sameProcess;
  int shared;
  int cudaDev;
  int channelId; // Selects the imported shared P2P buffer page.
  // First 3 bits of offsets determine the mem bank. 001 is host mem, 011 is dev mem, 101 is shared host mem and 111
  // is shared dev mem.
  struct connectMapMem mems[NCCL_NET_MAP_MEMS];
  // Offsets. 3 MSBs indicate mem bank, 111 indicates NULL.
  struct {
    uint32_t sendMem;
    uint32_t recvMem;
    uint32_t buffs[NCCL_NUM_PROTOCOLS];
  } offsets;
};

struct ncclNetLlPage {
  ncclNetLlPage* next;
  ncclLlLayout layout;
  char* base;
  size_t bytes;
  uint64_t id;
  ncclBufferRecord* record;
};

#if CUDART_VERSION >= 11030
// Construct only for a connector which reserved a VA. Parallel first uses
// on unrelated connectors should never wait on a context-wide driver lock.
struct netLl128Mapping {
  std::mutex mutex;
  CUmemAllocationProp prop = {};
  CUmemGenericAllocationHandle handle = {};
};
#endif

struct netProtocolState {
  ncclNetLlPage* ll;
  ncclContextPages* pages;
  ncclBufferManager* manager;
  ncclBufferRecord* record;
  size_t span;
  uint64_t id;
  bool trace;
  uint64_t localId, bypass, uses[NCCL_NUM_PROTOCOLS];

  void observe(int protocol, bool registered) {
    if (protocol == NCCL_PROTO_SIMPLE && registered) ++bypass;
    else ++uses[protocol];
  }
#if CUDART_VERSION >= 11030
  netLl128Mapping* mapping;
#endif
};

struct sendNetResources {
  netProtocolState protocol;
  ncclPoolClient* poolClient;
  ncclPoolLease lease; // One operation at a time on this dedicated proxy queue.
  uint64_t acquisitions;
  bool globalIb;
  bool cacheEligible;
#ifdef NCCL_BUFFER_FOOTPRINT_TRACE
  NetFootprint* footprint;
#endif
  struct connectMap map;
  ncclBufferRecord* bufferRecord;
  void* netSendComm;
  struct ncclSendMem* sendMem;
  struct ncclRecvMem* recvMem;

  int tpRank;
  int tpLocalRank;
  int tpRemoteRank;
  int netDev;
  enum ncclTopoGdrMode useGdr;
  int useDmaBuf;
  int maxRecvs;
  uint64_t* gdcSync;
  void* gdrDesc;
  int shared;
  int channelId;
  int connIndex;
  int sameDevice;  // proxy and kernel are on the same CUDA device
  char* buffers[NCCL_NUM_PROTOCOLS];
  ssize_t buffSizes[NCCL_NUM_PROTOCOLS];
  void* mhandles[NCCL_NUM_PROTOCOLS];
  uint64_t step;
  uint64_t llLastCleaning;
  int netDeviceVersion;
  ncclNetDeviceType netDeviceType;
  ncclNetDeviceHandle_t* netDeviceHandle;
  size_t maxP2pBytes;
  ncclResourceRegistry* registry; // Owner context, never copied into the connect map.
  uint64_t bankId;
  bool registered[NCCL_NUM_PROTOCOLS];
  bool poolEligible;
  ncclVirtualBuffer<struct ncclNetFifoPage> simple;
#if defined(NCCL_NET_RECV_TRACE) && defined(NCCL_OS_LINUX)
  int tracePeer;
#endif
};

// Only idle, unregistered SIMPLE data pages are linked into the context.
// A live connection owns its page exclusively, including during graph replay.
struct ncclNetFifoPage {
#ifdef NCCL_BUFFER_FOOTPRINT_TRACE
  uint64_t footprintId; // Stable when this physical page returns to the pool.
#endif
  ncclPreparedPage allocation;
  ncclNetFifoPage* next;
  char* base;
  size_t bytes;
  int channel;
  bool send;
  int refs;
  ncclBufferRecord* record;
  void retain() { ++refs; }
};

// Fallback for endpoint-private or external plugin registrations.
struct recvPageMr {
  ncclPoolSlot* slot;
  void* handle;
  recvPageMr* next;
};

struct recvNetResources {
  netProtocolState protocol;
  ncclPoolClient* poolClient;
  bool globalIb;
  recvPageMr* registrations;
  ncclPoolLease lease; // Dedicated receive queues serialize operations on this connector.
  uint64_t acquisitions;
#ifdef NCCL_BUFFER_FOOTPRINT_TRACE
  NetFootprint* footprint;
#endif
  bool poolEligible;
  bool registered[NCCL_NUM_PROTOCOLS];
  ncclVirtualBuffer<ncclNetFifoPage> simple;
  struct connectMap map;
  ncclBufferRecord* bufferRecord;
  void* netListenComm;
  void* netRecvComm;
  struct ncclSendMem* sendMem;
  struct ncclRecvMem* recvMem;

  int tpRank;
  int tpLocalRank;
  int tpRemoteRank;
  int tpRemoteProxyRank;
  int netDev;
  enum ncclTopoGdrMode useGdr;
  int useDmaBuf;
  enum ncclTopoFlushType needFlush;
  int maxRecvs;
  uint64_t* gdcSync;
  uint64_t* gdcFlush;
  void* gdrDesc;
  int shared;
  int channelId;
  int connIndex;
  int sameDevice;  // proxy and kernel are on the same CUDA device
  char* buffers[NCCL_NUM_PROTOCOLS];
  ssize_t buffSizes[NCCL_NUM_PROTOCOLS];
  void* mhandles[NCCL_NUM_PROTOCOLS];
  uint64_t step;
  uint64_t llLastCleaning;
  int netDeviceVersion;
  ncclNetDeviceType netDeviceType;
  ncclNetDeviceHandle_t* netDeviceHandle;
  size_t maxP2pBytes;
  ncclResourceRegistry* registry; // Owner context, never copied into the connect map.
  uint64_t bankId;
#if defined(NCCL_NET_RECV_TRACE) && defined(NCCL_OS_LINUX)
  uint64_t traceId;
  int tracePeer;
#endif
};

struct netRegInfo {
  uintptr_t buffer;
  size_t size;
  // Number of physical mapped segments that a buffer spans
  int numSegments;
};

/* Determine if two peers can communicate with NET */
static ncclResult_t canConnect(int* ret, struct ncclComm* comm, struct ncclTopoGraph* graph, struct ncclPeerInfo* info1,
                               struct ncclPeerInfo* info2) {
  *ret = 1;
  if (info1->hostHash == info2->hostHash) {
    // If on the same host, check intra-node net is not disabled.
    NCCLCHECK(ncclTopoCheckNet(comm->topo, info1->rank, info2->rank, ret));
  }
  return ncclSuccess;
}

NCCL_PARAM(NetSharedBuffers, "NET_SHARED_BUFFERS", -2);
NCCL_PARAM(NetSharedComms, "NET_SHARED_COMMS", 1);

struct setupReq {
  bool poolEligible;
  bool cacheEligible;
#if defined(NCCL_NET_RECV_TRACE) && defined(NCCL_OS_LINUX)
  int tracePeer;
#endif
  int tpRank;
  int tpLocalRank;
  int tpRemoteRank;
  int shared;
  int netDev;
  enum ncclTopoGdrMode useGdr;
  enum ncclTopoFlushType needFlush;
  int channelId;
  int connIndex;
  int sameDevice;  // proxy and kernel are on the same CUDA device
};

NCCL_PARAM(NetProtocolDefer, "NET_PROTOCOL_DEFER", 1);
NCCL_PARAM(NetProtocolTrace, "NET_PROTOCOL_TRACE", 0);
NCCL_PARAM(NetSendPool, "NET_SEND_POOL", 1);
NCCL_PARAM(NetOptionalRecvCompletion, "NET_OPTIONAL_RECV_COMPLETION", 1);

// A shared registration does not share queue or credit state.
ncclBufferArena* ncclNetSendArena(ncclConnector* c) {
  auto* connection = c->proxyConn.connection;
  if (!c->proxyConn.sameProcess || !connection || !connection->transportResources) return nullptr;
  return static_cast<sendNetResources*>(connection->transportResources)->simple.arena;
}

ncclBufferArena* ncclNetRecvArena(ncclConnector* c) {
  auto* connection = c->proxyConn.connection;
  if (!c->proxyConn.sameProcess || !connection || !connection->transportResources) return nullptr;
  return static_cast<recvNetResources*>(connection->transportResources)->simple.arena;
}

static bool useContextPage(ncclComm* comm, int connIndex) {
  return ncclParamDevicePool() == 1 && connIndex == 0 &&
         comm->intraRanks == 1 && !comm->MNNVL && comm->runtimeConn && comm->context &&
         ncclBufferPages(comm->context->bufferManager);
}

static void logNetLink(ncclComm* comm, ncclConnector* connector, int peer, const setupReq& req, bool send) {
  const int* ids = comm->topParentRanks;
  INFO(NCCL_ALLOC,
       "NET_LINK conn=%p local=%d peer=%d proxy=%d channel=%d index=%d dir=%s shared=%d producer=%d connector=%p",
       connector->proxyConn.connection, ids[comm->rank], ids[peer], connector->proxyConn.tpRank, req.channelId,
       req.connIndex, send ? "send" : "recv", req.shared, req.tpLocalRank, connector);
}

// Common function to initialize network attributes from a ncclComm
static void populateCommNetAttrs(struct ncclComm* comm, struct ncclConnector* conn, ncclNetAttr_t* netAttr) {
  *netAttr = NCCL_NET_ATTR_INIT;
  netAttr->sendCommAttr.minConcurrentPeers = 1;
  netAttr->sendCommAttr.minFlowsPerPeer = 1;

  netAttr->recvCommAttr.minConcurrentPeers = 1;
  netAttr->recvCommAttr.minFlowsPerPeer = 1;

  if (conn->p2pOnly) {
    size_t maxConcPeers = comm->p2pnChannels * NCCL_MAX_DEV_WORK_P2P_PER_BATCH;
    if (comm->nRanks < maxConcPeers) maxConcPeers = comm->nRanks;

    netAttr->sendCommAttr.maxConcurrentPeers = maxConcPeers;
    netAttr->sendCommAttr.maxFlowsPerPeer = comm->p2pnChannelsPerPeer;
    netAttr->recvCommAttr.maxConcurrentPeers = maxConcPeers;
    netAttr->recvCommAttr.maxFlowsPerPeer = comm->p2pnChannelsPerPeer;
    netAttr->op =
      BIT(ncclFuncSend) | BIT(ncclFuncRecv) | BIT(ncclFuncAlltoAll) | BIT(ncclFuncScatter) | BIT(ncclFuncGather);
  } else {
    size_t maxConcPeers = (NCCL_MAX_TREE_ARITY - 1) * 2;
    if (comm->nRanks < maxConcPeers) maxConcPeers = comm->nRanks;
    netAttr->sendCommAttr.maxConcurrentPeers = maxConcPeers;
    netAttr->sendCommAttr.maxFlowsPerPeer = comm->nChannels;
    netAttr->recvCommAttr.maxConcurrentPeers = maxConcPeers;
    netAttr->recvCommAttr.maxFlowsPerPeer = comm->nChannels;
  }
}

// Apply the netAttr to the netComm
void setNetAttrs(struct ncclProxyState* proxyState, ncclNetAttr_t* netAttr) {
  if (proxyState->ncclNet->setNetAttr) {
    proxyState->ncclNet->setNetAttr(proxyState->netContext, netAttr);
    proxyState->netAttr = *netAttr;
  }
}

void printNetAttrs(ncclNetAttr_t* netAttr, const char* task) {
  const int opBufLen = ncclNumFuncs * 32;
  char opBuf[opBufLen] = "";
  const int algoBufLen = NCCL_NUM_ALGORITHMS * 32;
  char algoBuf[algoBufLen] = "";
  const int protoBufLen = NCCL_NUM_PROTOCOLS * 32;
  char protoBuf[protoBufLen] = "";

  ncclBitsToString(netAttr->op, MASK(ncclNumFuncs), (const char* (*)(int))ncclFuncToString, opBuf, opBufLen, "*");
  ncclBitsToString(netAttr->algo, MASK(NCCL_NUM_ALGORITHMS), ncclAlgoToString, algoBuf, algoBufLen, "*");
  ncclBitsToString(netAttr->proto, MASK(NCCL_NUM_PROTOCOLS), ncclProtoToString, protoBuf, protoBufLen, "*");

  TRACE(NCCL_NET,
        "%s hints, send peers/flows: [%d-%d][%d-%d] recv peers/flows: [%d-%d][%d-%d] op: %s algo: %s proto: %s", task,
        netAttr->sendCommAttr.minConcurrentPeers, netAttr->sendCommAttr.maxConcurrentPeers,
        netAttr->sendCommAttr.minFlowsPerPeer, netAttr->sendCommAttr.maxFlowsPerPeer,
        netAttr->recvCommAttr.minConcurrentPeers, netAttr->recvCommAttr.maxConcurrentPeers,
        netAttr->recvCommAttr.minFlowsPerPeer, netAttr->recvCommAttr.maxFlowsPerPeer, opBuf, algoBuf, protoBuf);
}

// Set the netAttr for a transfer operation
void setXferNetAttrs(struct ncclProxyState* proxyState, struct ncclProxyArgs* args, int send) {
  ncclNetAttr_t netAttr;

  if (!proxyState->ncclNet->setNetAttr) return;

  netAttr = proxyState->netAttr;

  if (send) {
    netAttr.sendCommAttr.maxConcurrentPeers = args->nPeers;
    netAttr.sendCommAttr.minConcurrentPeers = args->minPeers;
    netAttr.sendCommAttr.maxFlowsPerPeer = args->nChannels;
    netAttr.sendCommAttr.minFlowsPerPeer = args->nChannels;
  } else {
    netAttr.recvCommAttr.maxConcurrentPeers = args->nPeers;
    netAttr.recvCommAttr.minConcurrentPeers = args->minPeers;
    netAttr.recvCommAttr.maxFlowsPerPeer = args->nChannels;
    netAttr.recvCommAttr.minFlowsPerPeer = args->nChannels;
  }

  netAttr.op = BIT(args->collAPI);
  // algo/proto are undefined for p2p
  if (args->collAPI < NCCL_NUM_FUNCTIONS) {
    netAttr.algo = BIT(args->algorithm);
    netAttr.proto = BIT(args->protocol);
  }

  if (memcmp(&proxyState->netAttr, &netAttr, sizeof(netAttr))) {
    setNetAttrs(proxyState, &netAttr);
    printNetAttrs(&netAttr, send ? "send" : "recv");
  }
}

// Forward declaration
static ncclResult_t sendProxyProgress(struct ncclProxyState* proxyState, struct ncclProxyArgs* args);

// Returns the flags to be used by a call to cuMemGetHandleForAddressRange.
static inline int getHandleForAddressRangeFlags(ncclTopoGdrMode useGdr) {
  int flags = 0;
#if CUDA_VERSION >= 12080
  // Force mapping on PCIe on systems with both PCI and C2C attachments.
  if (useGdr == ncclTopoGdrModePci) flags = CU_MEM_RANGE_FLAG_DMA_BUF_MAPPING_TYPE_PCIE;
#endif
  return flags;
}

/* Determine if we will use this transport for this peer and return connect
 * information for this peer */
static ncclResult_t sendSetup(struct ncclComm* comm, struct ncclTopoGraph* graph, struct ncclPeerInfo* myInfo,
                              struct ncclPeerInfo* peerInfo, struct ncclConnect* connectInfo,
                              struct ncclConnector* send, int channelId, int connIndex) {
  struct setupReq req = {0};

  // Native P2P shared FIFOs are scoped to this proxy service.
  send->conn.shared = req.shared = graph || connIndex == 0 ? 0 :
                                   ncclParamNetSharedBuffers() != -2 ? ncclParamNetSharedBuffers() : 1;
  req.channelId = channelId;
  req.connIndex = connIndex;

  int proxyRank;
  int64_t netId;
  NCCLCHECK(ncclTopoGetNetDev(comm, myInfo->rank, graph, channelId, peerInfo->rank, &netId, &req.netDev, &proxyRank));
  NCCLCHECK(ncclTopoCheckGdr(comm->topo, myInfo->rank, netId, 1, &req.useGdr));
  send->conn.flags |= req.useGdr ? NCCL_DIRECT_NIC : 0;

#if defined(NCCL_NET_RECV_TRACE) && defined(NCCL_OS_LINUX)
  req.tracePeer = (comm->topParentRanks)[peerInfo->rank];
#endif
  req.poolEligible = useContextPage(comm, connIndex) && proxyRank == myInfo->rank;
  req.cacheEligible = req.poolEligible && graph == &comm->graphs[NCCL_ALGO_RING];

  NCCLCHECK(ncclProxyConnect(comm, TRANSPORT_NET, 1, proxyRank, &send->proxyConn));
  req.tpLocalRank = comm->topParentLocalRanks[comm->localRank];
  req.tpRank = comm->topParentRanks[myInfo->rank];
  req.tpRemoteRank = comm->topParentRanks[peerInfo->rank];
  req.sameDevice = (comm->peerInfo[proxyRank].cudaDev == comm->cudaDev);
  NCCLCHECK(ncclProxyCallBlocking(comm, &send->proxyConn, ncclProxyMsgSetup, &req, sizeof(req), NULL, 0));
  logNetLink(comm, send, peerInfo->rank, req, true);

  if (proxyRank == myInfo->rank) {
    INFO(NCCL_INIT | NCCL_NET, "Channel %02d/%d : %d[%d] -> %d[%d] [send] via NET/%s/%d%s%s%s", channelId, connIndex,
         myInfo->rank, myInfo->nvmlDev, peerInfo->rank, peerInfo->nvmlDev, comm->ncclNet->name, req.netDev,
         req.useGdr ? "/GDRDMA" : "", req.useGdr == ncclTopoGdrModePci ? "(PCI)" : "", req.shared ? "/Shared" : "");
  } else {
    INFO(NCCL_INIT | NCCL_NET, "Channel %02d/%d : %d[%d] -> %d[%d] [send] via NET/%s/%d(%d)%s%s%s", channelId,
         connIndex, myInfo->rank, myInfo->nvmlDev, peerInfo->rank, peerInfo->nvmlDev, comm->ncclNet->name, req.netDev,
         proxyRank, req.useGdr ? "/GDRDMA" : "", req.useGdr == ncclTopoGdrModePci ? "(PCI)" : "",
         req.shared ? "/Shared" : "");
  }
  memcpy(connectInfo->data, &comm->topParentRanks[proxyRank], sizeof(int));
  memcpy((uint8_t*)connectInfo + sizeof(ncclNetHandle_t), &req.useGdr, sizeof(int));
  return ncclSuccess;
}

// GDRCOPY support: TAIL_ENABLE When enabled locates the RX proxy tail in CUDA memory
NCCL_PARAM(GdrCopySyncEnable, "GDRCOPY_SYNC_ENABLE", 1);
// GDRCOPY support: FLUSH_ENABLE When enabled uses a PCI-E read to flush GDRDMA buffers
NCCL_PARAM(GdrCopyFlushEnable, "GDRCOPY_FLUSH_ENABLE", 0);

static const char* ncclTopoFlushTypeStr(enum ncclTopoFlushType flush) {
  switch (flush) {
  case ncclTopoFlushNone:
    return "None";
  case ncclTopoFlushAlways:
    return "Always";
  case ncclTopoFlushC2c:
    return "C2c";
  default:
    return "Unknown";
  }
}

/* Setup recv connector */
static ncclResult_t recvSetup(struct ncclComm* comm, struct ncclTopoGraph* graph, struct ncclPeerInfo* myInfo,
                              struct ncclPeerInfo* peerInfo, struct ncclConnect* connectInfo,
                              struct ncclConnector* recv, int channelId, int connIndex) {
  struct setupReq req = {0};

#if defined(NCCL_NET_RECV_TRACE) && defined(NCCL_OS_LINUX)
  req.tracePeer = (comm->topParentRanks)[peerInfo->rank];
#endif
  recv->conn.shared = req.shared = graph || connIndex == 0 ? 0 :
                                   ncclParamNetSharedBuffers() != -2 ? ncclParamNetSharedBuffers() : 1;
  req.poolEligible = useContextPage(comm, connIndex);
  req.channelId = channelId;
  req.connIndex = connIndex;

  // Use myInfo->rank for peerRank as receiver uses its own netdev
  int proxyRank;
  int64_t netId;
  NCCLCHECK(ncclTopoGetNetDev(comm, myInfo->rank, graph, channelId, /*peerRank=*/myInfo->rank, &netId, &req.netDev,
                              &proxyRank));
  NCCLCHECK(ncclTopoCheckGdr(comm->topo, myInfo->rank, netId, 0, &req.useGdr));
  recv->conn.flags |= req.useGdr ? NCCL_DIRECT_NIC : 0;

  // Determine whether we need to flush the GDR buffer on recv or not
  if (req.useGdr) NCCLCHECK(ncclTopoNeedFlush(comm, netId, req.netDev, myInfo->rank, &req.needFlush));

  // We don't support PXN on receive yet
  NCCLCHECK(ncclProxyConnect(comm, TRANSPORT_NET, 0, myInfo->rank, &recv->proxyConn));

  req.tpLocalRank = comm->topParentLocalRanks[comm->localRank];
  req.tpRank = comm->topParentRanks[myInfo->rank];
  req.tpRemoteRank = comm->topParentRanks[peerInfo->rank];
  req.sameDevice = (comm->peerInfo[proxyRank].cudaDev == comm->cudaDev);
  NCCLCHECK(ncclProxyCallBlocking(comm, &recv->proxyConn, ncclProxyMsgSetup, &req, sizeof(req), connectInfo,
                                  sizeof(ncclNetHandle_t)));
  logNetLink(comm, recv, peerInfo->rank, req, false);
  memcpy((uint8_t*)connectInfo + sizeof(ncclNetHandle_t), &req.useGdr, sizeof(int));
  enum ncclTopoFlushType logFlush = req.needFlush;
  // recvProxyConnect() later clears needFlush when FORCE_PCIE maps the GDRCopy sync word on PCIe.
  if (req.useGdr && ncclGdrCopy && recv->proxyConn.sameProcess && req.sameDevice && ncclParamGdrCopySyncEnable() &&
      ncclGdcPinFlag(req.needFlush) == GDR_PIN_FLAG_FORCE_PCIE) {
    logFlush = ncclTopoFlushNone;
  }
  INFO(NCCL_INIT | NCCL_NET, "Channel %02d/%d : %d[%d] -> %d[%d] [receive] via NET/%s/%d%s%s%s%s%s", channelId,
       connIndex, peerInfo->rank, peerInfo->nvmlDev, myInfo->rank, myInfo->nvmlDev, comm->ncclNet->name, req.netDev,
       req.useGdr ? "/GDRDMA" : "", req.useGdr == ncclTopoGdrModePci ? "(PCI)" : "", req.shared ? "/Shared" : "",
       req.useGdr ? "/flush=" : "", req.useGdr ? ncclTopoFlushTypeStr(logFlush) : "");
  return ncclSuccess;
}

static ncclResult_t netMapShm(struct ncclComm* comm, struct ncclProxyConnector* proxyConn, struct connectMapMem* mem) {
  NCCLCHECK(ncclShmImportShareableBuffer(comm, proxyConn->rank, &mem->createDesc, (void**)&mem->cpuPtr,
                                         (void**)&mem->gpuPtr, &mem->attachDesc));
  return ncclSuccess;
}

static ncclResult_t netCreateShm(struct ncclProxyState* proxyState, struct connectMapMem* mem) {
  // The proxy only needs CPU access to this buffer (the sender registers its own mapping).
  NCCLCHECK(ncclShmAllocateShareableBuffer(mem->size, !proxyState->cuMemHostEnabled, &mem->createDesc,
                                           (void**)&mem->cpuPtr, nullptr));
  return ncclSuccess;
}

static ncclResult_t netDumpMap(struct connectMap* map) {
  printf("Dump map same process %d shared %d\n", map->sameProcess, map->shared);
  struct connectMapMem* mem = map->mems + NCCL_NET_MAP_HOSTMEM;
  printf("Mem 0: Host mem (%zx B) CPU %p GPU %p\n", mem->size, mem->cpuPtr, mem->gpuPtr);
  mem = map->mems + NCCL_NET_MAP_DEVMEM;
  printf("Mem 1: Vid  mem (%zx B) CPU %p GPU %p\n", mem->size, mem->cpuPtr, mem->gpuPtr);
  mem = map->mems + NCCL_NET_MAP_SHARED_HOSTMEM;
  printf("Mem 2: Shared Host mem (%zx B) CPU %p GPU %p\n", mem->size, mem->cpuPtr, mem->gpuPtr);
  mem = map->mems + NCCL_NET_MAP_SHARED_DEVMEM;
  printf("Mem 3: Shared Vid mem (%zx B) CPU %p GPU %p\n", mem->size, mem->cpuPtr, mem->gpuPtr);
  printf("SendMem -> Used %d Bank %d Offset %x, cpu %p gpu %p\n", map->offsets.sendMem & NCCL_NET_MAP_MASK_USED ? 1 : 0,
         NCCL_NET_MAP_OFFSET_BANK(map, sendMem), map->offsets.sendMem & NCCL_NET_MAP_MASK_OFFSET,
         NCCL_NET_MAP_GET_POINTER(map, cpu, sendMem), NCCL_NET_MAP_GET_POINTER(map, gpu, sendMem));
  printf("RecvMem -> Used %d Bank %d Offset %x, cpu %p gpu %p\n", map->offsets.recvMem & NCCL_NET_MAP_MASK_USED ? 1 : 0,
         NCCL_NET_MAP_OFFSET_BANK(map, recvMem), map->offsets.recvMem & NCCL_NET_MAP_MASK_OFFSET,
         NCCL_NET_MAP_GET_POINTER(map, cpu, recvMem), NCCL_NET_MAP_GET_POINTER(map, gpu, recvMem));
  for (int p = 0; p < NCCL_NUM_PROTOCOLS; p++) {
    printf("Proto %d -> Used %d Bank %d Offset %x, cpu %p, gpu %p\n", p,
           map->offsets.buffs[p] & NCCL_NET_MAP_MASK_USED ? 1 : 0, NCCL_NET_MAP_OFFSET_BANK(map, buffs[p]),
           map->offsets.buffs[p] & NCCL_NET_MAP_MASK_OFFSET, NCCL_NET_MAP_GET_POINTER(map, cpu, buffs[p]),
           NCCL_NET_MAP_GET_POINTER(map, gpu, buffs[p]));
  }
  printf("End of dump\n");
  return ncclSuccess;
}

struct netSendConnectArgs {
  ncclNetHandle_t handle;
  ncclNetAttr_t netAttr;
};

struct netRecvConnectArgs {
  int proxyRank;
  ncclNetAttr_t netAttr;
};

#ifdef NCCL_BUFFER_FOOTPRINT_TRACE
static size_t netBufferBytes(void* ptr, size_t requested, bool managed);

struct NetFootprintFiles {
  FILE *owner = nullptr, *use = nullptr, *shared = nullptr;
  NetFootprintFiles() {
    const char* dir = ncclGetEnv("NCCL_BUFFER_PLAN_TRACE_DIR");
    if (!dir || !*dir) return;
    auto create = [dir](const char* kind) -> FILE* {
      char path[4096];
      int n = snprintf(path, sizeof(path), "%s/net%s-%llu.csv", dir, kind, (unsigned long long)ncclOsGetPid());
      return n > 0 && size_t(n) < sizeof(path) ? fopen(path, "wx") : nullptr;
    };
    owner = create("owner");
    use = create("use");
    shared = create("shared");
    if (!owner || !use || !shared) {
      WARN("Cannot create NET footprint trace");
      return;
    }
    fprintf(owner, "device,comm,rank,channel,peer,send,index,protocol,page,offset,bytes,requested,allocated,read\n");
    fprintf(shared, "device,send,requested,allocated,published\n");
    fprintf(use, "device,comm,rank,channel,peer,send,index,protocol,page,op,start_ns,end_ns\n");
  }
  ~NetFootprintFiles() {
    if (owner) fclose(owner);
    if (use) fclose(use);
    if (shared) fclose(shared);
  }
  void incomplete(unsigned count) {
    fprintf(use, "0,0,0,0,0,0,0,0,0,0,0,%u\n", count);
    fflush(use);
    WARN("Incomplete NET footprint trace (%u skipped or unfinished intervals)", count);
  }
};

// One writer per private connector. Reserve storage at Connect and dump after
// proxy progress stops. Neither file I/O nor allocation occurs in progress.
struct NetFootprint {
  struct Event {
    uint64_t op, start, end;
    int protocol;
  };
  static constexpr unsigned capacity = 8192;
  Event events[capacity];
  unsigned count = 0, dropped = 0;
  uint64_t start = 0, page[NCCL_NUM_PROTOCOLS] = {};
  NetFootprintFiles* files;
  unsigned long long comm;
  int dev, rank, channel, peer, send, index;

  static NetFootprintFiles& output() {
    static NetFootprintFiles f;
    return f;
  }
  static uint64_t nextId() {
    static std::atomic<uint64_t> id{0};
    return id.fetch_add(1, std::memory_order_relaxed) + 1;
  }
  static uint64_t now() {
    struct timespec ts;
    return clock_gettime(CLOCK_MONOTONIC, &ts) == 0 ? uint64_t(ts.tv_sec) * 1000000000 + ts.tv_nsec : 0;
  }

  template<typename R>
  static void attach(ncclComm* c, ncclProxyConnection* conn, R* r) {
    // Exclude PXN/imports, native multiplexed P2P banks, and offloaded NICs.
    if (!r || r->footprint || !r->sameDevice || r->shared || !r->useGdr ||
        !conn->needsProxyProgress || r->netDeviceHandle) return;
    auto& files = output();
    if (!files.owner || !files.use) return;
    int peer = 0;
    while (peer < c->nRanks && c->topParentRanks[peer] != r->tpRemoteRank) ++peer;
    if (peer == c->nRanks) return files.incomplete(1);
    auto* t = new (std::nothrow) NetFootprint;
    if (!t) return files.incomplete(1);
    t->files = &files;
    t->dev = c->cudaDev;
    t->comm = c->commHash;
    t->rank = c->rank;
    t->channel = r->channelId;
    t->peer = peer;
    t->send = conn->send;
    t->index = r->connIndex;
    const uint64_t id = nextId();
    for (int p = 0; p < NCCL_NUM_PROTOCOLS; ++p) {
      if (!NCCL_NET_MAP_DEV_MEM(&r->map, buffs[p])) continue; // E.g. LL sends use host memory.
      const int bank = NCCL_NET_MAP_OFFSET_BANK(&r->map, buffs[p]);
      const auto& m = r->map.mems[bank];
      if (bank == NCCL_NET_MAP_DEVMEM) {
        t->page[p] = id;
      } else if (bank == NCCL_NET_MAP_SHARED_DEVMEM && p == NCCL_PROTO_SIMPLE && r->simple.view) {
        auto& pooled = r->simple.view->footprintId;
        if (!pooled) pooled = nextId();
        t->page[p] = pooled;
      } else {
        ++t->dropped;
        continue;
      }
      size_t bytes = netBufferBytes(m.gpuPtr, m.size, true);
      if (fprintf(files.owner, "%d,%llu,%d,%d,%d,%d,%d,%d,%llu,%u,%zu,%zu,%zu,0\n", t->dev, t->comm,
                  t->rank, t->channel, t->peer, t->send, t->index, p, (unsigned long long)t->page[p],
                  unsigned(r->map.offsets.buffs[p] & NCCL_NET_MAP_MASK_OFFSET), size_t(r->buffSizes[p]),
                  size_t(m.size), bytes ? bytes : size_t(m.size)) < 0) ++t->dropped;
    }
    if (fflush(files.owner)) ++t->dropped;
    r->footprint = t;
  }

  bool uses(int p, ncclProxySubArgs* sub) const {
    return page[p] && !(p == NCCL_PROTO_SIMPLE && sub->reg);
  }
  void begin(uint64_t ns) {
    if (!ns || start) ++dropped;
    start = ns;
  }
  void finish(ncclProxyArgs* args, ncclProxySubArgs* sub) {
    if (!uses(args->protocol, sub)) return;
    const uint64_t end = now();
    if (!start || start >= end || count == capacity || args->commHash != comm) ++dropped;
    else events[count++] = {args->opCount, start, end, args->protocol};
    start = 0;
  }
  ~NetFootprint() {
    if (start) ++dropped;
    for (unsigned i = 0; i < count; ++i) {
      const auto& e = events[i];
      if (fprintf(files->use, "%d,%llu,%d,%d,%d,%d,%d,%d,%llu,%llu,%llu,%llu\n", dev, comm, rank,
                  channel, peer, send, index, e.protocol, (unsigned long long)page[e.protocol],
                  (unsigned long long)e.op, (unsigned long long)e.start, (unsigned long long)e.end) < 0) ++dropped;
    }
    if (fflush(files->use)) ++dropped;
    if (dropped) files->incomplete(dropped);
  }
};
#endif

// Publish ranges only after a successful Connect reply and local map setup.
// A PXN proxy can be in this process but own a different context's allocation.
template <typename Resources>
static Resources* bindNetBank(ncclComm* comm, ncclConnector* connector) {
  auto* connection = connector->proxyConn.connection;
  if (!connector->proxyConn.sameProcess || !connection ||
      COMPILER_ATOMIC_LOAD(&connection->state, std::memory_order_acquire) != connConnected) return nullptr;
  auto* r = static_cast<Resources*>(connection->transportResources);
#ifdef NCCL_BUFFER_FOOTPRINT_TRACE
  NetFootprint::attach(comm, connection, r);
#endif
  if (!r || !comm->context || r->registry != &comm->context->resourceRegistry) return nullptr;
  if (r->protocol.trace) r->protocol.localId = comm->registryEntry.row.localId;
  if (auto* page = r->protocol.ll) {
    const size_t offset = r->map.local[NCCL_PROTO_LL] - page->base;
    r->registry->bind(connector, page->id, NCCL_PROTO_LL, offset, r->buffSizes[NCCL_PROTO_LL]);
  }
  if (r->bankId) {
    for (int p = 0; p < NCCL_NUM_PROTOCOLS; ++p) {
      if (NCCL_NET_MAP_OFFSET_BANK(&r->map, buffs[p]) != NCCL_NET_MAP_DEVMEM) continue;
      r->registry->bind(connector, r->bankId, p, r->map.offsets.buffs[p] & NCCL_NET_MAP_MASK_OFFSET, r->buffSizes[p]);
    }
  }
  return r;
}

static ncclResult_t sendConnect(struct ncclComm* comm, struct ncclConnect* connectInfo, int nranks, int rank,
                                struct ncclConnector* send) {
  struct connectMap* map = (connectMap*)send->transportResources;
  void* opId;
  int recvUseGdr;

  memcpy(&recvUseGdr, (uint8_t*)connectInfo + sizeof(ncclNetHandle_t), sizeof(int));
  if (!recvUseGdr) send->conn.flags &= ~NCCL_DIRECT_NIC;

  // map isn't allocated thus this op hasn't been submitted yet
  if (!map) {
    // Setup device pointers
    NCCLCHECK(ncclCalloc(&map, 1));
    send->transportResources = map;
    opId = send;
    INFO(NCCL_PROXY, "sendConnect ncclProxyCallAsync opId=%p", opId);
    netSendConnectArgs args = {0};
    memcpy(&args.handle, connectInfo, sizeof(ncclNetHandle_t));

    populateCommNetAttrs(comm, send, &args.netAttr);

    NCCLCHECK(ncclProxyCallAsync(comm, &send->proxyConn, ncclProxyMsgConnect, &args, sizeof(netSendConnectArgs),
                                 sizeof(struct connectMap), opId));
  } else {
    opId = send;
  }

  ncclResult_t ret;
  ret = ncclPollProxyResponse(comm, &send->proxyConn, map, opId);
  if (ret != ncclSuccess) {
    if (ret != ncclInProgress) {
      free(map);
      send->transportResources = NULL;
    }
    return ret;
  }
  INFO(NCCL_PROXY, "sendConnect ncclPollProxyResponse opId=%p", opId);

  if (map->sameProcess && !ncclCuMemEnable()) {
    if (map->cudaDev != comm->cudaDev) {
      // Enable P2P access for Legacy IPC
      cudaError_t err = cudaDeviceEnablePeerAccess(map->cudaDev, 0);
      if (err == cudaErrorPeerAccessAlreadyEnabled) {
        cudaGetLastError();
      } else if (err != cudaSuccess) {
        WARN("failed to peer with device %d: %d %s", map->cudaDev, err, cudaGetErrorString(err));
        return ncclInternalError;
      }
    }
  } else if (!(map->sameProcess && map->cudaDev == comm->cudaDev)) {
    if (!map->sameProcess) NCCLCHECK(netMapShm(comm, &send->proxyConn, map->mems + NCCL_NET_MAP_HOSTMEM));
    if (map->mems[NCCL_NET_MAP_DEVMEM].size) {
      map->mems[NCCL_NET_MAP_DEVMEM].gpuPtr = NULL;
      // NET transport import: No ownerVA available, mark as Persist (do not release)
      NCCLCHECK(ncclP2pImportShareableBuffer(comm, send->proxyConn.rank, map->mems[NCCL_NET_MAP_DEVMEM].size,
                                             &map->mems[NCCL_NET_MAP_DEVMEM].ipcDesc,
                                             (void**)&map->mems[NCCL_NET_MAP_DEVMEM].gpuPtr, nullptr, ncclMemPersist));
      map->mems[NCCL_NET_MAP_DEVMEM].cpuPtr = NULL;
    }
    if (map->mems[NCCL_NET_MAP_SHARED_DEVMEM].size) {
      void** sharedDevMemPtr =
        comm->proxyState->sharedDevMems + send->proxyConn.tpLocalRank;
      if (sharedDevMemPtr == nullptr) return ncclInternalError;
      if (*sharedDevMemPtr == NULL) {
        map->mems[NCCL_NET_MAP_SHARED_DEVMEM].gpuPtr = NULL;
        // NET transport shared import: No ownerVA, mark as Persist (do not release)
        NCCLCHECK(ncclP2pImportShareableBuffer(comm, send->proxyConn.rank, map->mems[NCCL_NET_MAP_SHARED_DEVMEM].size,
                                               &map->mems[NCCL_NET_MAP_SHARED_DEVMEM].ipcDesc, sharedDevMemPtr, nullptr,
                                               ncclMemPersist));
      }
      map->mems[NCCL_NET_MAP_SHARED_DEVMEM].gpuPtr = (char*)(*sharedDevMemPtr);
      map->mems[NCCL_NET_MAP_SHARED_DEVMEM].cpuPtr = NULL;
    }
  }
  // NCCLCHECK(netDumpMap(map));

  struct ncclSendMem* sendMem = (struct ncclSendMem*)NCCL_NET_MAP_GET_POINTER(map, gpu, sendMem);
  void* gdcMem = map->mems[NCCL_NET_MAP_GDCMEM].gpuPtr;
  send->conn.head = gdcMem ? (uint64_t*)gdcMem : &sendMem->head;

  struct ncclRecvMem* recvMem = (struct ncclRecvMem*)NCCL_NET_MAP_GET_POINTER(map, gpu, recvMem);
  send->conn.tail = &recvMem->tail;
  send->conn.stepSize = comm->buffSizes[NCCL_PROTO_SIMPLE] / NCCL_STEPS;
  send->conn.connFifo = recvMem->connFifo;
  // A pooled collective retains a dedicated connector and FIFO control state.
  for (int i = 0; i < NCCL_STEPS; i++) {
    send->conn.connFifo[i].offset = -1;
    recvMem->connFifo[i].mode = (map->shared || map->pooledSend) ? NCCL_MODE_OFFSET : NCCL_MODE_NORMAL;
  }

  for (int p = 0; p < NCCL_NUM_PROTOCOLS; p++)
    send->conn.buffs[p] = map->local[p] ? map->local[p] : NCCL_NET_MAP_GET_POINTER(map, gpu, buffs[p]);

  if (send->proxyConn.sameProcess) {
    if (send->proxyConn.connection->netDeviceHandle) {
      send->conn.netDeviceHandle = *send->proxyConn.connection->netDeviceHandle;

      for (int p = 0; p < NCCL_NUM_PROTOCOLS; p++) send->conn.mhandles[p] = send->proxyConn.connection->mhandles[p];
    }

    if (send->proxyConn.connection->needsProxyProgress) {
      send->proxyConn.proxyProgress = sendProxyProgress;
    } else {
      send->proxyConn.proxyProgress = NULL;
    }
  } else {
    send->proxyConn.proxyProgress = sendProxyProgress;
  }

  auto* r = bindNetBank<sendNetResources>(comm, send);
  if (r && r->simple.view) {
    r->registry->bind(send, r->simple.view->allocation.id, NCCL_PROTO_SIMPLE, r->simple.offset, r->simple.bytes);
  }
  return ncclSuccess;
}

// Forward declare
static ncclResult_t recvProxyProgress(struct ncclProxyState* proxyState, struct ncclProxyArgs* args);

/* Connect to this peer */
static ncclResult_t recvConnect(struct ncclComm* comm, struct ncclConnect* connectInfo, int nranks, int rank,
                                struct ncclConnector* recv) {
  struct connectMap* map = (connectMap*)recv->transportResources;
  void* opId;
  int sendUseGdr;

  memcpy(&sendUseGdr, (uint8_t*)connectInfo + sizeof(ncclNetHandle_t), sizeof(int));
  if (!sendUseGdr) recv->conn.flags &= ~NCCL_DIRECT_NIC;

  if (!map) {
    NCCLCHECK(ncclCalloc(&map, 1));
    recv->transportResources = map;
    // Use recv connector as unique identifier
    opId = recv;
    INFO(NCCL_PROXY, "recvConnect ncclProxyCallAsync opId=%p &recv->proxyConn=%p connectInfo=%p", opId,
         &recv->proxyConn, connectInfo);
    netRecvConnectArgs args = {0};
    memcpy(&args.proxyRank, connectInfo->data, sizeof(args.proxyRank));

    populateCommNetAttrs(comm, recv, &args.netAttr);

    NCCLCHECK(ncclProxyCallAsync(comm, &recv->proxyConn, ncclProxyMsgConnect, &args, sizeof(netRecvConnectArgs),
                                 sizeof(struct connectMap), opId));
  } else {
    opId = recv;
  }

  ncclResult_t ret;
  NCCLCHECK(ret = ncclPollProxyResponse(comm, &recv->proxyConn, map, opId));
  if (ret != ncclSuccess) {
    if (ret != ncclInProgress) {
      free(map);
      recv->transportResources = NULL;
    }
    return ret;
  }
  INFO(NCCL_PROXY, "recvConnect ncclPollProxyResponse opId=%p", opId);
  // NCCLCHECK(netDumpMap(map));

  struct ncclSendMem* sendMem = (struct ncclSendMem*)NCCL_NET_MAP_GET_POINTER(map, gpu, sendMem);
  recv->conn.head = &sendMem->head;

  struct ncclRecvMem* recvMem = (struct ncclRecvMem*)NCCL_NET_MAP_GET_POINTER(map, gpu, recvMem);
  void* gdcMem = map->mems[NCCL_NET_MAP_GDCMEM].gpuPtr;
  recv->conn.tail = gdcMem ? (uint64_t*)gdcMem : &recvMem->tail;
  recv->conn.stepSize = comm->buffSizes[NCCL_PROTO_SIMPLE] / NCCL_STEPS;
  recv->conn.connFifo = recvMem->connFifo;
  // Dedicated controls still use the full native step size.
  for (int i = 0; i < NCCL_STEPS; i++) {
    recvMem->connFifo[i].mode = (map->shared || map->pooledRecv) ? NCCL_MODE_OFFSET : NCCL_MODE_NORMAL;
  }

  for (int p = 0; p < NCCL_NUM_PROTOCOLS; p++)
    recv->conn.buffs[p] = map->local[p] ? map->local[p] : NCCL_NET_MAP_GET_POINTER(map, gpu, buffs[p]);

  if (recv->proxyConn.sameProcess) {
    if (recv->proxyConn.connection->netDeviceHandle) {
      recv->conn.netDeviceHandle = *recv->proxyConn.connection->netDeviceHandle;

      for (int p = 0; p < NCCL_NUM_PROTOCOLS; p++) recv->conn.mhandles[p] = recv->proxyConn.connection->mhandles[p];
    }

    if (recv->proxyConn.connection->needsProxyProgress) {
      recv->proxyConn.proxyProgress = recvProxyProgress;
    } else {
      recv->proxyConn.proxyProgress = NULL;
    }
  } else {
    recv->proxyConn.proxyProgress = recvProxyProgress;
  }

  auto* r = bindNetBank<recvNetResources>(comm, recv);
  if (r && r->simple.view) {
    r->registry->bind(recv, r->simple.view->allocation.id, NCCL_PROTO_SIMPLE, r->simple.offset, r->simple.bytes);
  }
  return ncclSuccess;
}

static ncclResult_t sendFree(struct ncclComm* comm, struct ncclConnector* send) {
  struct connectMap* map = (struct connectMap*)(send->transportResources);
  if (map) {
    // sendConnect clears cpuPtr only after importing the dedicated mapping.
    // Device ordinals may coincide across processes or differ for direct P2P.
    auto* mem = &map->mems[NCCL_NET_MAP_DEVMEM];
    if (mem->gpuPtr && !mem->cpuPtr) {
      if (ncclCuMemEnable()) {
        // cuMem API support
        NCCLCHECK(ncclP2pFreeShareableBuffer(&mem->ipcDesc));
        NCCLCHECK(ncclCuMemFreeImported(mem->gpuPtr, comm->memManager));
      } else {
        // Legacy CUDA IPC support
        CUDACHECK(cudaIpcCloseMemHandle(mem->gpuPtr));
      }
      mem->gpuPtr = nullptr;
    }
    if (!map->sameProcess) {
      NCCLCHECK(ncclShmIpcClose(&map->mems[NCCL_NET_MAP_HOSTMEM].attachDesc));
    }
    free(map);
    send->transportResources = nullptr;
  }

  return ncclSuccess;
}

static ncclResult_t recvFree(struct ncclComm* comm, struct ncclConnector* recv) {
  if (recv->transportResources) free(recv->transportResources);
  recv->transportResources = nullptr;
  return ncclSuccess;
}

#define NCCL_SHARED_STEPS 16
// A single cuMem allocation backs each device bank or shared page. Report its
// rounded mapping size, never the sum of protocol slices or imported aliases.
// Legacy cudaMalloc has only a requested size here. A failed VMM query is
// reported as unknown (zero) and must not affect the transport.
static size_t netBufferBytes(void* ptr, size_t requested, bool managed = false) {
  if (!ptr || (!managed && !ncclDebugShouldLog(NCCL_LOG_INFO, NCCL_ALLOC, ncclDebugMask))) return 0;
#if CUDART_VERSION >= 11030
  if (ncclCuMemEnable()) {
    size_t bytes = 0;
    if (CUPFN(cuMemGetAddressRange)(nullptr, &bytes, (CUdeviceptr)ptr) != CUDA_SUCCESS) return 0;
    return bytes;
  }
#endif
  return requested;
}

static void logNetOwner(const char* event, ncclProxyState* state, ncclProxyConnection* connection,
                        int channel, int page, void* ptr, size_t requested, size_t bytes) {
  if (!ptr) return;
  INFO(NCCL_ALLOC,
       "NET_OWNER event=%s scope=%s proxy=%p owner=%d dev=%d conn=%p producer=%d channel=%d page=%d dir=%s "
       "ptr=%p requested=%zu bytes=%zu vmm=%d",
       event, page < 0 ? "dedicated" : "shared", state, state->tpRank, state->cudaDev, connection,
       connection->tpLocalRank, channel, page, connection->send ? "send" : "recv", ptr, requested, bytes,
       !!ncclCuMemEnable());
}

// The proxy owns the bank. Imported aliases and individual MR handles do not
// own additional memory. A dynamic sender tag is not an owner-local peer ID.
template <typename Resources>
static void recordNetBank(ncclProxyState* state, ncclProxyConnection* connection, Resources* resources) {
  auto* map = &resources->map;
  auto& mem = map->mems[NCCL_NET_MAP_DEVMEM];
  const size_t bytes = netBufferBytes(mem.gpuPtr, mem.size, state->bufferManager || resources->registry);
  if (resources->registry && mem.gpuPtr) {
    resources->bankId = resources->registry->addNetBank(connection->send, mem.size, ncclCuMemEnable() ? bytes : 0);
  }
  logNetOwner("alloc", state, connection, resources->channelId, -1, mem.gpuPtr, mem.size, bytes);
  if (!state->bufferManager) return;
  const auto kind = connection->send ? ncclBufferNetSend : ncclBufferNetRecv;
  const int peer = resources->tpRemoteRank;
  resources->bufferRecord = ncclBufferRegister(state->bufferManager, mem.gpuPtr, bytes ? bytes : mem.size, kind,
                                               resources->channelId, peer, resources->connIndex, resources->netDev,
                                               connection);
  if (!resources->bufferRecord) return;
  for (int p = 0; p < NCCL_NUM_PROTOCOLS; ++p) {
    if (NCCL_NET_MAP_OFFSET_BANK(map, buffs[p]) == NCCL_NET_MAP_DEVMEM) {
      ncclBufferRange(resources->bufferRecord, p, NCCL_NET_MAP_GET_POINTER(map, gpu, buffs[p]),
                      resources->buffSizes[p]);
    }
  }
}

static ncclResult_t freeNetBuffer(ncclProxyState* state, ncclProxyConnection* connection, int channel,
                                  int page, void* ptr, size_t requested, ncclBufferRecord*& record) {
  if (!ptr) return ncclSuccess;
  size_t bytes = netBufferBytes(ptr, requested);
  NCCLCHECK(ncclCudaFree(ptr, state->memManager));
  if (record) ncclBufferUnregister(record);
  logNetOwner("free", state, connection, channel, page, ptr, requested, bytes);
  return ncclSuccess;
}

static ncclResult_t freeFifoPage(ncclNetFifoPage* page) {
  NCCLCHECK(ncclCudaFree(page->base, nullptr));
  page->allocation.retire();
  free(page);
  return ncclSuccess;
}

// Called after the last service has joined and before the context registries go away.
void ncclNetPoolDestroy(ncclBufferManager* manager) {
  auto* pool = ncclBufferPages(manager);
  ncclPoolDestroy(pool);
  while (pool && pool->netPages) {
    auto* page = pool->netPages;
    pool->netPages = page->next;
    if (freeFifoPage(page) != ncclSuccess) WARN("Could not free a context NET page");
  }
}

template <typename Resources>
static ncclResult_t bindFifoPage(ncclProxyState* state, ncclProxyConnection* conn, Resources* res) {
  auto* pool = ncclBufferPages(state->bufferManager);
  if (!pool || !state->bufferPreparation) return ncclSuccess;
  const size_t bytes = state->buffSizes[NCCL_PROTO_SIMPLE];
  ncclNetFifoPage* page = nullptr;
  {
    std::lock_guard<std::mutex> lock(pool->mutex);
    auto** link = &pool->netPages;
    while (*link && ((*link)->bytes != bytes || (*link)->send != conn->send)) link = &(*link)->next;
    if (*link) {
      page = *link;
      *link = page->next;
      page->next = nullptr;
    }
  }
  if (!page) {
    ncclBufferReservation reservation(*state->bufferPreparation,
      {conn->send ? ncclPrepareNetSend : ncclPrepareNet, bytes, 1, 0, 0, 1});
    if (!reservation.grow) return ncclSuccess;
    NCCLCHECK(ncclCalloc(&page, 1));
    ncclResult_t result = ncclCudaCalloc(&page->base, bytes, nullptr, ncclMemPersist);
    if (result != ncclSuccess) {
      if (page->base) (void)ncclCudaFree(page->base, nullptr);
      free(page);
      return result;
    }
    page->bytes = bytes;
    page->send = conn->send;
    reservation.attach(page->allocation);
  }
  if (!res->simple.tryBind(page, 0, bytes)) {
    NCCLCHECK(freeFifoPage(page));
    return ncclInternalError;
  }
  page->channel = res->channelId;
  if (state->memManager)
    (void)ncclMemTrack(state->memManager, page->base, bytes, 0, ncclCuMemHandleType, ncclMemPersist);
  page->record = ncclBufferRegister(state->bufferManager, page->base, bytes,
                                    conn->send ? ncclBufferNetSharedSend : ncclBufferNetSharedRecv,
                                    page->channel, -1, 0, -1);
  if (page->record) ncclBufferRange(page->record, NCCL_PROTO_SIMPLE, page->base, bytes);
  auto& bank = res->map.mems[NCCL_NET_MAP_SHARED_DEVMEM];
  bank.cpuPtr = bank.gpuPtr = res->simple.resolve();
  bank.size = bytes;
  INFO(NCCL_ALLOC, "NET_PAGE event=%s id=%llu send=%d bytes=%zu",
       page->allocation.published ? "reuse" : "alloc", (unsigned long long)page->allocation.id, conn->send, bytes);
  return ncclSuccess;
}

template <typename Resources>
static ncclResult_t dropFifoPage(ncclProxyState* state, ncclProxyConnection* conn, Resources* res,
                                  bool closed = false) {
  auto* page = res->simple.detach();
  if (!page) return ncclSuccess;
  if (--page->refs != 0) return ncclInternalError;
  if (state->memManager) (void)ncclMemUntrackPersist(state->memManager, page->base, page->bytes);
  if (page->record) ncclBufferUnregister(page->record);
  // Only the successful close path has drained the connection and revoked its MR.
  if (!closed || conn->state != connConnected || !page->allocation.published ||
      COMPILER_ATOMIC_LOAD(state->abortFlag, std::memory_order_acquire) ||
      COMPILER_ATOMIC_LOAD(&state->asyncResult, std::memory_order_acquire) != ncclSuccess)
    return freeFifoPage(page);
  INFO(NCCL_ALLOC, "NET_PAGE event=return id=%llu send=%d bytes=%zu",
       (unsigned long long)page->allocation.id, page->send, page->bytes);
  auto* pool = ncclBufferPages(state->bufferManager);
  std::lock_guard<std::mutex> lock(pool->mutex);
  page->next = pool->netPages;
  pool->netPages = page;
  return ncclSuccess;
}

template <typename Resources>
static ncclResult_t finishNetMap(ncclProxyState* proxyState, ncclProxyConnection* connection,
                                 Resources* resources, void* netComm, ncclResult_t ret) {
  auto* page = resources->simple.view;
  if (!page) return ret;
  if (ret != ncclSuccess) {
    // The service can mark a finished RPC connected even on error. Undo
    // this view immediately, without touching registrations of other users.
    if (resources->registered[NCCL_PROTO_SIMPLE]) {
      NCCLCHECK(proxyState->ncclNet->deregMr(netComm, resources->mhandles[NCCL_PROTO_SIMPLE]));
      resources->registered[NCCL_PROTO_SIMPLE] = false;
    }
    NCCLCHECK(dropFifoPage(proxyState, connection, resources));
    return ret;
  }
  page->allocation.publish();
  return ncclSuccess;
}

// SharedInit and Connect run on the proxy service thread. Preserve the
// producer's channel capacity even when a PXN proxy has a different local view.
static ncclResult_t sharedNetBufferState(ncclProxyState* proxyState, int index, int type, int nChannels,
                                         ncclProxySharedP2p** result) {
  if (index < 0 || index >= proxyState->tpLocalnRanks) return ncclInternalError;
  auto* progress = &proxyState->progressState;
  if (!progress->localPeers) NCCLCHECK(ncclCalloc(&progress->localPeers, proxyState->tpLocalnRanks));
  auto** peers = progress->localPeers;
  if (!peers[index]) NCCLCHECK(ncclCalloc(peers + index, 1));
  auto* state = type == 0 ? &peers[index]->send : &peers[index]->recv;
  if (!state->size) state->size = (ssize_t)nChannels * NCCL_SHARED_STEPS * proxyState->p2pChunkSize;
  *result = state;
  return ncclSuccess;
}

// Only a real connector knows whether the shared bank belongs on the device
// or in pinned host memory. Materialize it before registration and publication.
static ncclResult_t sharedNetBuffersInit(ncclProxyState* proxyState, int cuda, int index, int type, int sameProcess,
                                         int channelId, connectMapMem* mem, ncclProxyConnection* connection) {
  if (cuda == 0 && sameProcess == 0) {
    WARN("PXN should not use host buffers for data");
    return ncclInternalError;
  }
  if (channelId < 0 || channelId >= MAXCHANNELS) return ncclInternalError;
  ncclProxySharedP2p* state;
  NCCLCHECK(sharedNetBufferState(proxyState, index, type, proxyState->p2pnChannels, &state));
#ifdef NCCL_BUFFER_FOOTPRINT_TRACE
  const bool created = cuda && !state->cudaBuff;
#endif
  if (cuda && state->cudaBuff == NULL) {
    // Failed IPC export must not publish a stale pointer to the next connector.
    char* buffer = nullptr;
    if (sameProcess == 0 || ncclCuMemEnable()) {
      NCCLCHECK(ncclP2pAllocateShareableBuffer(state->size, 0, &state->ipcDesc, (void**)&buffer,
                                               -1, proxyState->memManager, ncclMemPersist));
    } else {
      NCCLCHECK(ncclCudaCalloc(&buffer, state->size, proxyState->memManager));
    }
    state->cudaBuff = buffer;
    const size_t bytes = netBufferBytes(state->cudaBuff, state->size, proxyState->bufferManager != nullptr);
    logNetOwner("alloc", proxyState, connection, channelId, index, state->cudaBuff, state->size, bytes);
    if (proxyState->bufferManager) {
      // The same page can service many channels, peers and network devices.
      const auto kind = type == 0 ? ncclBufferNetSharedSend : ncclBufferNetSharedRecv;
      state->bufferRecord = ncclBufferRegister(proxyState->bufferManager, state->cudaBuff, bytes ? bytes : state->size,
                                               kind, -1, -1, -1, -1);
      if (state->bufferRecord) ncclBufferRange(state->bufferRecord, NCCL_PROTO_SIMPLE, state->cudaBuff, state->size);
    }
  }
#ifdef NCCL_BUFFER_FOOTPRINT_TRACE
  // Count physical storage only on the first publication.
  if (cuda) {
    auto& files = NetFootprint::output();
    if (files.shared) {
      size_t bytes = created ? netBufferBytes(state->cudaBuff, state->size, true) : 0;
      if (fprintf(files.shared, "%d,%d,%zu,%zu,%d\n", proxyState->cudaDev, int(type == 0),
                  created ? size_t(state->size) : 0, created && !bytes ? size_t(state->size) : bytes,
                  1) < 0 || fflush(files.shared))
        WARN("Incomplete NET shared footprint trace");
    }
  }
#endif
  if (!cuda && state->hostBuff == NULL) {
    NCCLCHECK(ncclCudaHostCalloc(&state->hostBuff, state->size));
  }
  mem->size = state->size;
  mem->cpuPtr = cuda ? state->cudaBuff : state->hostBuff;
  mem->gpuPtr = sameProcess ? mem->cpuPtr : nullptr;
  if (type == 0) memcpy(&mem->ipcDesc, &state->ipcDesc, sizeof(state->ipcDesc));
  connection->proxyAppendPtr = state->proxyAppend + channelId;
  state->refcount++;
  return ncclSuccess;
}

static ncclResult_t sharedBuffersGet(struct ncclProxyState* proxyState, int channel, int slot, ssize_t* offset,
                                     size_t* size) {
  // Use different pools for different channels and also separate send/recv.
  int globalSlot = (channel * NCCL_SHARED_STEPS) + slot;
  *offset = (ssize_t)proxyState->p2pChunkSize * globalSlot;
  if (size) *size = proxyState->p2pChunkSize;
  return ncclSuccess;
}

static ncclResult_t sharedNetBuffersDestroy(struct ncclProxyState* proxyState, int tpLocalRank, int type, int channelId,
                                            struct ncclProxyConnection* connection) {
  if (proxyState->progressState.localPeers == NULL) NCCLCHECK(ncclInternalError);
  int index = tpLocalRank;
  struct ncclProxyPeer* peer = proxyState->progressState.localPeers[index];
  if (peer == NULL) NCCLCHECK(ncclInternalError);
  struct ncclProxySharedP2p* state = type == 0 ? &peer->send : &peer->recv;
  if (state->size == 0) NCCLCHECK(ncclInternalError);
  if (ncclAtomicRefCountDecrement(&state->refcount) == 0) {
    if (state->cudaBuff) {
      if (!connection->sameProcess || ncclCuMemEnable()) {
        NCCLCHECK(ncclP2pFreeShareableBuffer(&state->ipcDesc));
      }
      NCCLCHECK(freeNetBuffer(proxyState, connection, channelId, index, state->cudaBuff, state->size,
                              state->bufferRecord));
    }
    if (state->hostBuff) NCCLCHECK(ncclCudaHostFree(state->hostBuff));
  }

  if (peer->send.refcount || peer->recv.refcount) return ncclSuccess;

  free(peer);
  proxyState->progressState.localPeers[index] = NULL;
  for (int r = 0; r < proxyState->tpLocalnRanks; r++) {
    if (proxyState->progressState.localPeers[r]) return ncclSuccess;
  }
  // All peers are freed, free array
  free(proxyState->progressState.localPeers);
  proxyState->progressState.localPeers = NULL;
  return ncclSuccess;
}

static ncclResult_t proxySharedInit(struct ncclProxyConnection* connection, struct ncclProxyState* proxyState,
                                    int nChannels) {
  // This connection holds a reference until proxy teardown, even if no
  // Send/Recv ever requests a physical buffer.
  ncclProxySharedP2p* state;
  NCCLCHECK(sharedNetBufferState(proxyState, connection->tpLocalRank, connection->send ? 0 : 1, nChannels, &state));
  state->refcount++;
#ifdef NCCL_BUFFER_FOOTPRINT_TRACE
  // A header-only file distinguishes zero allocations from a missing trace.
  NetFootprint::output();
#endif
  return ncclSuccess;
}

static ncclResult_t sendProxySetup(struct ncclProxyConnection* connection, struct ncclProxyState* proxyState,
                                   void* reqBuff, int reqSize, void* respBuff, int respSize, int* done) {
  struct setupReq* req = (struct setupReq*)reqBuff;
  if (reqSize != sizeof(struct setupReq)) return ncclInternalError;

  struct sendNetResources* resources;
  NCCLCHECK(ncclCalloc(&resources, 1));
  connection->transportResources = resources;

  resources->protocol.trace = ncclParamNetProtocolTrace() != 0;
  resources->poolEligible = req->poolEligible;
  resources->cacheEligible = req->cacheEligible;
#if defined(NCCL_NET_RECV_TRACE) && defined(NCCL_OS_LINUX)
  resources->tracePeer = req->tracePeer;
#endif
  resources->tpRank = req->tpRank;
  resources->tpLocalRank = req->tpLocalRank;
  resources->tpRemoteRank = req->tpRemoteRank;
  resources->netDev = req->netDev;
  resources->shared = connection->shared = req->shared;
  resources->useGdr = req->useGdr;
  resources->channelId = req->channelId;
  resources->connIndex = req->connIndex;
  resources->sameDevice = req->sameDevice;
  resources->registry = proxyState->bufferPreparation ? proxyState->bufferPreparation->resources : nullptr;
  ncclNetProperties_t props;
  NCCLCHECK(proxyState->ncclNet->getProperties(req->netDev, &props));
  /* DMA-BUF support */
  resources->useDmaBuf = resources->useGdr && proxyState->dmaBufSupport && (props.ptrSupport & NCCL_PTR_DMABUF);
  resources->maxRecvs = props.maxRecvs;
  resources->netDeviceVersion = props.netDeviceVersion;
  resources->netDeviceType = props.netDeviceType;
  resources->globalIb = proxyState->ncclNet == &ncclNetIb && props.regIsGlobal;

  /* point-to-point size limits*/
  resources->maxP2pBytes = props.maxP2pBytes;
  if ((resources->maxP2pBytes == 0) || (resources->maxP2pBytes > NCCL_MAX_NET_SIZE_BYTES)) {
    WARN("sendProxySetup: net plugin returned invalid value for maxP2pBytes %zu \
      [allowed range: %zu - %zu] \n",
         resources->maxP2pBytes, (size_t)0, (size_t)NCCL_MAX_NET_SIZE_BYTES);
    return ncclInternalError;
  }

  // We don't return any data
  if (respSize != 0) return ncclInternalError;
  *done = 1;
  return ncclSuccess;
}

static ncclResult_t recvProxySetup(struct ncclProxyConnection* connection, struct ncclProxyState* proxyState,
                                   void* reqBuff, int reqSize, void* respBuff, int respSize, int* done) {
  struct setupReq* req = (struct setupReq*)reqBuff;
  if (reqSize != sizeof(struct setupReq)) return ncclInternalError;

  struct recvNetResources* resources;
  NCCLCHECK(ncclCalloc(&resources, 1));
  connection->transportResources = resources;

  resources->tpRank = req->tpRank;
  resources->tpLocalRank = req->tpLocalRank;
  resources->tpRemoteRank = req->tpRemoteRank;
  resources->netDev = req->netDev;
  resources->shared = connection->shared = req->shared;
  resources->useGdr = req->useGdr;
  resources->needFlush = req->needFlush;
  resources->protocol.trace = ncclParamNetProtocolTrace() != 0;
  resources->poolEligible = req->poolEligible;
#if defined(NCCL_NET_RECV_TRACE) && defined(NCCL_OS_LINUX)
  static std::atomic<uint64_t> nextId{1};
  resources->traceId = nextId.fetch_add(1, std::memory_order_relaxed);
  resources->tracePeer = req->tracePeer;
#endif
  resources->channelId = req->channelId;
  resources->connIndex = req->connIndex;
  resources->sameDevice = req->sameDevice;
  resources->registry = proxyState->bufferPreparation ? proxyState->bufferPreparation->resources : nullptr;
  ncclNetProperties_t props;
  NCCLCHECK(proxyState->ncclNet->getProperties(req->netDev, &props));
  /* DMA-BUF support */
  resources->useDmaBuf = resources->useGdr && proxyState->dmaBufSupport && (props.ptrSupport & NCCL_PTR_DMABUF);
  resources->maxRecvs = props.maxRecvs;
  resources->netDeviceVersion = props.netDeviceVersion;
  resources->netDeviceType = props.netDeviceType;
  // Only the built-in provider is known to support concurrent registration
  // and a common PD for all live endpoints of this net device.
  resources->globalIb = proxyState->ncclNet == &ncclNetIb && props.regIsGlobal;
  /* point-to-point size limits*/
  resources->maxP2pBytes = props.maxP2pBytes;
  if ((resources->maxP2pBytes == 0) || (resources->maxP2pBytes > NCCL_MAX_NET_SIZE_BYTES)) {
    WARN("recvProxySetup: net plugin returned invalid value for maxP2pBytes %zu \
      [allowed range: %zu - %zu] \n",
         resources->maxP2pBytes, (size_t)0, (size_t)NCCL_MAX_NET_SIZE_BYTES);
    return ncclInternalError;
  }

  if (respSize != sizeof(ncclNetHandle_t)) return ncclInternalError;
  NCCLCHECK(proxyState->ncclNet->listen(proxyState->netContext, req->netDev, respBuff, &resources->netListenComm));
  *done = 1;

  return ncclSuccess;
}

// This function embeds plugin-specific rules given the current versions
static ncclResult_t ncclNetGetDeviceHandle(ncclNetDeviceType type, int version, bool isRecv,
                                           ncclNetDeviceHandle_t** handle) {
  bool needsDeviceHandle = false;

  if (type == NCCL_NET_DEVICE_UNPACK) {
    if (version == NCCL_NET_DEVICE_UNPACK_VERSION && isRecv) {
      needsDeviceHandle = true;
    }
  }

  // Don't re-alloc netDeviceHandles
  if (needsDeviceHandle && (*handle == NULL)) {
    NCCLCHECK(ncclCalloc(handle, 1));
    (*handle)->netDeviceType = type;
    (*handle)->netDeviceVersion = version;
  } else if (!needsDeviceHandle) {
    *handle = NULL;
  }

  return ncclSuccess;
}

static ncclResult_t getSharedNetComms(ncclProxyState* state, int dev, int tpRank, ncclSharedNetComms** out) {
  auto* progress = &state->progressState;
  if (progress->netComms[dev] == nullptr) NCCLCHECK(ncclCalloc(progress->netComms + dev, state->tpnRanks));
  *out = progress->netComms[dev] + tpRank;
  return ncclSuccess;
}

static ncclResult_t prepareSendMap(ncclProxyConnection* connection, ncclProxyState* proxyState,
                                   sendNetResources* resources, void* respBuff, int respSize);

static ncclResult_t sendProxyConnect(struct ncclProxyConnection* connection, struct ncclProxyState* proxyState,
                                     void* reqBuff, int reqSize, void* respBuff, int respSize, int* done) {
  struct sendNetResources* resources = (struct sendNetResources*)(connection->transportResources);
  if (reqSize != sizeof(netSendConnectArgs)) return ncclInternalError;
  ncclResult_t ret = ncclSuccess;
  netSendConnectArgs* req = (netSendConnectArgs*)reqBuff;

  setNetAttrs(proxyState, &req->netAttr);

  NCCLCHECK(ncclNetGetDeviceHandle(resources->netDeviceType, resources->netDeviceVersion, false /*isRecv*/,
                                   &resources->netDeviceHandle));
  if (resources->shared) {
    // Shared buffers
    if (resources->maxRecvs > 1 && ncclParamNetSharedComms()) {
      struct ncclSharedNetComms* comms;
      NCCLCHECK(getSharedNetComms(proxyState, resources->netDev, resources->tpRemoteRank, &comms));
      // let only one localrank connect to a tpRemoteRank to avoid duplicate connections
      if (comms->activeConnect[resources->channelId] == 0) {
        comms->activeConnect[resources->channelId] = (resources->tpLocalRank + 1);
      }
      if (comms->sendComm[resources->channelId] == NULL &&
          comms->activeConnect[resources->channelId] == (resources->tpLocalRank + 1)) {
        ret = proxyState->ncclNet->connect(proxyState->netContext, resources->netDev, req->handle,
                                           comms->sendComm + resources->channelId, &resources->netDeviceHandle);
      }
      resources->netSendComm = comms->sendComm[resources->channelId];
      if (comms->sendComm[resources->channelId]) comms->sendRefCount[resources->channelId]++;
    } else {
      ret = proxyState->ncclNet->connect(proxyState->netContext, resources->netDev, req->handle,
                                         &resources->netSendComm, &resources->netDeviceHandle);
    }
  } else {
    // Connect to remote peer
    ret = proxyState->ncclNet->connect(proxyState->netContext, resources->netDev, req->handle, &resources->netSendComm,
                                       &resources->netDeviceHandle);
    connection->proxyAppendPtr = &connection->proxyAppend;
  }

  if (ret != ncclSuccess) {
    if (resources->netSendComm) proxyState->ncclNet->closeSend(resources->netSendComm);
    NCCLCHECK(ret);
  }
  if (resources->netSendComm == NULL) {
    *done = 0;
    return ncclInProgress;
  }
  printNetAttrs(&req->netAttr, "send connect");
  *done = 1;

  if (resources->netDeviceHandle) {
    connection->netDeviceHandle = resources->netDeviceHandle;
    connection->needsProxyProgress = connection->netDeviceHandle->needsProxyProgress;
  } else {
    connection->needsProxyProgress = 1;
  }

  ret = prepareSendMap(connection, proxyState, resources, respBuff, respSize);
  return finishNetMap(proxyState, connection, resources, resources->netSendComm, ret);
}

static void* netEndpoint(sendNetResources* r) { return r->netSendComm; }
static void* netEndpoint(recvNetResources* r) { return r->netRecvComm; }

template <typename Resources>
static ncclResult_t registerNetBuffer(ncclNet_t* net, Resources* r, char* ptr,
                                        size_t bytes, int type, void** mr) {
#if CUDA_VERSION >= 11070
  if (type == NCCL_PTR_CUDA && r->useDmaBuf) {
    int fd;
    size_t span = bytes;
    ALIGN_SIZE(span, ncclOsGetPageSize());
    CUCHECK(cuMemGetHandleForAddressRange((void*)&fd, (CUdeviceptr)ptr, span, CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD,
                                          getHandleForAddressRangeFlags(r->useGdr)));
    ncclResult_t result = net->regMrDmaBuf(netEndpoint(r), ptr, bytes, type, 0ULL, fd, mr);
    (void)close(fd);
    return result;
  }
#endif
  return net->regMr(netEndpoint(r), ptr, bytes, type, mr);
}

template <typename Resources>
static ncclResult_t registerIbSlab(void* endpoint, char* ptr, size_t bytes, void** mr) {
  return registerNetBuffer(&ncclNetIb, static_cast<Resources*>(endpoint), ptr, bytes, NCCL_PTR_CUDA, mr);
}

template <typename Resources>
static ncclResult_t deregisterIbSlab(void* endpoint, void* mr) {
  return ncclNetIb.deregMr(netEndpoint(static_cast<Resources*>(endpoint)), mr);
}

// The address is stable across graph replays. Only the offset and the MR
// change per execution. Registration never crosses a NIC or direction.
template <typename Resources>
static ncclResult_t openSimplePool(ncclProxyState* state, Resources* r, bool send) {
  ncclBufferArena* arena = nullptr;
  char* base = nullptr;
  const size_t bytes = state->buffSizes[NCCL_PROTO_SIMPLE];
  const int mode = r->globalIb ? 1 + 2 * int(r->useGdr) + int(r->useDmaBuf) : 0;
  NCCLCHECK(ncclPoolOpen(ncclBufferPages(state->bufferManager), state->bufferPreparation,
                         bytes, mode, &arena, &base, send));
  if (!arena) return ncclSuccess;
  if (!r->simple.bindArena(arena, base, bytes)) return ncclInternalError;
  if (r->globalIb) {
    ncclPoolRegistration reg = {r, registerIbSlab<Resources>, deregisterIbSlab<Resources>};
    NCCLCHECK(ncclPoolJoin(arena, r->netDev, reg, &r->poolClient));
  }
  auto& bank = r->map.mems[NCCL_NET_MAP_SHARED_DEVMEM];
  bank.cpuPtr = bank.gpuPtr = r->simple.resolve();
  bank.size = bytes;
  return ncclSuccess;
}

#if CUDART_VERSION >= 11030
static ncclResult_t bindLlSlice(ncclProxyState* state, recvNetResources* r, size_t pageSize) {
  const size_t bytes = state->buffSizes[NCCL_PROTO_LL];
  ncclLlLayout layout = {};
  if (state->allocP2pNetLLBuffers || !layout.init(bytes, ncclOsGetPageSize(), pageSize)) return ncclSuccess;
  auto* pages = ncclBufferPages(state->bufferManager);
  std::lock_guard<std::mutex> guard(pages->mutex);
  auto* page = pages->llPages;
  size_t offset = 0;
  while (page && (page->bytes != pageSize || page->layout.stride != layout.stride || !page->layout.take(&offset)))
    page = page->next;
  if (!page) {
    NCCLCHECK(ncclCalloc(&page, 1));
    ncclResult_t result = ncclCudaCalloc(&page->base, pageSize, nullptr, ncclMemPersist);
    if (result != ncclSuccess) {
      if (page->base) (void)ncclCudaFree(page->base, nullptr);
      free(page);
      return result;
    }
    page->layout = layout;
    page->layout.take(&offset);
    page->bytes = pageSize;
    page->id = r->registry->addNetBank(false, pageSize, pageSize);
    page->record = ncclBufferRegister(state->bufferManager, page->base, pageSize, ncclBufferNetSharedRecv,
                                      -1, -1, 0, -1);
    if (page->record) {
      const size_t covered = layout.stride * layout.capacity;
      if (ncclBufferRange(page->record, NCCL_PROTO_LL, page->base, covered))
        ncclBufferSplitRange(page->record, NCCL_PROTO_LL, layout.stride);
    }
    page->next = pages->llPages;
    pages->llPages = page;
    INFO(NCCL_ALLOC, "NET_PROTOCOL event=page proto=LL id=%llu bytes=%zu", (unsigned long long)page->id, pageSize);
  }
  r->protocol.ll = page;
  r->map.local[NCCL_PROTO_LL] = page->base + offset;
  return ncclSuccess;
}

template <typename Resources>
static ncclResult_t reserveLl128(ncclProxyState* state, Resources* r, size_t* granularity) {
  if (!r->poolClient || !r->globalIb || !r->registry || !r->map.sameProcess || !r->sameDevice ||
      !r->useGdr || r->shared || r->netDeviceHandle || !ncclParamNetProtocolDefer()) return ncclSuccess;
  auto& f = r->protocol;
  CUmemAllocationProp prop = {};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = state->cudaDev;
  prop.requestedHandleTypes = ncclCuMemHandleType;
  prop.allocFlags.gpuDirectRDMACapable = 1;
  const size_t bytes = state->buffSizes[NCCL_PROTO_LL128];
  size_t gran = 0;
  CUCHECK(cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
  if (!bytes || !gran || bytes > SIZE_MAX - (gran - 1)) return ncclSuccess;
  size_t span = DIVUP(bytes, gran) * gran;
  CUdeviceptr va;
  if (CUPFN(cuMemAddressReserve)(&va, span, gran, 0, 0) != CUDA_SUCCESS) return ncclSuccess;
  f.mapping = new (std::nothrow) netLl128Mapping;
  if (!f.mapping) {
    CUCHECK(cuMemAddressFree(va, span));
    return ncclSuccess;
  }
  f.mapping->prop = prop;
  f.span = span;
  f.pages = ncclBufferPages(state->bufferManager);
  f.manager = state->bufferManager;
  r->map.local[NCCL_PROTO_LL128] = reinterpret_cast<char*>(va);
  *granularity = gran;
  return ncclSuccess;
}

// This runs once on the plan-building thread, including during capture.
// A side stream clears embedded flags before any receiver can poll them.
template <typename Resources>
static ncclResult_t activateLl128(ncclConnector* connector, Resources* r, bool send) {
  constexpr int p = NCCL_PROTO_LL128;
  auto& f = r->protocol;
  if (!f.span || COMPILER_ATOMIC_LOAD(&r->registered[p], std::memory_order_acquire)) return ncclSuccess;
  std::lock_guard<std::mutex> guard(f.mapping->mutex);
  if (COMPILER_ATOMIC_LOAD(&r->registered[p], std::memory_order_acquire)) return ncclSuccess;
  char* ptr = r->map.local[p];
  if (!ptr || connector->conn.buffs[p] != ptr || r->buffers[p] != ptr) return ncclInternalError;
  const CUdeviceptr va = reinterpret_cast<CUdeviceptr>(ptr);
  CUmemAccessDesc access = {};
  access.location = f.mapping->prop.location;
  access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  CUmemGenericAllocationHandle handle;
  cudaStream_t stream = nullptr;
  ncclResult_t result = ncclSuccess;
  CUCHECK(cuMemCreate(&handle, f.span, &f.mapping->prop, 0));
  CUCHECKGOTO(cuMemMap(va, f.span, 0, handle, 0), result, release);
  CUCHECKGOTO(cuMemSetAccess(va, f.span, &access, 1), result, unmap);
  CUDACHECKGOTO(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), result, unmap);
  result = ncclCudaMemsetSync(ptr, 0, r->buffSizes[p], stream);
  CUDACHECKGOTO(cudaStreamDestroy(stream), result, unmap);
  if (result != ncclSuccess) goto unmap;
  NCCLCHECKGOTO(registerIbSlab<Resources>(r, ptr, r->buffSizes[p], &r->mhandles[p]), result, unmap);
  f.mapping->handle = handle;
  f.id = r->registry->addNetBank(send, r->buffSizes[p], f.span);
  r->registry->bind(connector, f.id, p, 0, r->buffSizes[p]);
  f.record = ncclBufferRegister(f.manager, ptr, f.span, send ? ncclBufferNetSend : ncclBufferNetRecv,
                                r->channelId, r->tpRemoteRank, r->connIndex, r->netDev);
  if (f.record) ncclBufferRange(f.record, p, ptr, r->buffSizes[p]);
  COMPILER_ATOMIC_STORE(&r->registered[p], true, std::memory_order_release);
  INFO(NCCL_ALLOC, "NET_PROTOCOL event=activate proto=LL128 dir=%s channel=%d bytes=%zu id=%llu",
       send ? "send" : "recv", r->channelId, f.span, (unsigned long long)f.id);
  return ncclSuccess;
unmap:
  (void)CUPFN(cuMemUnmap)(va, f.span);
release:
  (void)CUPFN(cuMemRelease)(handle);
  return result;
}
#endif

ncclResult_t ncclNetEnsureLl128(ncclConnector* c, bool send) {
#if CUDART_VERSION >= 11030
  auto* conn = c->proxyConn.connection;
  if (c->proxyConn.sameProcess && conn && conn->transportResources) {
    if (send) return activateLl128(c, static_cast<sendNetResources*>(conn->transportResources), true);
    return activateLl128(c, static_cast<recvNetResources*>(conn->transportResources), false);
  }
#endif
  return ncclSuccess;
}

// Called after endpoint MR teardown. Never release an individual LL slice
// as a CUDA allocation, or free a VA reservation as a mapped buffer.
template <typename Resources>
static ncclResult_t releaseProtocols(Resources* r, bool send) {
  auto& f = r->protocol;
  if (f.trace)
    INFO(NCCL_ALLOC, "NET_PROTOCOL event=usage dir=%s channel=%d peer=%d index=%d LL=%llu LL128=%llu SIMPLE=%llu "
         "packed=%d deferred=%d activated=%d comm=%llu bypass=%llu llPage=%llu ll128Page=%llu",
         send ? "send" : "recv", r->channelId, r->tpRemoteRank, r->connIndex,
         (unsigned long long)f.uses[NCCL_PROTO_LL], (unsigned long long)f.uses[NCCL_PROTO_LL128],
         (unsigned long long)f.uses[NCCL_PROTO_SIMPLE], int(f.ll != nullptr), int(f.span != 0), int(f.id != 0),
         (unsigned long long)f.localId, (unsigned long long)f.bypass,
         (unsigned long long)(f.ll ? f.ll->id : 0), (unsigned long long)f.id);
#if CUDART_VERSION >= 11030
  if (f.span) {
    const CUdeviceptr va = reinterpret_cast<CUdeviceptr>(r->map.local[NCCL_PROTO_LL128]);
    if (f.id) {
      CUCHECK(cuMemUnmap(va, f.span));
      CUCHECK(cuMemRelease(f.mapping->handle));
      if (f.record) ncclBufferUnregister(f.record);
      r->registry->release(f.id);
    }
    CUCHECK(cuMemAddressFree(va, f.span));
    delete f.mapping;
  }
  if (auto* page = f.ll) {
    {
      std::lock_guard<std::mutex> lock(f.pages->mutex);
      if (!page->layout.drop()) return ncclSuccess;
      auto** link = &f.pages->llPages;
      while (*link && *link != page) link = &(*link)->next;
      if (!*link) return ncclInternalError;
      *link = page->next;
    }
    NCCLCHECK(ncclCudaFree(page->base, nullptr));
    if (page->record) ncclBufferUnregister(page->record);
    r->registry->release(page->id);
    INFO(NCCL_ALLOC, "NET_PROTOCOL event=free proto=LL id=%llu", (unsigned long long)page->id);
    free(page);
  }
#endif
  return ncclSuccess;
}

static ncclResult_t prepareSendMap(ncclProxyConnection* connection, ncclProxyState* proxyState,
                                   sendNetResources* resources, void* respBuff, int respSize) {
  // Create structures
  struct connectMap* map = &resources->map;
  map->sameProcess = connection->sameProcess;
  map->channelId = resources->channelId;
  map->shared = resources->shared;
  CUDACHECK(cudaGetDevice(&map->cudaDev));

  if (resources->shared == 0) {
    if (resources->poolEligible && map->sameProcess && resources->sameDevice && resources->useGdr &&
        resources->netDeviceType == NCCL_NET_DEVICE_HOST && !resources->netDeviceHandle) {
      if (resources->globalIb && ncclParamNetSendPool() == 1) {
        NCCLCHECK(openSimplePool(proxyState, resources, true));
        map->pooledSend = resources->poolClient != nullptr;
      }
      if (!map->pooledSend && resources->cacheEligible)
        NCCLCHECK(bindFifoPage(proxyState, connection, resources));
    }
#if CUDART_VERSION >= 11030
    size_t granularity = 0;
    NCCLCHECK(reserveLl128(proxyState, resources, &granularity));
#endif
    for (int p = 0; p < NCCL_NUM_PROTOCOLS; p++) {
      if (map->local[p]) {
        resources->buffSizes[p] = proxyState->buffSizes[p];
        continue;
      }
      const bool pooled = p == NCCL_PROTO_SIMPLE && (map->pooledSend || resources->simple.view);
      NCCL_NET_MAP_ADD_POINTER(map, pooled, p != NCCL_PROTO_LL && resources->useGdr ? 1 : 0, proxyState->buffSizes[p],
                               buffs[p]);
      resources->buffSizes[p] = proxyState->buffSizes[p];
    }
  } else {
    // Get shared buffers
    int bank = resources->useGdr ? NCCL_NET_MAP_SHARED_DEVMEM : NCCL_NET_MAP_SHARED_HOSTMEM;
    struct connectMapMem* mapMem = map->mems + bank;
    NCCLCHECK(sharedNetBuffersInit(proxyState, resources->useGdr, resources->tpLocalRank, 0, map->sameProcess,
                                   resources->channelId, mapMem, connection));
    resources->buffSizes[NCCL_PROTO_SIMPLE] = mapMem->size;

    if (proxyState->allocP2pNetLLBuffers) {
      NCCL_NET_MAP_ADD_POINTER(map, 0, 0 /*p == NCCL_PROTO_LL*/, proxyState->buffSizes[NCCL_PROTO_LL],
                               buffs[NCCL_PROTO_LL]);
      resources->buffSizes[NCCL_PROTO_LL] = proxyState->buffSizes[NCCL_PROTO_LL];
    }

    NCCL_NET_MAP_ADD_POINTER(map, 1, resources->useGdr ? 1 : 0, mapMem->size, buffs[NCCL_PROTO_SIMPLE]);
  }

  NCCL_NET_MAP_ADD_POINTER(map, 0, 0, sizeof(struct ncclSendMem), sendMem);
  NCCL_NET_MAP_ADD_POINTER(map, 0, 0, sizeof(struct ncclRecvMem), recvMem);

  if (map->mems[NCCL_NET_MAP_DEVMEM].size) {
    if (resources->shared == 0) {
      if (!map->sameProcess || ncclCuMemEnable()) {
        ALIGN_SIZE(map->mems[NCCL_NET_MAP_DEVMEM].size, CUDA_IPC_MIN);
        NCCLCHECK(ncclP2pAllocateShareableBuffer(map->mems[NCCL_NET_MAP_DEVMEM].size, 0,
                                                 &map->mems[NCCL_NET_MAP_DEVMEM].ipcDesc,
                                                 (void**)&map->mems[NCCL_NET_MAP_DEVMEM].gpuPtr,
                                                 -1, proxyState->memManager, ncclMemPersist));
      } else {
        NCCLCHECK(ncclCudaCalloc(&map->mems[NCCL_NET_MAP_DEVMEM].gpuPtr, map->mems[NCCL_NET_MAP_DEVMEM].size,
                                 proxyState->memManager));
      }
      auto& mem = map->mems[NCCL_NET_MAP_DEVMEM];
      mem.cpuPtr = mem.gpuPtr;
      recordNetBank(proxyState, connection, resources);
    }
  }
  if (map->sameProcess) {
    NCCLCHECK(ncclCudaHostCalloc(&map->mems[NCCL_NET_MAP_HOSTMEM].cpuPtr, map->mems[NCCL_NET_MAP_HOSTMEM].size));
    map->mems[NCCL_NET_MAP_HOSTMEM].gpuPtr = map->mems[NCCL_NET_MAP_HOSTMEM].cpuPtr;
  } else {
    NCCLCHECK(netCreateShm(proxyState, map->mems + NCCL_NET_MAP_HOSTMEM));
    void* sendMem = (void*)NCCL_NET_MAP_GET_POINTER(map, cpu, sendMem);
    void* recvMem = (void*)NCCL_NET_MAP_GET_POINTER(map, cpu, recvMem);
    memset(sendMem, 0, sizeof(struct ncclSendMem));
    memset(recvMem, 0, sizeof(struct ncclRecvMem));
  }
  if (ncclGdrCopy && map->sameProcess && ncclParamGdrCopySyncEnable() && resources->sameDevice) {
    uint64_t *cpuPtr, *gpuPtr;
    NCCLCHECK(ncclGdrCudaCalloc(&cpuPtr, &gpuPtr, 1, &resources->gdrDesc, proxyState->memManager));

    resources->gdcSync = cpuPtr;
    struct connectMapMem* gdcMem = map->mems + NCCL_NET_MAP_GDCMEM;
    gdcMem->cpuPtr = (char*)cpuPtr;
    gdcMem->gpuPtr = (char*)gpuPtr;
    gdcMem->size = sizeof(uint64_t); // sendMem->head
  }

  resources->sendMem = (struct ncclSendMem*)NCCL_NET_MAP_GET_POINTER(map, cpu, sendMem);
  resources->recvMem = (struct ncclRecvMem*)NCCL_NET_MAP_GET_POINTER(map, cpu, recvMem);

  // Zero initial credit. A writer cannot use an unassigned or stale offset.
  (resources->gdcSync ? *resources->gdcSync : resources->sendMem->head) =
    (map->shared || map->pooledSend) ? -NCCL_STEPS : 0;
  if (resources->gdcSync) wc_store_fence(); // Flush out WC write
  for (int i = 0; i < NCCL_STEPS; i++) resources->recvMem->connFifo[i].size = -1;

  for (int p = 0; p < NCCL_NUM_PROTOCOLS; p++) {
    resources->buffers[p] = map->local[p] ? map->local[p] : NCCL_NET_MAP_GET_POINTER(map, cpu, buffs[p]);
    if (p == NCCL_PROTO_LL128 && map->local[p]) continue;
    if (p == NCCL_PROTO_SIMPLE && map->pooledSend) continue;
    if (resources->buffers[p]) {
      int type = (map->local[p] || NCCL_NET_MAP_DEV_MEM(map, buffs[p])) ? NCCL_PTR_CUDA : NCCL_PTR_HOST;
      NCCLCHECK(registerNetBuffer(proxyState->ncclNet, resources, resources->buffers[p], resources->buffSizes[p],
                                  type, &resources->mhandles[p]));
      resources->registered[p] = true;
      // Copy the mhandle dptr, if implemented
      if (resources->netDeviceHandle && proxyState->ncclNet->getDeviceMr) {
        NCCLCHECK(proxyState->ncclNet->getDeviceMr(resources->netSendComm, resources->mhandles[p],
                                                   &connection->mhandles[p]));
      }
    }
  }

  // NCCLCHECK(netDumpMap(map));
  if (respSize != sizeof(struct connectMap)) return ncclInternalError;
  memcpy(respBuff, map, sizeof(struct connectMap));
  return ncclSuccess;
}

static ncclResult_t acquireRecvBuffer(ncclProxyState* state, recvNetResources* r, void** mr) {
  auto** link = &r->registrations;
  NCCLCHECK(ncclPoolAcquire(r->simple.arena, *link ? (*link)->slot : nullptr, &r->lease));
  auto* slot = r->lease.slot;
  while (*link && (*link)->slot != slot) link = &(*link)->next;
  auto* entry = *link;
  if (entry) {
    *link = entry->next;
  } else {
    ncclResult_t result = ncclCalloc(&entry, 1);
    if (result == ncclSuccess)
      result = registerNetBuffer(state->ncclNet, r, r->simple.resolve() + slot->offset, r->simple.bytes,
                                  NCCL_PTR_CUDA, &entry->handle);
    if (result != ncclSuccess) {
      free(entry);
      r->lease.retire(); // Nothing was posted.
      return result;
    }
    entry->slot = slot;
    INFO(NCCL_ALLOC, "NET_POOL event=register channel=%d offset=%zu", r->channelId, slot->offset);
  }
  entry->next = r->registrations;
  r->registrations = entry;
  *mr = entry->handle;
  ++r->acquisitions;
  return ncclSuccess;
}

static ncclResult_t prepareRecvMap(ncclProxyConnection* connection, ncclProxyState* proxyState,
                                   recvNetResources* resources, void* respBuff, int respSize);

static ncclResult_t recvProxyConnect(struct ncclProxyConnection* connection, struct ncclProxyState* proxyState,
                                     void* reqBuff, int reqSize, void* respBuff, int respSize, int* done) {
  if (reqSize != sizeof(netRecvConnectArgs)) return ncclInternalError;
  struct recvNetResources* resources = (struct recvNetResources*)(connection->transportResources);
  netRecvConnectArgs* req = (netRecvConnectArgs*)reqBuff;
  resources->tpRemoteProxyRank = req->proxyRank;
  ncclResult_t ret = ncclSuccess;

  setNetAttrs(proxyState, &req->netAttr);

  NCCLCHECK(ncclNetGetDeviceHandle(resources->netDeviceType, resources->netDeviceVersion, true /*isRecv*/,
                                   &resources->netDeviceHandle));
  // Finish connection establishment from remote peer
  if (resources->shared) {
    // Shared buffers
    if (resources->maxRecvs > 1 && ncclParamNetSharedComms()) {
      struct ncclSharedNetComms* comms;
      NCCLCHECK(getSharedNetComms(proxyState, resources->netDev, resources->tpRemoteProxyRank, &comms));
      // reuse handle to for netdev/remote rank to avoid duplicate connections
      if (comms->activeAccept[resources->channelId] == 0) {
        comms->activeAccept[resources->channelId] = (resources->tpLocalRank + 1);
      }
      // try connecting while comm is null
      if (comms->recvComm[resources->channelId] == NULL &&
          comms->activeAccept[resources->channelId] == (resources->tpLocalRank + 1)) {
        ret = proxyState->ncclNet->accept(resources->netListenComm, comms->recvComm + resources->channelId,
                                          &resources->netDeviceHandle);
      }
      resources->netRecvComm = comms->recvComm[resources->channelId];
      if (comms->recvComm[resources->channelId]) comms->recvRefCount[resources->channelId]++;
    } else {
      ret = proxyState->ncclNet->accept(resources->netListenComm, &resources->netRecvComm, &resources->netDeviceHandle);
    }
  } else {
    // Connect to remote peer
    ret = proxyState->ncclNet->accept(resources->netListenComm, &resources->netRecvComm, &resources->netDeviceHandle);
    connection->proxyAppendPtr = &connection->proxyAppend;
  }

  NCCLCHECK(ret);
  if (resources->netRecvComm == NULL) {
    *done = 0;
    return ncclInProgress;
  }
  printNetAttrs(&req->netAttr, "recv connect");
  *done = 1;

  if (resources->netDeviceHandle) {
    connection->netDeviceHandle = resources->netDeviceHandle;
    connection->needsProxyProgress = connection->netDeviceHandle->needsProxyProgress;
  } else {
    connection->needsProxyProgress = 1;
  }

  NCCLCHECK(proxyState->ncclNet->closeListen(resources->netListenComm));

  ret = prepareRecvMap(connection, proxyState, resources, respBuff, respSize);
  return finishNetMap(proxyState, connection, resources, resources->netRecvComm, ret);
}

static ncclResult_t prepareRecvMap(ncclProxyConnection* connection, ncclProxyState* proxyState,
                                   recvNetResources* resources, void* respBuff, int respSize) {
  // Create structures
  struct connectMap* map = &resources->map;
  map->sameProcess = connection->sameProcess;
  if (map->sameProcess == 0) return ncclInternalError; // We don't support remote proxy for recv
  map->shared = resources->shared;

  if (resources->shared == 0) {
    if (resources->poolEligible && resources->useGdr && resources->sameDevice &&
        resources->netDeviceType == NCCL_NET_DEVICE_HOST && !resources->netDeviceHandle) {
      NCCLCHECK(openSimplePool(proxyState, resources, false));
      map->pooledRecv = resources->simple.arena != nullptr;
    }
#if CUDART_VERSION >= 11030
    size_t granularity = 0;
    NCCLCHECK(reserveLl128(proxyState, resources, &granularity));
    if (granularity) NCCLCHECK(bindLlSlice(proxyState, resources, granularity));
#endif
    for (int p = 0; p < NCCL_NUM_PROTOCOLS; p++) {
      if (map->local[p]) {
        resources->buffSizes[p] = proxyState->buffSizes[p];
        continue;
      }
      const bool pooled = p == NCCL_PROTO_SIMPLE && map->pooledRecv;
      NCCL_NET_MAP_ADD_POINTER(map, pooled, resources->useGdr ? 1 : 0, proxyState->buffSizes[p], buffs[p]);
      resources->buffSizes[p] = proxyState->buffSizes[p];
    }
  } else {
    // Get shared buffers
    int bank = resources->useGdr ? NCCL_NET_MAP_SHARED_DEVMEM : NCCL_NET_MAP_SHARED_HOSTMEM;
    struct connectMapMem* mapMem = map->mems + bank;
    NCCLCHECK(sharedNetBuffersInit(proxyState, resources->useGdr, resources->tpLocalRank, 1, 1,
                                   resources->channelId, mapMem, connection));
    resources->buffSizes[NCCL_PROTO_SIMPLE] = mapMem->size;
    NCCL_NET_MAP_ADD_POINTER(map, 1, resources->useGdr ? 1 : 0, mapMem->size, buffs[NCCL_PROTO_SIMPLE]);
  }

  NCCL_NET_MAP_ADD_POINTER(map, 0, 0, sizeof(struct ncclSendMem), sendMem);
  NCCL_NET_MAP_ADD_POINTER(map, 0, 0, sizeof(struct ncclRecvMem), recvMem);

  if (proxyState->allocP2pNetLLBuffers) {
    NCCL_NET_MAP_ADD_POINTER(map, 0, 0 /*devMem*/, proxyState->buffSizes[NCCL_PROTO_LL], buffs[NCCL_PROTO_LL]);
    resources->buffSizes[NCCL_PROTO_LL] = proxyState->buffSizes[NCCL_PROTO_LL];
  }

  if (map->mems[NCCL_NET_MAP_DEVMEM].size) {
    if (resources->shared == 0) {
      if (ncclCuMemEnable()) {
        NCCLCHECK(ncclP2pAllocateShareableBuffer(map->mems[NCCL_NET_MAP_DEVMEM].size, 0,
                                                 &map->mems[NCCL_NET_MAP_DEVMEM].ipcDesc,
                                                 (void**)&map->mems[NCCL_NET_MAP_DEVMEM].gpuPtr,
                                                 -1, proxyState->memManager, ncclMemPersist));
      } else {
        NCCLCHECK(ncclCudaCalloc(&map->mems[NCCL_NET_MAP_DEVMEM].gpuPtr, map->mems[NCCL_NET_MAP_DEVMEM].size,
                                 proxyState->memManager));
      }
      auto& mem = map->mems[NCCL_NET_MAP_DEVMEM];
      mem.cpuPtr = mem.gpuPtr;
      recordNetBank(proxyState, connection, resources);
    }
  }
  NCCLCHECK(ncclCudaHostCalloc(&map->mems[NCCL_NET_MAP_HOSTMEM].cpuPtr, map->mems[NCCL_NET_MAP_HOSTMEM].size));
  map->mems[NCCL_NET_MAP_HOSTMEM].gpuPtr = map->mems[NCCL_NET_MAP_HOSTMEM].cpuPtr;
  if (ncclGdrCopy && /*1==*/map->sameProcess && resources->sameDevice) {
    uint64_t *cpuPtr, *gpuPtr;
    uint32_t gdcFlag = ncclGdcPinFlag(resources->needFlush);
    NCCLCHECK(ncclGdrCudaCalloc(&cpuPtr, &gpuPtr, 2, &resources->gdrDesc, proxyState->memManager, gdcFlag));

    if (ncclParamGdrCopySyncEnable()) {
      // No flush needed if control flow is mapped on the PCIe instead of C2C
      if (gdcFlag == GDR_PIN_FLAG_FORCE_PCIE) resources->needFlush = ncclTopoFlushNone;
      resources->gdcSync = cpuPtr;
      struct connectMapMem* gdcMem = map->mems + NCCL_NET_MAP_GDCMEM;
      gdcMem->cpuPtr = (char*)cpuPtr;
      gdcMem->gpuPtr = (char*)gpuPtr;
      gdcMem->size = sizeof(uint64_t);
    }
    if (ncclParamGdrCopyFlushEnable()) resources->gdcFlush = cpuPtr + 1;
  }

  resources->sendMem = (struct ncclSendMem*)NCCL_NET_MAP_GET_POINTER(map, cpu, sendMem);
  resources->recvMem = (struct ncclRecvMem*)NCCL_NET_MAP_GET_POINTER(map, cpu, recvMem);
  for (int i = 0; i < NCCL_STEPS; i++) resources->recvMem->connFifo[i].size = -1;
  for (int p = 0; p < NCCL_NUM_PROTOCOLS; p++) {
    resources->buffers[p] = map->local[p] ? map->local[p] : NCCL_NET_MAP_GET_POINTER(map, cpu, buffs[p]);
    if (p == NCCL_PROTO_LL128 && map->local[p]) continue;
    // The arena is virtual here. Register only mapped, selected pages.
    if (p == NCCL_PROTO_SIMPLE && map->pooledRecv) continue;
    if (resources->buffers[p]) {
      int type = (map->local[p] || NCCL_NET_MAP_DEV_MEM(map, buffs[p])) ? NCCL_PTR_CUDA : NCCL_PTR_HOST;
      NCCLCHECK(registerNetBuffer(proxyState->ncclNet, resources, resources->buffers[p], resources->buffSizes[p],
                                    type, &resources->mhandles[p]));
      resources->registered[p] = true;
      // Copy the mhandle dptr
      if (resources->netDeviceType != NCCL_NET_DEVICE_HOST && proxyState->ncclNet->getDeviceMr) {
        NCCLCHECK(proxyState->ncclNet->getDeviceMr(resources->netRecvComm, resources->mhandles[p],
                                                   &connection->mhandles[p]));
      }
    }
  }

  // NCCLCHECK(netDumpMap(map));
  if (respSize != sizeof(struct connectMap)) return ncclInternalError;
  memcpy(respBuff, map, sizeof(struct connectMap));
  return ncclSuccess;
}

static ncclResult_t sendProxyFree(struct ncclProxyConnection* connection, struct ncclProxyState* proxyState) {
  struct sendNetResources* resources = (struct sendNetResources*)(connection->transportResources);
  if (connection->state == connSharedInitialized) {
    // SharedInit holds a metadata reference.
    NCCLCHECK(sharedNetBuffersDestroy(proxyState, connection->tpLocalRank, 0, 0, connection));
    return ncclSuccess;
  }

  if (resources && resources->poolClient) {
    // An aborted send cannot return a potentially live DMA source.
    INFO(NCCL_ALLOC, "NET_POOL event=close channel=%d acquisitions=%llu active=%d dir=send", resources->channelId,
         (unsigned long long)resources->acquisitions, int(resources->lease.slot != nullptr));
    ncclResult_t result = ncclPoolLeave(resources->poolClient);
    resources->poolClient = nullptr;
    NCCLCHECK(result);
  }
  if (connection->state == connConnected) {
    while (!ncclIntruQueueEmpty(&connection->proxyMemHandleQueue)) {
      struct proxyMemHandle* memHandle = ncclIntruQueueDequeue(&connection->proxyMemHandleQueue);
      NCCLCHECK(proxyState->ncclNet->deregMr(resources->netSendComm, memHandle->handle));
      free(memHandle);
    }

    for (int p = 0; p < NCCL_NUM_PROTOCOLS; p++) {
      if (resources->registered[p]) {
        NCCLCHECK(proxyState->ncclNet->deregMr(resources->netSendComm, resources->mhandles[p]));
      }
    }
    struct connectMapMem* mems = resources->map.mems;
    if (resources->map.sameProcess) {
      NCCLCHECK(ncclCudaHostFree(mems[NCCL_NET_MAP_HOSTMEM].cpuPtr));
    } else if (mems[NCCL_NET_MAP_HOSTMEM].cpuPtr) {
      NCCLCHECK(ncclShmIpcClose(&mems[NCCL_NET_MAP_HOSTMEM].createDesc));
    }
    NCCLCHECK(freeNetBuffer(proxyState, connection, resources->channelId, -1,
                            mems[NCCL_NET_MAP_DEVMEM].cpuPtr, mems[NCCL_NET_MAP_DEVMEM].size,
                            resources->bufferRecord));
    if (resources->bankId) resources->registry->release(resources->bankId);
    if (!resources->map.sameProcess || ncclCuMemEnable()) {
      // cuMem API support
      if (mems[NCCL_NET_MAP_DEVMEM].size) {
        NCCLCHECK(ncclP2pFreeShareableBuffer(&mems[NCCL_NET_MAP_DEVMEM].ipcDesc));
      }
    }
    if (resources->gdrDesc) NCCLCHECK(ncclGdrCudaFree(resources->gdrDesc, proxyState->memManager));
    if (resources->shared) {
      // Only a successfully published map acquired a buffer reference.
      if (connection->proxyAppendPtr)
        NCCLCHECK(sharedNetBuffersDestroy(proxyState, resources->tpLocalRank, 0, resources->channelId, connection));
      if (resources->maxRecvs > 1 && ncclParamNetSharedComms()) {
        auto* comms = proxyState->progressState.netComms[resources->netDev] + resources->tpRemoteRank;
        comms->sendRefCount[resources->channelId]--;
        if (comms->sendRefCount[resources->channelId] == 0) {
          NCCLCHECK(proxyState->ncclNet->closeSend(comms->sendComm[resources->channelId]));
          comms->sendComm[resources->channelId] = nullptr;
          comms->activeConnect[resources->channelId] = 0;
        }
      } else {
        NCCLCHECK(proxyState->ncclNet->closeSend(resources->netSendComm));
      }
    } else {
      NCCLCHECK(proxyState->ncclNet->closeSend(resources->netSendComm));
    }
  }

  if (resources) {
    if ((resources->simple.view || resources->simple.arena) && connection->state != connConnected &&
        resources->netSendComm) {
      for (int p = 0; p < NCCL_NUM_PROTOCOLS; ++p)
        if (resources->registered[p])
          NCCLCHECK(proxyState->ncclNet->deregMr(resources->netSendComm, resources->mhandles[p]));
      NCCLCHECK(proxyState->ncclNet->closeSend(resources->netSendComm));
    }
    NCCLCHECK(releaseProtocols(resources, connection->send));
    NCCLCHECK(dropFifoPage(proxyState, connection, resources, true));
#ifdef NCCL_BUFFER_FOOTPRINT_TRACE
    delete resources->footprint;
#endif
    free(resources);
    connection->transportResources = nullptr;
  }
  return ncclSuccess;
}

static ncclResult_t recvProxyFree(struct ncclProxyConnection* connection, struct ncclProxyState* proxyState) {
  struct recvNetResources* resources = (struct recvNetResources*)(connection->transportResources);
  if (connection->state == connSharedInitialized) {
    // SharedInit holds a metadata reference.
    NCCLCHECK(sharedNetBuffersDestroy(proxyState, connection->tpLocalRank, 1, 0, connection));
    return ncclSuccess;
  }

  if (resources && resources->poolClient) {
    ncclResult_t result = ncclPoolLeave(resources->poolClient);
    resources->poolClient = nullptr;
    NCCLCHECK(result);
  }
  if (connection->state == connConnected) {
    while (!ncclIntruQueueEmpty(&connection->proxyMemHandleQueue)) {
      struct proxyMemHandle* memHandle = ncclIntruQueueDequeue(&connection->proxyMemHandleQueue);
      NCCLCHECK(proxyState->ncclNet->deregMr(resources->netRecvComm, memHandle->handle));
      free(memHandle);
    }

    // An interrupted operation may still have device readers or writes
    // in flight. Its slot stays quarantined until context teardown.
    if (resources->simple.arena)
      INFO(NCCL_ALLOC, "NET_POOL event=close channel=%d acquisitions=%llu active=%d dir=recv", resources->channelId,
           (unsigned long long)resources->acquisitions, int(resources->lease.slot != nullptr));
    while (resources->registrations) {
      auto* mr = resources->registrations;
      NCCLCHECK(proxyState->ncclNet->deregMr(resources->netRecvComm, mr->handle));
      resources->registrations = mr->next;
      free(mr);
    }
    for (int p = 0; p < NCCL_NUM_PROTOCOLS; p++) {
      if (resources->registered[p]) {
        NCCLCHECK(proxyState->ncclNet->deregMr(resources->netRecvComm, resources->mhandles[p]));
      }
    }
    struct connectMapMem* mems = resources->map.mems;
    if (mems[NCCL_NET_MAP_HOSTMEM].cpuPtr) NCCLCHECK(ncclCudaHostFree(mems[NCCL_NET_MAP_HOSTMEM].cpuPtr));
    NCCLCHECK(freeNetBuffer(proxyState, connection, resources->channelId, -1,
                            mems[NCCL_NET_MAP_DEVMEM].cpuPtr, mems[NCCL_NET_MAP_DEVMEM].size,
                            resources->bufferRecord));
    if (resources->bankId) resources->registry->release(resources->bankId);
    if (!resources->map.sameProcess || ncclCuMemEnable()) {
      // cuMem API support
      if (mems[NCCL_NET_MAP_DEVMEM].size) {
        NCCLCHECK(ncclP2pFreeShareableBuffer(&mems[NCCL_NET_MAP_DEVMEM].ipcDesc));
      }
    }
    if (resources->gdrDesc) NCCLCHECK(ncclGdrCudaFree(resources->gdrDesc, proxyState->memManager));
    if (resources->shared) {
      // Only a successfully published map acquired a buffer reference.
      if (connection->proxyAppendPtr)
        NCCLCHECK(sharedNetBuffersDestroy(proxyState, resources->tpLocalRank, 1, resources->channelId, connection));
      if (resources->maxRecvs > 1 && ncclParamNetSharedComms()) {
        auto* comms = proxyState->progressState.netComms[resources->netDev] + resources->tpRemoteProxyRank;
        comms->recvRefCount[resources->channelId]--;
        if (comms->recvRefCount[resources->channelId] == 0) {
          NCCLCHECK(proxyState->ncclNet->closeRecv(comms->recvComm[resources->channelId]));
          comms->recvComm[resources->channelId] = nullptr;
          comms->activeAccept[resources->channelId] = 0;
        }
      } else {
        NCCLCHECK(proxyState->ncclNet->closeRecv(resources->netRecvComm));
      }
    } else {
      NCCLCHECK(proxyState->ncclNet->closeRecv(resources->netRecvComm));
    }
  }

  if (resources) {
    // A failed setup can own a view before reaching connConnected.
    if (resources->simple.arena && connection->state != connConnected && resources->netRecvComm) {
      for (int p = 0; p < NCCL_NUM_PROTOCOLS; ++p)
        if (resources->registered[p])
          NCCLCHECK(proxyState->ncclNet->deregMr(resources->netRecvComm, resources->mhandles[p]));
      NCCLCHECK(proxyState->ncclNet->closeRecv(resources->netRecvComm));
    }
    NCCLCHECK(releaseProtocols(resources, connection->send));
    NCCLCHECK(dropFifoPage(proxyState, connection, resources, true));
#ifdef NCCL_BUFFER_FOOTPRINT_TRACE
    delete resources->footprint;
#endif
    free(resources);
    connection->transportResources = nullptr;
  }
  return ncclSuccess;
}

static_assert(NCCL_STEPS <= NCCL_NET_MAX_REQUESTS, "Not enough net requests to cover for steps");

static ncclResult_t sendProxyProgress(struct ncclProxyState* proxyState, struct ncclProxyArgs* args) {
  int checkedNetAttr = 0;
  if (args->state == ncclProxyOpReady) {
    for (int s = 0; s < args->nsubs; s++) {
      struct ncclProxySubArgs* sub = args->subs + s;
      struct sendNetResources* resources = (struct sendNetResources*)(sub->connection->transportResources);
      if (resources->protocol.trace) resources->protocol.observe(args->protocol, sub->reg);
      if (args->protocol == NCCL_PROTO_LL128 && resources->protocol.span &&
          !COMPILER_ATOMIC_LOAD(&resources->registered[NCCL_PROTO_LL128], std::memory_order_acquire))
        return ncclInternalError;
      // Round to next multiple of sliceSteps
      sub->base = ROUNDUP(resources->step, args->chunkSteps);
      // Set step base for next op
      resources->step = sub->base + sub->nsteps;
      sub->posted = sub->transmitted = sub->done = 0;
      ncclProfilerRecordProxyOpEventState(s, args, ncclProfilerProxyOpInProgress_v4);
      if (!sub->reg) sub->sendMhandle = resources->mhandles[args->protocol];
    }
    args->state = ncclProxyOpProgress;
  }
  args->idle = 1;
  if (args->state == ncclProxyOpProgress) {
    int p = args->protocol;
    int maxDepth = std::min(NCCL_STEPS, NCCL_SHARED_STEPS / args->nsubs);
    for (int s = 0; s < args->nsubs; s++) {
      struct ncclProxySubArgs* sub = args->subs + s;
      int postedStepId = sub->posted;
      int transmittedStepId = sub->transmitted;
      int doneStepId = sub->done;
      if (sub->done == sub->nsteps) continue;
      struct sendNetResources* resources = (struct sendNetResources*)(sub->connection->transportResources);
      volatile struct ncclConnFifo* connFifo = (volatile struct ncclConnFifo*)resources->recvMem->connFifo;
      int stepSize = resources->buffSizes[p] / NCCL_STEPS;
      char* localBuff = resources->buffers[p];
      const bool leasedSend = resources->poolClient && p == NCCL_PROTO_SIMPLE && !sub->reg;
      if (leasedSend && !resources->lease.slot) {
        NCCLCHECK(ncclPoolPoll(resources->poolClient, &resources->lease, &sub->sendMhandle));
        if (!resources->lease.slot) continue; // Let unrelated connections progress.
        resources->acquisitions++;
        // One lease covers the whole FIFO, including PAT lookahead and ring wrap.
        for (int i = 0; i < NCCL_STEPS; ++i)
          connFifo[i].offset = resources->lease.slot->offset + i * stepSize;
        std::atomic_thread_fence(std::memory_order_seq_cst);
      }
      // Post buffers to the GPU
      if (sub->posted < sub->nsteps && sub->posted < sub->done + maxDepth) {
#ifdef NCCL_BUFFER_FOOTPRINT_TRACE
        // Dedicated send FIFOs already carry credit. This is the proxy's
        // first post, not a timestamp for the GPU's first write.
        if (!sub->posted && resources->footprint && resources->footprint->uses(p, sub))
          resources->footprint->begin(NetFootprint::now());
#endif
        if (sub->posted == 0 && resources->simple.view && p == NCCL_PROTO_SIMPLE && !sub->reg) {
          auto* record = resources->simple.view->record;
          if (record && !ncclBufferTryAcquire(record, p, args->commHash, args->opCount, &args->bufferLease))
            ncclBufferRecordError(proxyState->bufferManager);
        }
        ncclProfilerStartSendProxyStepEvent(s, args, postedStepId);
        int buffSlot = (sub->base + sub->posted) % NCCL_STEPS;
        // The head is common to all protocols. Even LL/LL128 and registered
        // sends must not grant credit past this operation into the next lease.
        if (resources->shared || resources->poolClient) {
          if (resources->shared && !sub->reg) {
            int sharedBuffSlot = sub->posted % maxDepth;
            ssize_t offset;
            NCCLCHECK(sharedBuffersGet(proxyState, sub->channelId, sharedBuffSlot * args->nsubs + s, &offset, NULL));
            resources->recvMem->connFifo[buffSlot].offset = offset;
            std::atomic_thread_fence(std::memory_order_seq_cst);
          }
          volatile uint64_t* sendHead = resources->gdcSync ? resources->gdcSync : &resources->sendMem->head;
          sub->posted += args->sliceSteps;
          *sendHead = sub->base + sub->posted - NCCL_STEPS;
          if (resources->gdcSync) wc_store_fence(); // Flush out WC write
        } else {
          sub->posted += args->sliceSteps;
        }
        ncclProfilerRecordProxyStepEventState(s, args, postedStepId, ncclProfilerProxyStepSendGPUWait);
        args->idle = 0;
        continue;
      }
      // Check whether we received data from the GPU and send it to the network
      if (sub->transmitted < sub->posted && sub->transmitted < sub->done + NCCL_STEPS) {
        int buffSlot = (sub->base + sub->transmitted) % NCCL_STEPS;
        volatile uint64_t* recvTail = &resources->recvMem->tail;
        uint64_t tail = sub->base + sub->transmitted;
        if (connFifo[buffSlot].size != -1 && (*recvTail > tail || p == NCCL_PROTO_LL)) {
          // We have something to receive, let's check if it's completely ready.
          int size = connFifo[buffSlot].size;
          bool shared = (p == NCCL_PROTO_SIMPLE) && (resources->shared || leasedSend);
          char* buff = shared ? localBuff + connFifo[buffSlot].offset : localBuff + buffSlot * stepSize;
          int ready = 1;
          if (p == NCCL_PROTO_LL128) {
            ready = resources->useGdr;
            if (!ready) {
              // When data is in sysmem, we need to wait until all flags are correct since the GPU only
              // called threadfence()
              uint64_t flag = sub->base + sub->transmitted + 1;
              int nFifoLines = DIVUP(connFifo[buffSlot].size, sizeof(uint64_t) * NCCL_LL128_LINEELEMS);
              volatile uint64_t* lines = (volatile uint64_t*)buff;
              ready = 1;
              for (int i = 0; i < nFifoLines; i++) {
                if (lines[i * NCCL_LL128_LINEELEMS + NCCL_LL128_DATAELEMS] != flag) {
                  ready = 0;
                  break;
                }
              }
            }
          } else if (p == NCCL_PROTO_LL) {
            uint32_t flag = NCCL_LL_FLAG(sub->base + sub->transmitted + 1);
            int nFifoLines = DIVUP(size, sizeof(union ncclLLFifoLine));
            union ncclLLFifoLine* lines = (union ncclLLFifoLine*)buff;
            for (int i = 0; i < nFifoLines; i++) {
              volatile uint32_t* f1 = &lines[i].flag1;
              volatile uint32_t* f2 = &lines[i].flag2;
              if (f1[0] != flag || f2[0] != flag) {
                ready = 0;
                break;
              }
            }
          } else if (p == NCCL_PROTO_SIMPLE) {
            if (resources->shared) {
              buff = sub->reg ? (char*)sub->sendbuff + sub->transmitted * NCCL_MAX_NET_SIZE :
                                localBuff + resources->recvMem->connFifo[buffSlot].offset;
            } else if (sub->reg) {
              size_t sendSize;
              sub->ringAlgo->getNextSendAddr(sub->transmitted, (uint8_t**)&buff, &sendSize, &sub->sendMhandle);
              if (sendSize != (size_t)size) {
                WARN("NET send buffer size %zu does not match FIFO size %d", sendSize, size);
                return ncclInternalError;
              }
            }
          }
          if (ready) {
            ncclProfilerRecordProxyStepEventState(s, args, transmittedStepId, ncclProfilerProxyStepSendPeerWait_v4);
            // Data is ready, try to send.
            // Coverity complains about the size here as pointing to an out-of-scope temporary.  Which is nonsense,
            // since size is a plain integer.
            // coverity[use_invalid:FALSE]
            void* phandle = &sub->pHandles[DIVUP(transmittedStepId, args->sliceSteps) % NCCL_STEPS];
            if (!checkedNetAttr++) setXferNetAttrs(proxyState, args, 1);
            NCCLCHECK(proxyState->ncclNet->isend(resources->netSendComm, buff, size, resources->tpRank,
                                                 sub->sendMhandle, phandle, sub->requests + buffSlot));
            if (sub->requests[buffSlot] != NULL) {
              TRACE(NCCL_NET,
                    "sendProxy [%ld/%d/%d] Isend posted, req %p, buff %p, size %d, proto %d, myRank %d, channelId %d, "
                    "mhandle %p",
                    sub->transmitted, buffSlot, sub->nsteps, sub->requests[buffSlot], buff, size, p, proxyState->tpRank,
                    sub->channelId, sub->sendMhandle);
              sub->transSize = size;
              sub->transmitted += args->sliceSteps;
              ncclProfilerRecordProxyStepEventState(s, args, transmittedStepId, ncclProfilerProxyStepSendWait);
              args->idle = 0;
              continue;
            }
          }
        }
      }
      // Check whether the network has completed some send operations.
      if (sub->done < sub->transmitted) {
        int done;
        int size;
        int buffSlot = (sub->base + sub->done) % NCCL_STEPS;
        NCCLCHECK(proxyState->ncclNet->test(sub->requests[buffSlot], &done, &size));
        if (done) {
          // Make sure size is reset to -1 before we update the head.
          connFifo[buffSlot].size = -1;
          std::atomic_thread_fence(std::memory_order_seq_cst);
          TRACE(NCCL_NET, "sendProxy [%ld/%d/%d] request %p done", sub->done, buffSlot, sub->nsteps,
                sub->requests[buffSlot]);
          sub->done += args->sliceSteps;
          ncclProfilerStopProxyStepEvent(s, args, doneStepId);

          if (!resources->shared && !resources->poolClient) {
            volatile uint64_t* sendHead = resources->gdcSync ? resources->gdcSync : &resources->sendMem->head;
            *sendHead = sub->base + sub->done;
            if (resources->gdcSync) wc_store_fence(); // Flush out WC write
          }
          args->idle = 0;
          if (sub->done == sub->nsteps) {
            // All sends completed in FIFO order. isend alone cannot retire a DMA source.
            if (leasedSend && !resources->lease.retire()) return ncclInternalError;
#ifdef NCCL_BUFFER_FOOTPRINT_TRACE
            if (resources->footprint) resources->footprint->finish(args, sub);
#endif
            if (args->bufferLease.record && !ncclBufferRelease(&args->bufferLease))
              ncclBufferRecordError(proxyState->bufferManager);
            args->done++;
            if (sub->ringAlgo && sub->ringAlgo->decRefCount() == 0) delete sub->ringAlgo;
            sub->ringAlgo = NULL;
          }
        }
      }
    }
    if (args->done == args->nsubs) {
      for (int s = 0; s < args->nsubs; s++) {
        ncclProfilerStopProxyOpEvent(s, args);
      }
      args->state = ncclProxyOpNone;
    }
  }
  return ncclSuccess;
}

// Only a dedicated GDR SIMPLE receive owns one independent device slice.
// Shared and registered transfers can refer to a different physical buffer.
static bool isDedicatedRecv(ncclProxyArgs* args, ncclProxySubArgs* sub, recvNetResources* res) {
  return args->protocol == NCCL_PROTO_SIMPLE && args->nsubs == 1 && !sub->reg && !res->shared &&
         res->useGdr && res->connIndex == 0;
}

#if defined(NCCL_NET_RECV_TRACE) && defined(NCCL_OS_LINUX)
static void recordRecv(ncclProxyState* state, ncclProxyArgs* args, recvNetResources* res, uint64_t ns, char kind) {
  ncclNetRecvTrace::record(ns, kind, res->traceId, args->commHash, args->opCount, res->channelId,
                           res->tracePeer, state->cudaDev, res->netDev, res->buffSizes[NCCL_PROTO_SIMPLE]);
}
#endif

static ncclResult_t recvProxyProgress(struct ncclProxyState* proxyState, struct ncclProxyArgs* args) {
  int checkedNetAttr = 0;
  if (args->state == ncclProxyOpReady) {
    // Initialize subs and group them by same recvComm.
    void* recvComm;
    int groupSize = 0;
    int maxRecvs = 1;
    for (int s = 0; s < args->nsubs; s++) {
      struct ncclProxySubArgs* sub = args->subs + s;
      if (groupSize == maxRecvs) {
        groupSize = 0;
      } else if (s > 0) {
        // Find next sub with the same recvComm
        int next;
        for (next = s; next < args->nsubs; next++) {
          struct recvNetResources* nextRes =
            (struct recvNetResources*)(args->subs[next].connection->transportResources);
          if (nextRes->netRecvComm == recvComm) break;
        }
        if (next == args->nsubs) {
          // Not found
          groupSize = 0;
        } else if (s != next) {
          // We found a sub later with the same recvComm ; swap subs
          struct ncclProxySubArgs temp;
          memcpy(&temp, sub, sizeof(struct ncclProxySubArgs));
          memcpy(sub, args->subs + next, sizeof(struct ncclProxySubArgs));
          memcpy(args->subs + next, &temp, sizeof(struct ncclProxySubArgs));
        }
      }
      groupSize++;
      struct recvNetResources* resources = (struct recvNetResources*)(sub->connection->transportResources);
      maxRecvs = resources->maxRecvs;
      recvComm = resources->netRecvComm;
      if (resources->protocol.trace) resources->protocol.observe(args->protocol, sub->reg);
      if (args->protocol == NCCL_PROTO_LL128 && resources->protocol.span &&
          !COMPILER_ATOMIC_LOAD(&resources->registered[NCCL_PROTO_LL128], std::memory_order_acquire))
        return ncclInternalError;
      // Round to next multiple of sliceSteps
      sub->base = ROUNDUP(resources->step, args->chunkSteps);
      // Set step base for next op
      resources->step = sub->base + sub->nsteps;
      sub->posted = sub->received = sub->transmitted = sub->done = 0;
      sub->regBufferReady = 0;
      for (int i = 0; i < groupSize; i++) sub[-i].groupSize = groupSize;
      ncclProfilerRecordProxyOpEventState(s, args, ncclProfilerProxyOpInProgress_v4);
      if (!sub->reg) {
        if (args->protocol == NCCL_PROTO_SIMPLE && resources->simple.arena) {
          if (!resources->poolClient) NCCLCHECK(acquireRecvBuffer(proxyState, resources, &sub->recvMhandle));
        } else {
          sub->recvMhandle = resources->mhandles[args->protocol];
        }
      }
    }
    args->state = ncclProxyOpProgress;
  }
  args->idle = 1;
  if (args->state == ncclProxyOpProgress) {
    int p = args->protocol;
    int maxDepth = std::min(NCCL_STEPS, NCCL_SHARED_STEPS / args->nsubs);
    for (int s = 0; s < args->nsubs; s += args->subs[s].groupSize) {
      struct ncclProxySubArgs* subGroup = args->subs + s;
      int subCount = 0;
      void* ptrs[NCCL_PROXY_MAX_SUBS];
      size_t sizes[NCCL_PROXY_MAX_SUBS];
      int tags[NCCL_PROXY_MAX_SUBS];
      void* mhandles[NCCL_PROXY_MAX_SUBS];
      void* phandles[NCCL_PROXY_MAX_SUBS];
      for (int i = 0; i < subGroup->groupSize; i++) {
        struct ncclProxySubArgs* sub = subGroup + i;
        int postedStepId = sub->posted;
        if (sub->posted < sub->nsteps) {
          if (sub->posted >= sub->done + maxDepth) {
            subCount = 0;
            break;
          }
          struct recvNetResources* resources = (struct recvNetResources*)(sub->connection->transportResources);
          // Dedicated receives have their own netRecvComm. A miss defers
          // only this group. Never re-enter Ready and advance step twice.
          if (resources->poolClient && p == NCCL_PROTO_SIMPLE && !sub->reg && !resources->lease.slot) {
            NCCLCHECK(ncclPoolPoll(resources->poolClient, &resources->lease, &sub->recvMhandle));
            if (!resources->lease.slot) {
              subCount = 0;
              break;
            }
            ++resources->acquisitions;
          }
          ncclProfilerStartRecvProxyStepEvent(s + i, args, postedStepId);
          int stepSize = resources->buffSizes[p] / NCCL_STEPS;
          char* localBuff = resources->buffers[p];
          int buffSlot = (sub->base + sub->posted) % NCCL_STEPS;
          volatile struct ncclConnFifo* connFifo = (volatile struct ncclConnFifo*)resources->recvMem->connFifo;
          if (p == NCCL_PROTO_SIMPLE) {
            if (resources->shared) {
              if (sub->reg) {
                // Wait until CUDA kernel has started before we access the user buffer directly.
                if (!sub->regBufferReady) {
                  if (connFifo[sub->base % NCCL_STEPS].size == -1) continue;
                  sub->regBufferReady = 1;
                  connFifo[sub->base % NCCL_STEPS].size = -1;
                }
                ptrs[subCount] = sub->recvbuff + sub->posted * NCCL_MAX_NET_SIZE;
                sizes[subCount] =
                  std::min((ssize_t)NCCL_MAX_NET_SIZE, (ssize_t)(sub->nbytes - sub->posted * NCCL_MAX_NET_SIZE));
              } else {
                int sharedBuffSlot = sub->posted % maxDepth;
                ssize_t offset;
                NCCLCHECK(sharedBuffersGet(proxyState, sub->channelId, sharedBuffSlot * args->nsubs + s + i, &offset,
                                           sizes + subCount));
                connFifo[buffSlot].offset = offset;
                ptrs[subCount] = localBuff + offset;
              }
            } else {
              if (sub->reg) {
                if (!sub->regBufferReady) {
                  if (connFifo[sub->base % NCCL_STEPS].size == -1) continue;
                  sub->regBufferReady = 1;
                  connFifo[sub->base % NCCL_STEPS].size = -1;
                }
                sub->ringAlgo->getNextRecvAddr(sub->posted, (uint8_t**)&ptrs[subCount], &sizes[subCount],
                                               &sub->recvMhandle);
              } else {
                ssize_t offset = buffSlot * stepSize;
                if (resources->simple.arena) {
                  offset += resources->lease.slot->offset;
                  connFifo[buffSlot].offset = offset;
                }
                ptrs[subCount] = localBuff + offset;
                sizes[subCount] = stepSize * args->sliceSteps;
              }
            }
          } else {
            ptrs[subCount] = localBuff + buffSlot * stepSize;
            sizes[subCount] = stepSize * args->sliceSteps;
          }
          // if (sub->nbytes < sizes[subCount]) sizes[subCount] = sub->nbytes;
          tags[subCount] = resources->tpRemoteRank;
          mhandles[subCount] = sub->recvMhandle;
          phandles[subCount] = &sub->pHandles[DIVUP(postedStepId, args->sliceSteps) % NCCL_STEPS];
          subCount++;
        }
      }
      if (subCount) {
        uint64_t step = subGroup->posted;
        struct recvNetResources* resources = (struct recvNetResources*)(subGroup->connection->transportResources);
        void** requestPtr = subGroup->requests + (step % NCCL_STEPS);
        bool ignoreCompletion = ncclParamNetOptionalRecvCompletion() &&
                                ((args->protocol == NCCL_PROTO_LL128) || (args->protocol == NCCL_PROTO_LL)) &&
                                (subCount == 1);
        if (!checkedNetAttr++) setXferNetAttrs(proxyState, args, 0);
        if (ignoreCompletion) *requestPtr = (void*)NCCL_NET_OPTIONAL_RECV_COMPLETION;
        // Keep using the original address even if tracking fails. A null
        // request at step zero means that the plugin will be polled again.
        bool reserved = false;
        if (step == 0 && !resources->simple.arena && isDedicatedRecv(args, subGroup, resources)) {
          auto* record = resources->simple.view ? resources->simple.view->record : resources->bufferRecord;
          if (record) {
            reserved = ncclBufferTryAcquire(record, p, args->commHash, args->opCount, &args->bufferLease);
            if (!reserved) ncclBufferRecordError(proxyState->bufferManager);
          }
        }
#if defined(NCCL_NET_RECV_TRACE) && defined(NCCL_OS_LINUX)
        // Failed posts do not start ownership. Include time inside the successful irecv.
        uint64_t startNs = step == 0 && isDedicatedRecv(args, subGroup, resources) ? ncclNetRecvTrace::now() : 0;
#endif
#ifdef NCCL_BUFFER_FOOTPRINT_TRACE
        // Dedicated connections own distinct recvComms. Ignore unsuccessful
        // post attempts, but include time spent inside the accepted irecv.
        auto* footprint = resources->footprint;
        bool firstPost = footprint && !step && subGroup->groupSize == 1 && footprint->uses(p, subGroup);
        uint64_t netStart = firstPost ? NetFootprint::now() : 0;
#endif
        ncclResult_t post = proxyState->ncclNet->irecv(resources->netRecvComm, subCount, ptrs, sizes, tags, mhandles,
                                                        phandles, requestPtr);
        if (reserved && ((post != ncclSuccess && post != ncclInProgress) || !*requestPtr) &&
            !ncclBufferCancel(&args->bufferLease))
          ncclBufferRecordError(proxyState->bufferManager);
        NCCLCHECK(post);
        if (*requestPtr) {
#ifdef NCCL_BUFFER_FOOTPRINT_TRACE
          if (firstPost) footprint->begin(netStart);
#endif
#if defined(NCCL_NET_RECV_TRACE) && defined(NCCL_OS_LINUX)
          if (startNs) recordRecv(proxyState, args, resources, startNs, 'B');
#endif
          subGroup->recvRequestsCache[step % NCCL_STEPS] = *requestPtr;
          subGroup->recvRequestsSubCount = subCount;
          for (int i = 0; i < subGroup->groupSize; i++) {
            struct ncclProxySubArgs* sub = subGroup + i;
            int postedStepId = sub->posted;
            TRACE(NCCL_NET,
                  "recvProxy [%ld/%ld/%d] Irecv posted, buff %p, size %ld, myRank %d, channelId %d, mhandle %p",
                  sub->posted, (sub->base + sub->posted) % NCCL_STEPS, sub->nsteps, ptrs[i], sizes[i],
                  proxyState->tpRank, sub->channelId, mhandles[i]);
            sub->posted += args->sliceSteps;
            ncclProfilerRecordProxyStepEventState(s + i, args, postedStepId, ncclProfilerProxyStepRecvWait);
          }
          args->idle = 0;
        }
      }
    }
    if (args->idle == 0) return ncclSuccess;

    for (int s = 0; s < args->nsubs; s += args->subs[s].groupSize) {
      struct ncclProxySubArgs* subGroup = args->subs + s;
      if (subGroup->posted > subGroup->received) {
        uint64_t step = subGroup->received;
        int done;
        void* ptrs[NCCL_PROXY_MAX_SUBS];
        int sizes[NCCL_PROXY_MAX_SUBS];
        void* mhandles[NCCL_PROXY_MAX_SUBS];
        for (int i = 0; i < NCCL_PROXY_MAX_SUBS; i++) sizes[i] = 0;
        NCCLCHECK(proxyState->ncclNet->test(subGroup->requests[step % NCCL_STEPS], &done, sizes));
        if (done) {
          int needFlush = 0;
          int totalSize = 0;
          for (int i = 0; i < NCCL_PROXY_MAX_SUBS; i++) totalSize += sizes[i];
          for (int i = 0; i < subGroup->groupSize; i++) {
            struct ncclProxySubArgs* sub = subGroup + i;
            int receivedStepId = sub->received;
            sub->transSize = sizes[i];
            sub->received += args->sliceSteps;
            ncclProfilerRecordProxyStepEventState(s + i, args, receivedStepId, ncclProfilerProxyStepRecvFlushWait);
            if (step < sub->nsteps) {
              struct recvNetResources* resources = (struct recvNetResources*)(sub->connection->transportResources);
              if (resources->useGdr) needFlush |= resources->needFlush;
            }
          }
          subGroup->requests[step % NCCL_STEPS] = NULL;
          if (totalSize > 0 && p == NCCL_PROTO_SIMPLE && needFlush) {
            // GDRCOPY support
            struct recvNetResources* resources = (struct recvNetResources*)(subGroup->connection->transportResources);
            if (resources->gdcFlush) {
#if defined(__x86_64__)
              // Order CQE-poll loads ahead of the flush load: prevents the WC
              // read from being speculatively dispatched onto PCIe before the
              // NIC's posted writes have entered the fabric.
              asm volatile("mfence" ::: "memory");
              // Force a PCIe read from GPU memory: stalls the CPU until all prior
              // PCIe posted writes (including NIC DMA) to this endpoint are committed.
              asm volatile("mov (%0), %%eax" ::"l"(resources->gdcFlush) : "%eax", "memory");
#else
              // Portable equivalent. seq_cst fence keeps the load inside
              // ncclGdrCudaRead from being reordered ahead of the CQE poll.
              std::atomic_thread_fence(std::memory_order_seq_cst);
              uint64_t dummy;
              NCCLCHECK(ncclGdrCudaRead(resources->gdrDesc, &dummy, resources->gdcFlush, sizeof(dummy)));
#endif
            } else {
              int subCount = 0;
              for (int i = 0; i < subGroup->groupSize; i++) {
                struct ncclProxySubArgs* sub = subGroup + i;
                if (step < sub->nsteps) {
                  struct recvNetResources* resources = (struct recvNetResources*)(sub->connection->transportResources);
                  int stepSize = resources->buffSizes[p] / NCCL_STEPS;
                  char* localBuff = resources->buffers[p];
                  int buffSlot = (sub->base + sub->received - args->sliceSteps) % NCCL_STEPS;
                  if (resources->shared) {
                    ptrs[subCount] = sub->reg ? (char*)sub->recvbuff + step * NCCL_MAX_NET_SIZE :
                                                localBuff + resources->recvMem->connFifo[buffSlot].offset;
                  } else {
                    if (sub->reg) {
                      sub->ringAlgo->getNextRecvAddr(step, (uint8_t**)&ptrs[subCount], NULL, &sub->recvMhandle);
                    } else {
                      ptrs[subCount] = localBuff + (resources->simple.arena && p == NCCL_PROTO_SIMPLE ?
                          resources->recvMem->connFifo[buffSlot].offset : buffSlot * stepSize);
                    }
                  }
                  mhandles[subCount] = sub->recvMhandle;
                  subCount++;
                }
              }
              struct recvNetResources* resources = (struct recvNetResources*)(subGroup->connection->transportResources);
              NCCLCHECK(proxyState->ncclNet->iflush(resources->netRecvComm, subCount, ptrs, sizes, mhandles,
                                                    subGroup->requests + (step % NCCL_STEPS)));
            }
          }
          args->idle = 0;
        }
      }
    }
    if (args->idle == 0) return ncclSuccess;

    for (int s = 0; s < args->nsubs; s += args->subs[s].groupSize) {
      struct ncclProxySubArgs* subGroup = args->subs + s;
      if (subGroup->received > subGroup->transmitted) {
        uint64_t step = subGroup->transmitted;
        int done = 1;
        void* request = subGroup->requests[step % NCCL_STEPS];
        if (request) NCCLCHECK(proxyState->ncclNet->test(request, &done, NULL));
        if (done) {
          for (int i = 0; i < subGroup->groupSize; i++) {
            struct ncclProxySubArgs* sub = subGroup + i;
            int transmittedStepId = sub->transmitted;

            sub->transmitted += args->sliceSteps;
            ncclProfilerRecordProxyStepEventState(s + i, args, transmittedStepId, ncclProfilerProxyStepRecvGPUWait);
            if (step < sub->nsteps) {
              std::atomic_thread_fence(std::memory_order_seq_cst);
              struct recvNetResources* resources = (struct recvNetResources*)(sub->connection->transportResources);
              volatile uint64_t* recvTail = resources->gdcSync ? resources->gdcSync : &resources->recvMem->tail;
              *recvTail = sub->base + sub->transmitted;
              if (resources->gdcSync) wc_store_fence(); // Flush out WC write
            }
          }
          args->idle = 0;
        }
      }
    }
    if (args->idle == 0) return ncclSuccess;

    for (int s = 0; s < args->nsubs; s += args->subs[s].groupSize) {
      struct ncclProxySubArgs* subGroup = args->subs + s;
      for (int i = 0; i < subGroup->groupSize; i++) {
        struct ncclProxySubArgs* sub = subGroup + i;
        if (sub->done == sub->nsteps) continue;
        if (sub->transmitted > sub->done) {
          struct recvNetResources* resources = (struct recvNetResources*)(sub->connection->transportResources);
          volatile uint64_t* sendHead = &resources->sendMem->head;
          uint64_t done = *sendHead;
          while (
            done > sub->base + sub->done &&
            // LL and LL128 can acknowledge 0-bytes send before they even happen. Don't go past what we transmitted.
            sub->transmitted > sub->done) {
            if (subGroup->recvRequestsCache[sub->done % NCCL_STEPS]) {
              // the multirecv requests are only cached in the first sub.
              if (proxyState->ncclNet->irecvConsumed) {
                NCCLCHECK(proxyState->ncclNet->irecvConsumed(resources->netRecvComm, subGroup->recvRequestsSubCount,
                                                             subGroup->recvRequestsCache[sub->done % NCCL_STEPS]));
              }
              subGroup->recvRequestsCache[sub->done % NCCL_STEPS] = NULL;
            }
            int doneStepId = sub->done;
            sub->done += args->sliceSteps;
            ncclProfilerStopProxyStepEvent(s + i, args, doneStepId);
            args->idle = 0;
            if (sub->done == sub->nsteps) {
              // The GPU acknowledged the last slice and irecvConsumed has returned.
              if (p == NCCL_PROTO_SIMPLE && !sub->reg && resources->simple.arena &&
                  !resources->lease.retire()) return ncclInternalError;
#ifdef NCCL_BUFFER_FOOTPRINT_TRACE
              if (resources->footprint) resources->footprint->finish(args, sub);
#endif
#if defined(NCCL_NET_RECV_TRACE) && defined(NCCL_OS_LINUX)
              if (isDedicatedRecv(args, sub, resources))
                recordRecv(proxyState, args, resources, ncclNetRecvTrace::now(), 'E');
#endif
              if (args->bufferLease.record && !ncclBufferRelease(&args->bufferLease))
                ncclBufferRecordError(proxyState->bufferManager);
              args->done++;
              if (sub->ringAlgo && sub->ringAlgo->decRefCount() == 0) delete sub->ringAlgo;
              sub->ringAlgo = NULL;
              break;
            }
          }
        }
      }
    }
    if (args->done == args->nsubs) {
      args->state = ncclProxyOpNone;
      for (int s = 0; s < args->nsubs; s++) {
        ncclProfilerStopProxyOpEvent(s, args);
      }
    }
  }
  return ncclSuccess;
}

ncclResult_t ncclNetDeregBuffer(struct ncclComm* comm, struct ncclProxyConnector* proxyConn, void* handle) {
  NCCLCHECK(ncclProxyCallBlocking(comm, proxyConn, ncclProxyMsgDeregister, &handle, sizeof(void*), NULL, 0));
  INFO(NCCL_REG, "rank %d - deregistered net buffer handle %p", comm->rank, handle);
  return ncclSuccess;
}

static ncclResult_t netRegisterBuffer(ncclComm* comm, const void* userbuff, size_t buffSize,
                                      struct ncclConnector** peerConns, int nPeers, struct ncclReg* regRecord,
                                      int* outRegBufFlag, void** outHandle, int numSegments) {
  ncclResult_t ret = ncclSuccess;
  int gdrFlag = 1;

  if (regRecord) {
    for (int p = 0; p < nPeers; ++p) {
      struct ncclConnector* peerConn = peerConns[p];
      struct ncclProxyConnector* peerProxyConn = NULL;
      struct ncclRegNetHandles* netHandle = NULL;
      bool found = false;
      if (peerConn == NULL) continue;
      peerProxyConn = &peerConn->proxyConn;
      netHandle = regRecord->netHandleHead;
      while (netHandle) {
        if (netHandle->proxyConn == peerProxyConn) {
          found = true;
          break;
        }
        netHandle = netHandle->next;
      }
      if (found) {
        *outRegBufFlag = 1;
        outHandle[p] = netHandle->handle;
        INFO(NCCL_REG, "rank %d - NET reuse buffer %p size %ld (baseAddr %p size %ld) handle %p", comm->rank, userbuff,
             buffSize, (void*)regRecord->begAddr, regRecord->endAddr - regRecord->begAddr, netHandle->handle);
      } else {
        struct netRegInfo info = {regRecord->begAddr, regRecord->endAddr - regRecord->begAddr, numSegments};
        void* handle = NULL;

        if (peerConn->conn.flags & NCCL_DIRECT_NIC) {
          NCCLCHECKGOTO(ncclProxyCallBlocking(comm, peerProxyConn, ncclProxyMsgRegister, &info,
                                              sizeof(struct netRegInfo), &handle, sizeof(void*)),
                        ret, fail);
          if (handle) {
            struct ncclRegNetHandles* netHandle;
            regRecord->state |= NET_REG_COMPLETE;
            NCCLCHECK(ncclCalloc(&netHandle, 1));
            netHandle->handle = handle;
            netHandle->proxyConn = peerProxyConn;
            netHandle->next = regRecord->netHandleHead;
            regRecord->netHandleHead = netHandle;
            outHandle[p] = handle;
            *outRegBufFlag = 1;
            INFO(NCCL_REG, "rank %d - NET register userbuff %p (handle %p), buffSize %ld", comm->rank, userbuff, handle,
                 buffSize);
          } else {
            goto fail;
          }
        } else {
          gdrFlag = 0;
          goto fail;
        }
      }
    }
  }

exit:
  return ret;
fail:
  *outRegBufFlag = 0;
  INFO(NCCL_REG, "rank %d failed to NET register userbuff %p buffSize %ld GDR flag %d", comm->rank, userbuff, buffSize,
       gdrFlag);
  goto exit;
}

ncclResult_t ncclNetLocalRegisterBuffer(ncclComm* comm, const void* userbuff, size_t buffSize,
                                        struct ncclConnector** peerConns, int nPeers, int* outRegBufFlag,
                                        void** outHandle) {
  ncclResult_t ret = ncclSuccess;
  struct ncclReg* regRecord = NULL;
  bool isValid = false;
  void* base = NULL;
  size_t baseSize = 0;

  *outRegBufFlag = 0;
  if (comm && userbuff && buffSize > 0 && nPeers > 0) {
    NCCLCHECKGOTO(ncclRegFind(comm, userbuff, buffSize, &regRecord), ret, fail);
    NCCLCHECKGOTO(ncclRegLocalIsValid(regRecord, &isValid), ret, fail);
    if (isValid) {
      int numSegments = 0;
      NCCLCHECK(ncclCuMemGetAddressRange((CUdeviceptr)userbuff, buffSize, (CUdeviceptr*)&base, &baseSize,
                                         &numSegments));
      if (numSegments > 1 && !ncclParamMultiSegmentRegister()) goto exit;
      NCCLCHECKGOTO(netRegisterBuffer(comm, userbuff, buffSize, peerConns, nPeers, regRecord, outRegBufFlag, outHandle,
                                      numSegments),
                    ret, fail);
    }
  }

exit:
  return ret;
fail:
  *outRegBufFlag = 0;
  goto exit;
}

struct ncclNetCleanupCallback {
  struct ncclCommCallback base;
  struct ncclComm* comm;
  struct ncclReg* reg;
};

static ncclResult_t cleanupNet(struct ncclComm* comm, struct ncclCommCallback* cb) {
  struct ncclNetCleanupCallback* obj = (struct ncclNetCleanupCallback*)cb;
  NCCLCHECK(ncclCommGraphDeregister(obj->comm, obj->reg));
  free(obj);
  return ncclSuccess;
}

ncclResult_t ncclNetGraphRegisterBuffer(
  ncclComm* comm, const void* userbuff, size_t buffSize, struct ncclConnector** peerConns, int nPeers,
  int* outRegBufFlag, void** outHandle,
  struct ncclIntruQueue<struct ncclCommCallback, &ncclCommCallback::next>* cleanupQueue, int* nCleanupQueueElts) {
  ncclResult_t ret = ncclSuccess;
  struct ncclNetCleanupCallback* record = NULL;
  struct ncclReg* regRecord = NULL;
  void* base = NULL;
  size_t baseSize = 0;

  *outRegBufFlag = 0;
  if (comm && userbuff && buffSize > 0 && nPeers > 0) {
    int numSegments = 0;
    NCCLCHECK(ncclCuMemGetAddressRange((CUdeviceptr)userbuff, buffSize, (CUdeviceptr*)&base, &baseSize, &numSegments));
    if (numSegments > 1 && !ncclParamMultiSegmentRegister()) goto exit;
    NCCLCHECKGOTO(ncclCommGraphRegister(comm, base, baseSize, (void**)&regRecord), ret, fail);
    NCCLCHECKGOTO(netRegisterBuffer(comm, userbuff, buffSize, peerConns, nPeers, regRecord, outRegBufFlag, outHandle,
                                    numSegments),
                  ret, fail);
    if (*outRegBufFlag) {
      NCCLCHECKGOTO(ncclCalloc(&record, 1), ret, fail);
      record->base.fn = cleanupNet;
      record->comm = comm;
      record->reg = regRecord;
      ncclIntruQueueEnqueue(cleanupQueue, (struct ncclCommCallback*)record);
      if (nCleanupQueueElts) *nCleanupQueueElts += 1;
    } else {
      NCCLCHECKGOTO(ncclCommGraphDeregister(comm, regRecord), ret, fail);
    }
  }
exit:
  return ret;
fail:
  *outRegBufFlag = 0;
  goto exit;
}

static ncclResult_t sendProxyRegBuffer(struct ncclProxyConnection* connection, struct ncclProxyState* proxyState,
                                       void* reqBuff, int reqSize, void* respBuff, int respSize, int* done) {
  void* handle = NULL;
  struct netRegInfo* info = (struct netRegInfo*)reqBuff;
  struct sendNetResources* resources = (struct sendNetResources*)(connection->transportResources);
  // The value of ret is ignored
  ncclResult_t ret;
  bool needReg = true;

  if (reqSize != sizeof(struct netRegInfo)) {
    WARN("Invalid NET register request size %d, expected %zu", reqSize, sizeof(struct netRegInfo));
    return ncclInternalError;
  }
  if (respSize != sizeof(void*)) {
    WARN("Invalid NET register response size %d, expected %zu", respSize, sizeof(void*));
    return ncclInternalError;
  }
  int numSegments = info->numSegments;

#if CUDART_VERSION >= 11070
  /* DMA-BUF support */
  int dmabuf_fd = -1;
  if (resources->useDmaBuf) {
    size_t dmaBufSize = info->size;
    ALIGN_SIZE(dmaBufSize, ncclOsGetPageSize());
    CUCHECKGOTO(cuMemGetHandleForAddressRange((void*)&dmabuf_fd, (CUdeviceptr)info->buffer, dmaBufSize,
                                              CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD,
                                              getHandleForAddressRangeFlags(resources->useGdr)),
                ret, peermem);
    NCCLCHECKGOTO(proxyState->ncclNet->regMrDmaBuf(resources->netSendComm, (void*)info->buffer, info->size,
                                                   NCCL_PTR_CUDA, 0ULL, dmabuf_fd, &handle),
                  ret, peermem);
    needReg = false;
  }
peermem:
  // Close the DMA-BUF fd on every exit path: the success path above and the
  // regMrDmaBuf-failure fallthrough that may still register via regMr below.
  if (dmabuf_fd != -1) (void)close(dmabuf_fd);
#endif
  if (needReg) {
    // Non-dmabuf regMr does not support multiple physical segments
    if (numSegments > 1) {
      INFO(NCCL_NET | NCCL_REG,
           "Buffer %p (size %zu, numSegments %d) not registered as DMABuf is not available. Non-DMABuf registration "
           "currently does not support multiple segments.",
           (void*)info->buffer, info->size, numSegments);
      goto fail;
    } else {
      NCCLCHECKGOTO(proxyState->ncclNet->regMr(resources->netSendComm, (void*)info->buffer, info->size, NCCL_PTR_CUDA,
                                               &handle),
                    ret, fail);
    }
  }

exit:
  if (handle) {
    struct proxyMemHandle* memHandle;
    NCCLCHECK(ncclCalloc(&memHandle, 1));
    memHandle->handle = handle;
    ncclIntruQueueEnqueue(&connection->proxyMemHandleQueue, memHandle);
  }
  memcpy(respBuff, (void*)&handle, sizeof(void*));
  *done = 1;
  return ncclSuccess;
fail:
  handle = NULL;
  goto exit;
}

static ncclResult_t recvProxyRegBuffer(struct ncclProxyConnection* connection, struct ncclProxyState* proxyState,
                                       void* reqBuff, int reqSize, void* respBuff, int respSize, int* done) {
  void* handle = NULL;
  struct netRegInfo* info = (struct netRegInfo*)reqBuff;
  struct recvNetResources* resources = (struct recvNetResources*)(connection->transportResources);
  // The value of ret is ignored
  ncclResult_t ret;
  bool needReg = true;

  if (reqSize != sizeof(struct netRegInfo)) {
    WARN("Invalid NET register request size %d, expected %zu", reqSize, sizeof(struct netRegInfo));
    return ncclInternalError;
  }
  if (respSize != sizeof(void*)) {
    WARN("Invalid NET register response size %d, expected %zu", respSize, sizeof(void*));
    return ncclInternalError;
  }
  int numSegments = info->numSegments;

#if CUDART_VERSION >= 11070
  /* DMA-BUF support */
  int dmabuf_fd = -1;
  if (resources->useDmaBuf) {
    size_t dmaBufSize = info->size;
    ALIGN_SIZE(dmaBufSize, ncclOsGetPageSize());
    CUCHECKGOTO(cuMemGetHandleForAddressRange((void*)&dmabuf_fd, (CUdeviceptr)info->buffer, dmaBufSize,
                                              CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD,
                                              getHandleForAddressRangeFlags(resources->useGdr)),
                ret, peermem);
    NCCLCHECKGOTO(proxyState->ncclNet->regMrDmaBuf(resources->netRecvComm, (void*)info->buffer, info->size,
                                                   NCCL_PTR_CUDA, 0ULL, dmabuf_fd, &handle),
                  ret, peermem);
    needReg = false;
  }
peermem:
  // Close the DMA-BUF fd on every exit path: the success path above and the
  // regMrDmaBuf-failure fallthrough that may still register via regMr below.
  if (dmabuf_fd != -1) (void)close(dmabuf_fd);
#endif
  if (needReg) {
    // Non-dmabuf regMr does not support multiple physical segments
    if (numSegments > 1) {
      INFO(NCCL_NET | NCCL_REG,
           "Buffer %p (size %zu, numSegments %d) not registered as DMABuf is not available. Non-DMABuf registration "
           "currently does not support multiple segments.",
           (void*)info->buffer, info->size, numSegments);
      goto fail;
    } else {
      NCCLCHECKGOTO(proxyState->ncclNet->regMr(resources->netRecvComm, (void*)info->buffer, info->size, NCCL_PTR_CUDA,
                                               &handle),
                    ret, fail);
    }
  }

exit:
  if (handle) {
    struct proxyMemHandle* memHandle;
    NCCLCHECK(ncclCalloc(&memHandle, 1));
    memHandle->handle = handle;
    ncclIntruQueueEnqueue(&connection->proxyMemHandleQueue, memHandle);
  }
  memcpy(respBuff, (void*)&handle, sizeof(void*));
  *done = 1;
  return ncclSuccess;
fail:
  handle = NULL;
  goto exit;
}

static bool netHandleCmp(struct proxyMemHandle* a, struct proxyMemHandle* b) {
  return a->handle == b->handle;
}

static ncclResult_t sendProxyDeregBuffer(struct ncclProxyConnection* connection, struct ncclProxyState* proxyState,
                                         void* reqBuff, int reqSize, int* done) {
  void* handle;
  struct sendNetResources* resources = (struct sendNetResources*)(connection->transportResources);

  if (reqSize != sizeof(void*)) {
    WARN("Invalid NET deregister request size %d, expected %zu", reqSize, sizeof(void*));
    return ncclInternalError;
  }
  memcpy(&handle, reqBuff, sizeof(void*));
  if (handle) {
    struct proxyMemHandle memHandle = {};
    struct proxyMemHandle* deletedHandle;
    memHandle.handle = handle;
    deletedHandle = ncclIntruQueueDelete(&connection->proxyMemHandleQueue, &memHandle, netHandleCmp);
    free(deletedHandle);
  }
  NCCLCHECK(proxyState->ncclNet->deregMr(resources->netSendComm, handle));
  *done = 1;
  return ncclSuccess;
}

static ncclResult_t recvProxyDeregBuffer(struct ncclProxyConnection* connection, struct ncclProxyState* proxyState,
                                         void* reqBuff, int reqSize, int* done) {
  void* handle;
  struct recvNetResources* resources = (struct recvNetResources*)(connection->transportResources);

  if (reqSize != sizeof(void*)) {
    WARN("Invalid NET deregister request size %d, expected %zu", reqSize, sizeof(void*));
    return ncclInternalError;
  }
  memcpy(&handle, reqBuff, sizeof(void*));
  if (handle) {
    struct proxyMemHandle memHandle = {};
    struct proxyMemHandle* deletedHandle;
    memHandle.handle = handle;
    deletedHandle = ncclIntruQueueDelete(&connection->proxyMemHandleQueue, &memHandle, netHandleCmp);
    free(deletedHandle);
  }
  NCCLCHECK(proxyState->ncclNet->deregMr(resources->netRecvComm, handle));
  *done = 1;
  return ncclSuccess;
}

struct ncclTransport netTransport = {
  "NET",
  canConnect,
  {sendSetup, sendConnect, sendFree, proxySharedInit, sendProxySetup, sendProxyConnect, sendProxyFree,
   sendProxyProgress, sendProxyRegBuffer, sendProxyDeregBuffer},
  {recvSetup, recvConnect, recvFree, proxySharedInit, recvProxySetup, recvProxyConnect, recvProxyFree,
   recvProxyProgress, recvProxyRegBuffer, recvProxyDeregBuffer}
};
