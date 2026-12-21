/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2016-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "comm.h"
#include "fabric/net_recv_trace.h"
#include "fabric/buffer_plan.h"
#include "alloc.h"
#include "info.h"
#include "collectives.h"
#include "socket.h"
#include "shmutils.h"
#define ENABLE_TIMER 0
#include "timer.h"
#include "profiler.h"
#include "transport.h"
#include "cpuset.h"
#include "compiler.h"
#include "os.h"

#include <algorithm>
#include <mutex>
#include <chrono>
#include <cinttypes>
#include <thread>

#define NCCL_MAX_PROXY_CONNECTIONS (NCCL_MAX_LOCAL_RANKS + 1)

enum {
  proxyRecv = 0,
  proxySend = 1
};
void* ncclProxyServiceUDS(void* _args);

// A Fabric's local peer numbers are never used as wire ranks. Pages are append-only;
// their socket, mapped memory and progress queue pointers survive later attachments.
constexpr int kProxyPeerPageSize = 64;
constexpr int kProxyMemPages = (MAXCHANNELS + NCCL_NET_P2P_PAGE_CHANNELS - 1) / NCCL_NET_P2P_PAGE_CHANNELS;
struct ncclProxyFabricPeer {
  ncclFabricEndpoint endpoint;
  ncclSocket sock;
  ncclProxyOps ops;
  void* sharedDevMems[kProxyMemPages];
  ncclProxyFabricPeer* nextActive;
  // Protected by setupMutex. Only registration-only clients may retire
  // before the whole slot. Progress queues and transport RPCs stay pinned.
  unsigned registrationUsers = 0;
  bool transportClient = false;
  int producerSlot = -1; // Assigned by the local service for incoming work.
};

struct ncclProxyFabricPage {
  int pageId;
  std::atomic<uint64_t> ready{0};
  ncclProxyFabricPeer peers[kProxyPeerPageSize];
  ncclProxyFabricPage* next;
};

struct ncclProxyFabric {
  std::mutex setupMutex;
  std::mutex rpcMutex;
  std::atomic<ncclProxyFabricPage*> pages{nullptr};
  std::atomic<ncclProxyFabricPeer*> active{nullptr};
  std::atomic<int> nProducers{0};

  ~ncclProxyFabric() {
    auto* page = pages.load();
    while (page) {
      auto* next = page->next;
      delete page;
      page = next;
    }
  }

  ncclProxyFabricPage* findPage(int pageId) {
    auto* page = pages.load(std::memory_order_acquire);
    while (page && page->pageId != pageId) page = page->next;
    return page;
  }

  ncclProxyFabricPeer* get(int index) {
    if (index < 0) return nullptr;
    auto* page = findPage(index / kProxyPeerPageSize);
    int offset = index % kProxyPeerPageSize;
    if (!page || !(page->ready.load(std::memory_order_acquire) & (1ULL << offset))) return nullptr;
    return &page->peers[offset];
  }
};

ncclResult_t ncclProxyRegisterFabricPeers(struct ncclComm* comm) {
  if (!comm->sharedRes->dynamicPeers) return ncclSuccess;
  auto* state = comm->proxyState;
  if (!state || !comm->peerIds || !comm->peerInfo) return ncclInternalError;
  if (!state->fabric) {
    NEW_NOTHROW(state->fabric, ncclProxyFabric);
    state->tpRank = comm->peerIds[comm->rank];
    state->dynamicPeers = true;
  }
  auto* fabric = state->fabric;
  std::lock_guard<std::mutex> lock(fabric->setupMutex);
  ncclProxyFabricPage* page = nullptr;
  for (int r = 0; r < comm->nRanks; ++r) {
    int id = comm->peerIds[r];
    if (id < 0) return ncclInternalError;
    int pageId = id / kProxyPeerPageSize;
    if (!page || page->pageId != pageId) page = fabric->findPage(pageId);
    if (!page) {
      NEW_NOTHROW(page, ncclProxyFabricPage);
      page->pageId = pageId;
      page->next = fabric->pages.load(std::memory_order_relaxed);
      fabric->pages.store(page, std::memory_order_release);
    }
    int offset = id % kProxyPeerPageSize;
    auto& client = page->peers[offset];
    const auto& endpoint = comm->peerInfo[r].fabricEndpoint;
    if (page->ready.load(std::memory_order_relaxed) & (1ULL << offset)) {
      if (client.endpoint.magic != endpoint.magic || client.endpoint.udsHash != endpoint.udsHash ||
          client.endpoint.udsRank != endpoint.udsRank) {
        WARN("Proxy endpoint changed for live Fabric peer %d", id);
        return ncclInvalidUsage;
      }
      continue;
    }
    client.endpoint = endpoint;
    NCCLCHECK(ncclSocketSetFd(NCCL_INVALID_SOCKET, &client.sock));
    page->ready.fetch_or(1ULL << offset, std::memory_order_release);
  }
  return ncclSuccess;
}

void** ncclProxySharedDevMem(struct ncclProxyState* state, int index, int channelId) {
  if (!state->dynamicPeers) return state->sharedDevMems + index;
  auto* peer = state->fabric->get(index);
  if (!peer || channelId < 0 || channelId >= MAXCHANNELS) return nullptr;
  return peer->sharedDevMems + channelId / NCCL_NET_P2P_PAGE_CHANNELS;
}

static ncclSocket* proxyPeerSocket(ncclProxyState* state, int index) {
  if (!state->dynamicPeers) return state->peerSocks ? state->peerSocks + index : nullptr;
  auto* peer = state->fabric->get(index);
  return peer ? &peer->sock : nullptr;
}

static bool NeedProxy(int type, int pattern, int root, struct ncclRing* ring, int nranks) {
  if (pattern == ncclPatternRing || pattern == ncclPatternRingTwice) return true;

  /* In chains, one rank does not need a proxy. Let's figure out which one it is */
  /* Which index in the reorganized rings should we compare root against */
  const int myrank = 0, nextrank = 1, prevrank = nranks - 1;
  int index = pattern == ncclPatternPipelineFrom ?
      /*                            no recv /  no send    if root = */
                /* bcast  */ (type == proxyRecv ? myrank : nextrank) :
                /* reduce */ (type == proxyRecv ? prevrank : myrank);
  int rank = ring->userRanks[index];
  return (root != rank);
}

#define PROXYARGS_ALLOCATE_SIZE NCCL_MAX_OPS
struct ncclProxyPool {
  struct ncclProxyPool* next;
  struct ncclProxyArgs elems[PROXYARGS_ALLOCATE_SIZE];
};

static void expectedProxyResponseFree(struct ncclProxyState* state) {
  struct ncclExpectedProxyResponse* elem = state->expectedResponses;
  struct ncclExpectedProxyResponse* prev = NULL;

  while (elem) {
    prev = elem;
    elem = elem->next;
    free(prev->respBuff);
    free(prev);
  }
}

static ncclResult_t expectedProxyResponseStore(struct ncclProxyState* state, void* opId, void* respBuff, int respSize,
                                               ncclResult_t res) {
  struct ncclExpectedProxyResponse* elem = state->expectedResponses;
  while (elem) {
    if (elem->opId == opId) {
      if (respSize != elem->respSize) {
        WARN("Mismatched response size for opId=%p: got %d, expected %d", opId, respSize, elem->respSize);
        return ncclInternalError;
      }

      if (elem->done) {
        WARN("Storing response for already completed opId=%p", opId);
        return ncclInternalError;
      }

      if (respSize > 0) {
        memcpy(elem->respBuff, respBuff, respSize);
        free(respBuff);
      }
      elem->done = true;
      elem->res = res;
      return ncclSuccess;
    }
    elem = elem->next;
  }

  WARN("Proxy response for opId=%p doesn't match any expected response", opId);
  return ncclInternalError;
}

static ncclResult_t expectedProxyResponseEnqueue(struct ncclProxyState* state, void* opId, int respSize) {
  struct ncclExpectedProxyResponse* ex;
  NCCLCHECK(ncclCalloc(&ex, 1));
  ex->opId = opId;

  // Pre-alloc response buffer
  ex->respBuff = malloc(respSize);
  ex->respSize = respSize;
  ex->res = ncclInternalError;
  ex->done = false;

  // Enqueue
  struct ncclExpectedProxyResponse* list = state->expectedResponses;
  if (list == NULL) {
    state->expectedResponses = ex;
    return ncclSuccess;
  }
  while (list->next) list = list->next;
  list->next = ex;
  return ncclSuccess;
}

static ncclResult_t expectedProxyResponseDequeue(struct ncclProxyState* state, void* opId, void* respBuff, int* found) {
  struct ncclExpectedProxyResponse* elem = state->expectedResponses;
  struct ncclExpectedProxyResponse* prev = NULL;
  *found = 0;
  while (elem) {
    if ((elem->opId == opId) && elem->done) {
      if (prev == NULL) {
        state->expectedResponses = elem->next;
      } else {
        prev->next = elem->next;
      }
      if (elem->respSize) memcpy(respBuff, elem->respBuff, elem->respSize);
      ncclResult_t res = elem->res;
      free(elem->respBuff);
      free(elem);
      *found = 1;
      return res;
    }
    prev = elem;
    elem = elem->next;
  }
  return ncclSuccess;
}

static ncclResult_t expectedProxyResponseRemove(struct ncclProxyState* state, void* opId) {
  struct ncclExpectedProxyResponse* elem = state->expectedResponses;
  struct ncclExpectedProxyResponse* prev = NULL;
  while (elem) {
    if (elem->opId == opId) {
      if (prev == NULL) {
        state->expectedResponses = elem->next;
      } else {
        prev->next = elem->next;
      }
      free(elem->respBuff);
      free(elem);
      return ncclSuccess;
    }
    prev = elem;
    elem = elem->next;
  }
  WARN("Couldn't find opId=%p", opId);
  return ncclInternalError;
}

static ncclResult_t asyncProxyOpEnqueue(struct ncclProxyLocalPeer* peer, ncclProxyAsyncOp* op) {
  ncclProxyAsyncOp* list = peer->asyncOps;
  if (list == NULL) {
    peer->asyncOps = op;
    return ncclSuccess;
  }
  while (list->next) list = list->next;
  list->next = op;
  return ncclSuccess;
}

static ncclResult_t asyncProxyOpDequeue(struct ncclProxyLocalPeer* peer, ncclProxyAsyncOp* op) {
  struct ncclProxyAsyncOp* elem = peer->asyncOps;
  struct ncclProxyAsyncOp* prev = NULL;
  while (elem) {
    if (elem->opId == op->opId) {
      if (prev == NULL) {
        peer->asyncOps = elem->next;
      } else {
        prev->next = elem->next;
      }

      if (elem->reqBuff) {
        free(elem->reqBuff);
      }
      if (elem->respBuff) {
        free(elem->respBuff);
      }
      free(elem);

      return ncclSuccess;
    }
    prev = elem;
    elem = elem->next;
  }
  if (op) {
    WARN("Attempting to dequeue nonexistent async opId=%p", op->opId);
  } else {
    WARN("Attempting to dequeue null operation");
  }
  return ncclInternalError;
}

static ncclResult_t allocateArgs(struct ncclProxyProgressState* state, struct ncclProxyArgs** argsptr) {
  struct ncclProxyArgs* elem;
  if (state->pool == NULL) {
    // Allocate a new pool of elements. Make sure we allocate the memory close
    // to the network thread
    struct ncclProxyPool* newPool;
    NCCLCHECK(ncclCalloc(&newPool, 1));

    struct ncclProxyArgs* newElems = newPool->elems;
    // Chain newly allocated elements
    for (int i = 0; i < PROXYARGS_ALLOCATE_SIZE; i++) {
      if (i + 1 < PROXYARGS_ALLOCATE_SIZE) newElems[i].next = newElems + i + 1;
    }
    // Add them all to the pool list
    state->pool = newElems;
    // Save the pool memory block for later resource release
    newPool->next = state->pools;
    state->pools = newPool;
  }
  elem = state->pool;
  state->pool = state->pool->next;
  elem->next = elem->nextPeer = NULL;
  *argsptr = elem;
  return ncclSuccess;
}

// #define DEBUG_PROXY 1
#ifdef DEBUG_PROXY
#define DEBUG_PROXY_PRINT printf
#else
#define DEBUG_PROXY_PRINT(...)
#endif

#define OP_INDEX(op) ((op) ? (op) - state->pools->elems : -1)
#define OP_SEEN 0x100000

ncclResult_t getOpIndex(struct ncclProxyArgs* op, struct ncclProxyProgressState* state, int* poolIndex, int* opIndex) {
  struct ncclProxyPool* pool = state->pools;
  int p = 0;
  while (pool) {
    uint64_t o = op - pool->elems;
    if (o < PROXYARGS_ALLOCATE_SIZE) {
      *opIndex = o;
      *poolIndex = p;
      return ncclSuccess;
    }
    pool = pool->next;
    p++;
  }
  WARN("Could not find pool of op %p", op);
  return ncclInternalError;
}

ncclResult_t printProxyOp(struct ncclProxyArgs* op, int poolIndex, int opIndex) {
  printf("[%d-%d|%ld| %s", poolIndex, opIndex, op->opCount,
         op->pattern == ncclPatternSend ? "Send" :
         op->pattern == ncclPatternRecv ? "Recv" :
                                          "Coll");
  for (int s = 0; s < op->nsubs; s++) {
    struct ncclProxySubArgs* sub = op->subs + s;
    if (op->state == ncclProxyOpProgress) {
      char status = ' ';
      if (op->pattern == ncclPatternRecv) {
        if (sub->posted < sub->nsteps && sub->posted < sub->done + NCCL_STEPS) status = 'I'; // Init
        else if (sub->received < sub->posted) status = 'R'; // Receiving
        else if (sub->received < sub->transmitted) status = 'R'; // Receiving
        else if (sub->transmitted < sub->received) status = 'F'; // Flushing
        else if (sub->done < sub->transmitted) status = 'G'; // Waiting on GPU
        else status = 'D'; // Done
      } else if (op->pattern == ncclPatternSend) {
        if (sub->posted < sub->nsteps && sub->posted < sub->done + NCCL_STEPS) status = 'I'; // Init
        else if (sub->transmitted < sub->posted) status = 'G'; // Waiting on GPU
        else if (sub->done < sub->transmitted) status = 'S'; // Sending
        else status = 'D'; // Done
      }
      printf(" %d%c/%d", sub->peer, status, sub->channelId);
    } else {
      printf(" %d/%d", sub->peer, sub->channelId);
    }
  }
  printf("]");
  return ncclSuccess;
}
ncclResult_t dumpProxyState(struct ncclProxyProgressState* state) {
  struct ncclProxyArgs* op = state->active;
  int poolIndex, opIndex;
  printf("ACTIVE OPS\n");
  while (op) {
    NCCLCHECK(getOpIndex(op, state, &poolIndex, &opIndex));
    if (op->state & OP_SEEN) {
      ATTN("List loop at element %d-%d", poolIndex, opIndex);
    }
    NCCLCHECK(printProxyOp(op, poolIndex, opIndex));
    op->state |= OP_SEEN;
    printf("\n");
    struct ncclProxyArgs* nextOp = op->nextPeer;
    while (nextOp) {
      NCCLCHECK(getOpIndex(nextOp, state, &poolIndex, &opIndex));
      if (nextOp->state & OP_SEEN) {
        ATTN("List loop at element %d-%d", poolIndex, opIndex);
      }
      printf("| `-> ");
      NCCLCHECK(printProxyOp(nextOp, poolIndex, opIndex));
      nextOp->state |= OP_SEEN;
      printf("\n");
      if (nextOp->next) {
        ATTN("Inactive op has next set!");
      }
      nextOp = nextOp->nextPeer;
    }
    if (op->nextPeer == NULL) printf("|\n");
    op = op->next;
    printf("v\n");
  }
  printf("[X]\n");

#if 0
  printf("FREE OPS\n");
  op = state->pool;
  while (op) {
    NCCLCHECK(getOpIndex(op, state, &poolIndex, &opIndex));
    if (op->state & OP_SEEN) {
      ATTN("List loop at element %d-%d", poolIndex, opIndex);
    }
    NCCLCHECK(printProxyOp(op, poolIndex, opIndex));
    op->state |= OP_SEEN;
    printf("->");
    op = op->next;
  }
  printf("[X]\n");
#else
  op = state->pool;
  while (op) {
    NCCLCHECK(getOpIndex(op, state, &poolIndex, &opIndex));
    if (op->state & OP_SEEN) {
      ATTN("List loop at element %d-%d", poolIndex, opIndex);
    }
    op->state |= OP_SEEN;
    op = op->next;
  }
#endif

  struct ncclProxyPool* pool = state->pools;
  poolIndex = 0;
  while (pool) {
    struct ncclProxyArgs* elem = pool->elems;
    for (int e = 0; e < PROXYARGS_ALLOCATE_SIZE; e++, elem++) {
      if ((elem->state & OP_SEEN) == 0) {
        printf("Elem %d-%d is not in any list:\n", poolIndex, e);
        NCCLCHECK(printProxyOp(elem, poolIndex, e));
        printf("\n");
      } else {
        elem->state -= OP_SEEN;
      }
    }
    pool = pool->next;
    poolIndex++;
  }
  return ncclSuccess;
}

static inline bool isProxyCommAborted(const struct ncclProxyOpsPool* pool, uint64_t commHash) {
  if (pool == NULL || commHash == 0) return false;
  uint32_t cnt = COMPILER_ATOMIC_LOAD(&pool->abortedCommCount, std::memory_order_acquire);
  if (cnt == 0) return false;
  uint32_t limit = cnt < NCCL_PROXY_ABORT_SLOTS ? cnt : NCCL_PROXY_ABORT_SLOTS;
  for (uint32_t i = 0; i < limit; i++) {
    uint64_t h = COMPILER_ATOMIC_LOAD(&pool->abortedCommHashes[i], std::memory_order_relaxed);
    if (h == commHash) return true;
  }
  return false;
}

static void markProxyPoolCommAborted(struct ncclProxyOpsPool* pool, uint64_t commHash) {
  if (pool == NULL || commHash == 0) return;
  std::lock_guard<std::mutex> lock(pool->mutex);
  uint32_t cnt = COMPILER_ATOMIC_LOAD(&pool->abortedCommCount, std::memory_order_relaxed);
  uint32_t limit = cnt < NCCL_PROXY_ABORT_SLOTS ? cnt : NCCL_PROXY_ABORT_SLOTS;
  for (uint32_t i = 0; i < limit; i++) {
    if (pool->abortedCommHashes[i] == commHash) return;
  }
  COMPILER_ATOMIC_STORE(&pool->abortedCommHashes[cnt % NCCL_PROXY_ABORT_SLOTS], commHash, std::memory_order_relaxed);
  COMPILER_ATOMIC_STORE(&pool->abortedCommCount, cnt + 1, std::memory_order_release);
}

static void recordAbortedCommInProxyPools(struct ncclProxyState* sharedProxyState, uint64_t commHash) {
  if (sharedProxyState == NULL || commHash == 0) return;
  markProxyPoolCommAborted(sharedProxyState->progressState.opsPool, commHash);
  if (sharedProxyState->dynamicPeers) {
    for (auto* peer = sharedProxyState->fabric->active.load(std::memory_order_acquire); peer; peer = peer->nextActive) {
      markProxyPoolCommAborted(peer->ops.pool, commHash);
    }
  } else if (sharedProxyState->proxyOps != NULL) {
    for (int i = 0; i < sharedProxyState->peerArraySize; i++) {
      markProxyPoolCommAborted(sharedProxyState->proxyOps[i].pool, commHash);
    }
  }
}

static ncclResult_t ncclProxyOpToArgs(struct ncclProxyOp* op, struct ncclProxyArgs* args, int subIndex,
                                      void* localProfilerContext) {
  struct ncclProxySubArgs* sub = args->subs + subIndex;
  if (subIndex >= NCCL_PROXY_MAX_SUBS) {
    WARN("Proxy append out of bounds");
    return ncclInternalError;
  }
  // memset(sub, 0, sizeof(struct ncclProxySubArgs));
  if (!subIndex) {
    args->bufferLease.record = nullptr;
    args->fifoWaiter.queue = nullptr;
    args->fifoSelected = nullptr;
    args->fifoMr = nullptr;
  }
  sub->connection = op->connection;
  sub->channelId = op->channelId;
  sub->nsteps = op->nsteps;
  sub->nbytes = op->nbytes;
  sub->chunkSize = op->chunkSize;
  sub->offset = 0;
  sub->loopSize = op->loopSize;
  sub->loopOffset = op->loopOffset;
  sub->isOneRPN = op->isOneRPN;
  sub->peer = op->peer;
  sub->reg = op->reg;
  sub->sendMhandle = op->sendMhandle;
  sub->recvMhandle = op->recvMhandle;
  sub->sendbuff = op->sendbuff;
  sub->recvbuff = op->recvbuff;
  sub->eActivationMask = op->eActivationMask;
  sub->taskEventHandle = op->taskEventHandle;
  sub->rank = op->rank;
  sub->pid = op->pid;
  // Use the connection's process identity to keep foreign profiler contexts local.
  sub->profilerContext = sub->connection->sameProcess ? op->profilerContext : localProfilerContext;
  sub->ringAlgo = op->ringAlgo;
  sub->workCounter = op->workCounter;
  args->nsubs = subIndex + 1;
  if (subIndex) {
    args->nChannels = std::min(args->nChannels, op->nChannels);
    args->nPeers = std::min(args->nPeers, op->nPeers);
    args->minPeers = std::min(args->minPeers, op->minPeers);
    if ((args->sliceSteps != op->sliceSteps) || (args->chunkSteps != op->chunkSteps) ||
        (args->protocol != op->protocol) || (args->dtype != op->dtype) || (args->redOp != op->redOp) ||
        (args->coll != op->coll)) {
      WARN("Proxy append mismatch");
      return ncclInternalError;
    }
    if (args->state != ncclProxyOpReady) {
      WARN("Proxy append on running operation");
      return ncclInternalError;
    }
    goto exit;
  }
  // memset(&args->progress, 0, sizeof(struct ncclProxyArgs)-offsetof(struct ncclProxyArgs, progress));
  args->done = 0;
  args->opCount = op->opCount;
  args->sliceSteps = op->sliceSteps;
  args->chunkSteps = op->chunkSteps;
  args->chunkSize = op->chunkSize;
  args->dtype = op->dtype;
  args->redOp = op->redOp;
  args->pattern = op->pattern;
  args->protocol = op->protocol;
  args->coll = op->coll;
  args->collAPI = op->collAPI;
  args->algorithm = op->algorithm;
  args->nChannels = op->nChannels;
  args->nPeers = op->nPeers;
  args->minPeers = op->minPeers;
  args->specifics = op->specifics;
  args->state = ncclProxyOpReady;
  args->progress = op->connection->tcomm->proxyProgress;
  args->proxyAppendPtr = op->connection->proxyAppendPtr;
  args->commHash = op->commHash;
  args->elasticStreamId = op->elasticStreamId;
  // Replay, eager, and nextPeer all pass here in submission order. Keep
  // per-connection append queues intact for independent drain and release.
  if (op->connection->fifoQueue && !op->reg && op->protocol == NCCL_PROTO_SIMPLE)
    op->connection->fifoQueue->append(&args->fifoWaiter);
exit:
  ncclProfilerStartProxyOpEvent(subIndex, args);
  return ncclSuccess;
}

static ncclResult_t ProxyAppend(struct ncclProxyState* proxyState, struct ncclProxyOp* op) {
  struct ncclProxyProgressState* state = &proxyState->progressState;
  struct ncclProxyConnection* connection = op->connection;
  int shared = connection->shared;
  struct ncclProxyArgs* args = *connection->proxyAppendPtr;

  if (args) {
    if (shared && args->opCount == op->opCount && args->commHash == op->commHash) {
      NCCLCHECK(ncclProxyOpToArgs(op, args, args->nsubs, proxyState->profilerContext));
      DEBUG_PROXY_PRINT("Insert (%d/%5ld/%5ld) as group with %5ld\n", shared, args->opCount, op->opCount,
                        OP_INDEX(args));
    } else {
      struct ncclProxyArgs* prevArgs = args;
      NCCLCHECK(allocateArgs(state, &args));
      NCCLCHECK(ncclProxyOpToArgs(op, args, 0, proxyState->profilerContext));
      prevArgs->nextPeer = args;
      DEBUG_PROXY_PRINT("Insert  %5ld (%d/%5ld/%5ld) as nextPeer of %5ld\n", OP_INDEX(args), shared, prevArgs->opCount,
                        args->opCount, OP_INDEX(prevArgs));
      *(args->proxyAppendPtr) = args;
    }
  } else {
    // Nothing running for that peer. Add to the list
    NCCLCHECK(allocateArgs(state, &args));
    NCCLCHECK(ncclProxyOpToArgs(op, args, 0, proxyState->profilerContext));
    if (state->active == NULL) {
      // Create the list
      DEBUG_PROXY_PRINT("Insert  %5ld (%d/%5ld) as first element\n", OP_INDEX(args), shared, args->opCount);
      state->active = args;
    } else {
      // Append element at the end of the list
      struct ncclProxyArgs* last = state->active;
      while (last->next) last = last->next;
      last->next = args;
      DEBUG_PROXY_PRINT("Insert  %5ld (%d/%5ld) as last element\n", OP_INDEX(args), shared, args->opCount);
    }
    *(args->proxyAppendPtr) = args;
  }
  return ncclSuccess;
}

ncclResult_t ncclProxyPost(struct ncclProxyOpsPool* pool, int nextOps, int nextOpsEnd) {
  std::lock_guard<std::mutex> lock(pool->mutex);
  if (pool->nextOps == -1) {
    pool->nextOps = nextOps;
    pool->cond.notify_one();
  } else {
    pool->ops[pool->nextOpsEnd].next = nextOps;
  }
  pool->nextOpsEnd = nextOpsEnd;
  return ncclSuccess;
}

static ncclResult_t ncclLocalOpAppend(struct ncclComm* comm, struct ncclProxyConnector* proxyConn,
                                      struct ncclProxyOp* proxyOp) {
  struct ncclProxyOps* proxyOps;
  int tpLocalRank;
  if (comm->proxyState->dynamicPeers) {
    auto* peer = comm->proxyState->fabric->get(proxyConn->tpLocalRank);
    tpLocalRank = proxyConn->producerSlot;
    if (!peer || !peer->ops.pool || tpLocalRank < 0 || tpLocalRank >= NCCL_MAX_LOCAL_RANKS) return ncclInternalError;
    proxyOps = &peer->ops;
  } else {
    if (!comm->proxyState->proxyOps) return ncclInternalError;
    proxyOps = comm->proxyState->proxyOps + proxyConn->tpLocalRank;
    tpLocalRank = comm->topParentLocalRanks[comm->localRank];
  }
  struct ncclProxyOpsPool* pool = proxyOps->pool;

  TIME_START(0);
  int opIndex = proxyOps->freeOp;
  struct ncclProxyOp* op;
  if (opIndex != -1) {
    op = pool->ops + opIndex;
    proxyOps->freeOp = op->next;
  } else {
    // Read the freeOps value and wait for a value different than -1. Once not -1, read the value with acquire and
    // reset -1
    int freeOp = -1;
    while (freeOp == -1) {
      freeOp = COMPILER_ATOMIC_EXCHANGE(&pool->freeOps[tpLocalRank], -1, std::memory_order_acquire);
      if (freeOp == -1) std::this_thread::yield();
    }
    opIndex = freeOp;
    op = pool->ops + opIndex;
    proxyOps->freeOp = op->next;
  }
  if (op->next != -1) COMPILER_PREFETCH(pool->ops + op->next); // Prefetch next free op
  memcpy(op, proxyOp, sizeof(struct ncclProxyOp));
  if (proxyOp->ringAlgo) proxyOp->ringAlgo->incRefCount();
  op->next = -1;
  op->connection = proxyConn->connection;
  op->commHash = comm->commHash != 0 ? comm->commHash : 1ULL;
  if (proxyOps->nextOps == -1) {
    proxyOps->nextOps = proxyOps->nextOpsEnd = opIndex;
  } else {
    pool->ops[proxyOps->nextOpsEnd].next = opIndex;
    proxyOps->nextOpsEnd = opIndex;
  }
  if (++proxyOps->count == MAX_OPS_PER_PEER) {
    // Post what we have so far to free some ops in the pool
    // Do not post last operations as we could have more coming with the same opCount, and posting
    // them in different batches would break proxyArgs aggregation with subs.
    uint64_t lastOpCount = pool->ops[proxyOps->nextOpsEnd].opCount;
    int lastOp = -1;
    int toSend = 0;
    int ops = 0;
    for (int op = proxyOps->nextOps; op != proxyOps->nextOpsEnd; op = pool->ops[op].next) {
      ops++;
      if (pool->ops[op].opCount != lastOpCount) {
        lastOp = op;
        toSend = ops;
      }
    }
    if (lastOp == -1) {
      WARN("Unable to post incomplete proxy op chain %d..%d (opCount %ld)", proxyOps->nextOps, proxyOps->nextOpsEnd,
           lastOpCount);
      return ncclInternalError;
    }
    // Cut chain at lastOp
    int nextOps = proxyOps->nextOps;
    proxyOps->nextOps = pool->ops[lastOp].next;
    pool->ops[lastOp].next = -1;
    NCCLCHECK(ncclProxyPost(proxyOps->pool, nextOps, lastOp));
    proxyOps->count -= toSend;
  }
  TIME_STOP(0);
  return ncclSuccess;
}

// Passed only by the planning traversal, never by a graph host callback.
struct ProxyInquiry {
  bool* needed;
  ncclKernelPlan* plan;
};

template<bool Planning>
static ncclResult_t SaveProxy(struct ncclComm* comm, struct ncclChannel* channel, int type, int peer,
                              struct ncclProxyOp* op, int connIndex, ProxyInquiry* justInquire) {
  if (peer < 0) return ncclSuccess;

  struct ncclChannelPeer* peerComm = channel->peers[peer];
  struct ncclConnector* connector = type == proxyRecv ? peerComm->recv + connIndex : peerComm->send + connIndex;
  if (connector->transportComm == NULL) {
    WARN("Rank %d has no transport for %s peer %d on channel %d/%d", comm->rank, type == proxyRecv ? "recv" : "send",
         peer, channel->id, connIndex);
    return ncclInternalError;
  }
  if (Planning && justInquire->plan &&
      !ncclBufferPlanBindEdge(comm, justInquire->plan, connector, op, peer, type == proxySend, connIndex))
    return ncclInternalError;
#ifdef NCCL_BUFFER_PLAN_TRACE
  // Inspect only the initial query. Direct GPU peers have no progress callback.
  if (Planning) ncclBufferPlanObserve(comm, connector, op, peer, type == proxySend, connIndex);
#endif
  if (connector->proxyConn.proxyProgress == NULL) return ncclSuccess;

  if (Planning) {
    *justInquire->needed = true;
  } else {
    op->peer = peer;
    NCCLCHECK(ncclLocalOpAppend(comm, &connector->proxyConn, op));
  }
  return ncclSuccess;
}

// Keep PAT proxy peers on the NVLS-dense rail across nodes.
static ncclResult_t getNvlsDenseLocalRank(struct ncclComm* comm, int* denseLocalRank) {
  *denseLocalRank = comm->localRanks == 1 ? 0 : comm->channels[0].nvls.headRank;
  return ncclSuccess;
}

static int nvlsDensePeer(struct ncclComm* comm, int node, int denseLocalRank) {
  int densePeer = node * comm->localRanks + denseLocalRank;
  return comm->denseToUserRank == nullptr ? densePeer : comm->denseToUserRank[densePeer];
}

// Specialize the two traversals so graph replay never checks the plan.
template<bool Planning>
static ncclResult_t walkProxyPeers(ncclComm* comm, ncclProxyOp* op, ProxyInquiry* justInquire) {
  struct ncclChannel* channel = &comm->channels[op->channelId];
  bool needProxy = false;
  switch (op->pattern) {
  case ncclPatternRing:
  case ncclPatternRingTwice:
  case ncclPatternPipelineFrom:
  case ncclPatternPipelineTo:
    {
      struct ncclRing* ring = &channel->ring;
      needProxy = NeedProxy(proxyRecv, op->pattern, op->root, ring, comm->nRanks);
      if (op->coll == ncclFuncAllGatherV && op->pattern == ncclPatternRing) {
        op->nsteps = op->specifics.bcast.recvSlices;
        if (op->nsteps == 0) needProxy = false;
      }
      if (needProxy) NCCLCHECK(SaveProxy<Planning>(comm, channel, proxyRecv, ring->prev, op, 0, justInquire));

      needProxy = NeedProxy(proxySend, op->pattern, op->root, ring, comm->nRanks);
      if (op->coll == ncclFuncAllGatherV && op->pattern == ncclPatternRing) {
        op->nsteps = op->specifics.bcast.sendSlices;
        if (op->nsteps == 0) needProxy = false;
      }
      if (needProxy) NCCLCHECK(SaveProxy<Planning>(comm, channel, proxySend, ring->next, op, 0, justInquire));
    }
    break;
  case ncclPatternTreeUp:
  case ncclPatternTreeDown:
  case ncclPatternTreeUpDown:
    {
      if (op->pattern != ncclPatternTreeDown) {
        // Tree up
        struct ncclTree* tree = &channel->tree;
        for (int i = 0; i < NCCL_MAX_TREE_ARITY; i++) {
          NCCLCHECK(SaveProxy<Planning>(comm, channel, proxyRecv, tree->down[i], op, 0, justInquire));
        }
        NCCLCHECK(SaveProxy<Planning>(comm, channel, proxySend, tree->up, op, 0, justInquire));
      }
      if (op->pattern != ncclPatternTreeUp) {
        // Tree down
        struct ncclTree* tree = &channel->tree;
        for (int i = 0; i < NCCL_MAX_TREE_ARITY; i++) {
          NCCLCHECK(SaveProxy<Planning>(comm, channel, proxySend, tree->down[i], op, 0, justInquire));
        }
        NCCLCHECK(SaveProxy<Planning>(comm, channel, proxyRecv, tree->up, op, 0, justInquire));
      }
    }
    break;
  case ncclPatternCollnetChain:
    {
      NCCLCHECK(SaveProxy<Planning>(comm, channel, proxySend, channel->collnetChain.up, op, 1, justInquire));
      NCCLCHECK(SaveProxy<Planning>(comm, channel, proxyRecv, channel->collnetChain.up, op, 0, justInquire));
    }
    break;
  case ncclPatternCollnetDirect:
    {
      NCCLCHECK(SaveProxy<Planning>(comm, channel, proxySend, channel->collnetDirect.out, op, 1, justInquire));
      NCCLCHECK(SaveProxy<Planning>(comm, channel, proxyRecv, channel->collnetDirect.out, op, 0, justInquire));
    }
    break;
  case ncclPatternNvls:
    {
      NCCLCHECK(SaveProxy<Planning>(comm, channel, proxySend, channel->nvls.out, op, 1, justInquire));
      NCCLCHECK(SaveProxy<Planning>(comm, channel, proxyRecv, channel->nvls.out, op, 0, justInquire));
    }
    break;
  case ncclPatternNvlsTree:
    {
      NCCLCHECK(SaveProxy<Planning>(comm, channel, proxyRecv, channel->nvls.treeDown[1], op, 0, justInquire));
      NCCLCHECK(SaveProxy<Planning>(comm, channel, proxyRecv, channel->nvls.treeDown[2], op, 0, justInquire));
      NCCLCHECK(SaveProxy<Planning>(comm, channel, proxySend, channel->nvls.treeUp, op, 0, justInquire));
      NCCLCHECK(SaveProxy<Planning>(comm, channel, proxySend, channel->nvls.treeDown[1], op, 0, justInquire));
      NCCLCHECK(SaveProxy<Planning>(comm, channel, proxySend, channel->nvls.treeDown[2], op, 0, justInquire));
      NCCLCHECK(SaveProxy<Planning>(comm, channel, proxyRecv, channel->nvls.treeUp, op, 0, justInquire));
    }
    break;
  case ncclPatternPatUp:
    {
      // Run full algorithm to count the number of steps for each peer.
      ncclResult_t result = ncclSuccess;
      const ssize_t size = op->nbytes / comm->nRanks;
      const int nodeId = comm->node, nNodes = comm->nNodes;
      const int maxParallelFactor = (comm->isOneRPN ? NCCL_PAT_NWORKERS : NCCL_PAT_MULTI_RPN_NWORKERS) / WARP_SIZE;
      int denseLocalRank;
      int *nstepsSend = NULL, *nstepsRecv = NULL;
      PatRSAlgorithm<char> algo(op->chunkSize, NCCL_STEPS, maxParallelFactor, 0, size, size, op->chunkSize, nodeId,
                                nNodes);
      struct ncclPatStep ps = {0};
      NCCLCHECKGOTO(getNvlsDenseLocalRank(comm, &denseLocalRank), result, exit_pat_up);
      NCCLCHECKGOTO(ncclCalloc(&nstepsSend, log2Up(nNodes)), result, exit_pat_up);
      NCCLCHECKGOTO(ncclCalloc(&nstepsRecv, log2Up(nNodes)), result, exit_pat_up);

      do {
        algo.getNextOp(&ps);
        if (ps.flags & PatSkipped) continue;
        if (ps.recvDim != -1 && ps.postRecv) nstepsRecv[ps.recvDim]++;
        if (ps.sendDim != -1 && ps.postSend) nstepsSend[ps.sendDim]++;
      } while (ps.last != 2);
      for (int i = 0; i < log2Up(nNodes); i++) {
        if (nstepsSend[i]) {
          int sendNode = (nodeId + (1 << i)) % nNodes;
          int sendPeer = nvlsDensePeer(comm, sendNode, denseLocalRank);
          op->nsteps = nstepsSend[i];
          NCCLCHECKGOTO(SaveProxy<Planning>(comm, channel, proxySend, sendPeer, op, 0, justInquire), result, exit_pat_up);
        }
        if (nstepsRecv[i]) {
          int recvNode = (nodeId - (1 << i) + nNodes) % nNodes;
          int recvPeer = nvlsDensePeer(comm, recvNode, denseLocalRank);
          op->nsteps = nstepsRecv[i];
          NCCLCHECKGOTO(SaveProxy<Planning>(comm, channel, proxyRecv, recvPeer, op, 0, justInquire), result, exit_pat_up);
        }
      }
    exit_pat_up:
      free(nstepsSend);
      free(nstepsRecv);
      NCCLCHECK(result);
    }
    break;
  case ncclPatternPatDown:
    {
      // Run full algorithm to count the number of steps for each peer.
      ncclResult_t result = ncclSuccess;
      const ssize_t size = op->nbytes / comm->nRanks;
      const int nodeId = comm->node, nNodes = comm->nNodes;
      const int maxParallelFactor = (comm->isOneRPN ? NCCL_PAT_NWORKERS : NCCL_PAT_MULTI_RPN_NWORKERS) / WARP_SIZE;
      int denseLocalRank;
      int *nstepsSend = NULL, *nstepsRecv = NULL;
      PatAGAlgorithm<char> algo(op->chunkSize, NCCL_STEPS, maxParallelFactor, 0, size, size, op->chunkSize, nodeId,
                                nNodes);
      struct ncclPatStep ps = {0};
      NCCLCHECKGOTO(getNvlsDenseLocalRank(comm, &denseLocalRank), result, exit_pat_down);
      NCCLCHECKGOTO(ncclCalloc(&nstepsSend, log2Up(nNodes)), result, exit_pat_down);
      NCCLCHECKGOTO(ncclCalloc(&nstepsRecv, log2Up(nNodes)), result, exit_pat_down);

      do {
        algo.getNextOp(&ps);
        if (ps.flags & PatSkipped) continue;
        if (ps.recvDim != -1 && ps.postRecv) nstepsRecv[ps.recvDim]++;
        if (ps.sendDim != -1 && ps.postSend) nstepsSend[ps.sendDim]++;
      } while (ps.last != 2);
      for (int i = 0; i < log2Up(nNodes); i++) {
        if (nstepsSend[i]) {
          int sendNode = (nodeId - (1 << i) + nNodes) % nNodes;
          int sendPeer = nvlsDensePeer(comm, sendNode, denseLocalRank);
          op->nsteps = nstepsSend[i];
          NCCLCHECKGOTO(SaveProxy<Planning>(comm, channel, proxySend, sendPeer, op, 0, justInquire), result, exit_pat_down);
        }
        if (nstepsRecv[i]) {
          int recvNode = (nodeId + (1 << i)) % nNodes;
          int recvPeer = nvlsDensePeer(comm, recvNode, denseLocalRank);
          op->nsteps = nstepsRecv[i];
          NCCLCHECKGOTO(SaveProxy<Planning>(comm, channel, proxyRecv, recvPeer, op, 0, justInquire), result, exit_pat_down);
        }
      }
    exit_pat_down:
      free(nstepsSend);
      free(nstepsRecv);
      NCCLCHECK(result);
    }
    break;
  case ncclPatternSend:
  case ncclPatternRecv:
    {
      if (op->root == comm->rank) return ncclSuccess;
      NCCLCHECK(SaveProxy<Planning>(comm, channel, op->pattern == ncclPatternSend ? proxySend : proxyRecv, op->root, op, 1,
                          justInquire));
    }
    break;
  }
  return ncclSuccess;
}

ncclResult_t ncclProxySaveOp(ncclComm* comm, ncclProxyOp* op, bool* needed, ncclKernelPlan* plan) {
  if (!needed) return walkProxyPeers<false>(comm, op, nullptr);
  *needed = false;
  ProxyInquiry query{needed, plan};
  return walkProxyPeers<true>(comm, op, &query);
}

static ncclResult_t removeOp(struct ncclProxyProgressState* state, struct ncclProxyArgs** opPtr,
                             struct ncclProxyArgs** prevOpPtr) {
  struct ncclProxyArgs* freeOp = *opPtr;
  // Normal completion has already retired the lease. On errors or abort
  // never lend storage with an unconfirmed DMA or GPU reader to another op.
  if (freeOp->fifoWaiter.queue) freeOp->fifoWaiter.queue->remove(&freeOp->fifoWaiter);
  struct ncclProxyArgs* next = freeOp->next;
  DEBUG_PROXY_PRINT("Remove %ld -> %ld -> %ld\n", OP_INDEX(*prevOpPtr), OP_INDEX(freeOp), OP_INDEX(next));
  *opPtr = next;
  if (freeOp->nextPeer) {
    // replace op by nextPeer
    struct ncclProxyArgs* nextPeer = freeOp->nextPeer;
    if (*prevOpPtr) {
      (*prevOpPtr)->next = nextPeer;
    } else {
      state->active = nextPeer;
    }
    nextPeer->next = next;
    *(prevOpPtr) = nextPeer;
  } else {
    *(freeOp->proxyAppendPtr) = NULL;
    if (*prevOpPtr) {
      (*prevOpPtr)->next = next;
    } else {
      state->active = next;
    }
  }
  freeOp->next = state->pool;
  state->pool = freeOp;
  DEBUG_PROXY_PRINT("Removed %5ld (%5ld) : ", OP_INDEX(freeOp), OP_INDEX(*freeOp->proxyAppendPtr));
#ifdef DEBUG_PROXY
  NCCLCHECK(dumpProxyState(state));
#endif
  return ncclSuccess;
}

static ncclResult_t progressOps(struct ncclProxyState* proxyState, struct ncclProxyProgressState* state,
                                struct ncclProxyArgs* opStart, int* idle) {
  struct ncclProxyArgs* prevOp = NULL;
  struct ncclProxyArgs* op = opStart;
  ncclResult_t status = ncclSuccess;
  while (op) {
    if (op->state == ncclProxyOpNone) return ncclInternalError;
    if (isProxyCommAborted(state->opsPool, op->commHash)) {
      for (int s = 0; s < op->nsubs; s++) {
        if (op->subs[s].ringAlgo && op->subs[s].ringAlgo->decRefCount() == 0) delete op->subs[s].ringAlgo;
        op->subs[s].ringAlgo = NULL;
      }
      NCCLCHECK(removeOp(state, &op, &prevOp));
      continue;
    }
    TIME_START(0);
    TIME_START(1);
    ncclResult_t ret = op->progress(proxyState, op);
    if (op->idle) {
      TIME_STOP(1);
      TIME_CANCEL(0);
    } else {
      TIME_CANCEL(1);
      TIME_STOP(0);
    }
    *idle &= op->idle;
    if (op->state == ncclProxyOpNone || ret != ncclSuccess) {
      // track first error that occured
      if (ret != ncclSuccess && status == ncclSuccess) status = ret;
      TIME_START(2);
      NCCLCHECK(removeOp(state, &op, &prevOp));
      TIME_STOP(2);
    } else {
      prevOp = op;
      op = op->next;
    }
  }
  return status;
}

NCCL_PARAM(ProxyAppendBatchSize, "PROXY_APPEND_BATCH_SIZE", 16);

static ncclResult_t ncclProxyGetPostedOps(struct ncclProxyState* proxyState, int* added) {
  struct ncclProxyProgressState* state = &proxyState->progressState;
  if (state->opsPool == NULL) return ncclInternalError;
  struct ncclProxyOpsPool* pool = state->opsPool;
  struct ncclProfilerEventRef eHandle = {};

  if (state->nextOps != -1) goto process_nextops;

  // If we have ops to progress, no need to block waiting for something to arrive or even wait for the lock
  // to be available. Exit, continue progress, and come back later.
  {
    std::unique_lock<std::mutex> lock(pool->mutex, std::defer_lock);
    if (state->active != NULL && (pool->nextOps == -1 || !lock.try_lock())) return ncclSuccess;

    if (state->active == NULL) {
      lock.lock();
      if (pool->nextOps == -1 && state->control.load(std::memory_order_acquire) == proxyCtrlRun) {
        ncclProfilerStartProxyCtrlEvent(proxyState->profilerContext, &eHandle);
        ncclProfilerRecordProxyCtrlEventState(&eHandle, 0, ncclProfilerProxyCtrlSleep);
        pool->cond.wait(lock, [&]() {
          return pool->nextOps != -1 || state->control.load(std::memory_order_acquire) != proxyCtrlRun;
        });
        ncclProfilerRecordProxyCtrlEventState(&eHandle, 0, ncclProfilerProxyCtrlWakeup);
        ncclProfilerStopProxyCtrlEvent(&eHandle);
      }
    }
    state->nextOps = pool->nextOps;
    pool->nextOps = pool->nextOpsEnd = -1;
  }

process_nextops:
  ncclProfilerStartProxyCtrlEvent(proxyState->profilerContext, &eHandle);
  ncclProfilerRecordProxyCtrlEventState(&eHandle, 0, ncclProfilerProxyCtrlAppend);
  TIME_START(2);
  int freeOp[NCCL_MAX_PROXY_CONNECTIONS];
  int freeOpEnd[NCCL_MAX_PROXY_CONNECTIONS];
  int producers = proxyState->dynamicPeers ? proxyState->fabric->nProducers.load(std::memory_order_acquire)
                                          : proxyState->tpLocalnRanks;
  for (int i = 0; i < producers; i++) freeOp[i] = -1;

  uint64_t lastOpCount = 0;
  int lastPeer = -1;
  int count = 0;
  for (int opIndex = state->nextOps; opIndex != -1;) {
    struct ncclProxyOp* peerOp = pool->ops + opIndex;
    int peer = opIndex / MAX_OPS_PER_PEER;
    if ((lastOpCount && peerOp->opCount != lastOpCount) || ((lastPeer != -1) && peer != lastPeer)) count++;
    if (count == ncclParamProxyAppendBatchSize() + 1) break;
    lastOpCount = peerOp->opCount;
    lastPeer = peer;
    if (peerOp->connection == NULL) return ncclInternalError;
    if (peerOp->next != -1) COMPILER_PREFETCH(pool->ops + peerOp->next);
    if (isProxyCommAborted(pool, peerOp->commHash)) {
      if (peerOp->ringAlgo && peerOp->ringAlgo->decRefCount() == 0) delete peerOp->ringAlgo;
      peerOp->ringAlgo = NULL;
    } else {
      NCCLCHECK(ProxyAppend(proxyState, peerOp));
      (*added)++;
    }
    int lastOpIndex = opIndex;
    opIndex = peerOp->next;
    // Return op to peer pool
    if (freeOp[peer] == -1) {
      freeOpEnd[peer] = lastOpIndex;
    } else {
      peerOp->next = freeOp[peer];
    }
    freeOp[peer] = lastOpIndex;
    state->nextOps = opIndex;
  }

  for (int i = 0; i < producers; i++) {
    if (freeOp[i] == -1) continue;
    int oldFree = -1, newFree = freeOp[i];
    // prepend the ops freeOp[i]-freeOpEnd[i] in front of the pool->freeOps[i] op
    oldFree = COMPILER_ATOMIC_LOAD(&pool->freeOps[i], std::memory_order_acquire);
    do {
      // Coverity gets confused by the complex code structure here.  The previous "for" loop ensures that
      // freeOpEnd[i] is initialized so long as freeOp[i] is initialized (is not -1).  In the current loop we filter
      // out uninitialized freeOp[i], hence ensuring that freeOpEnd[i] is also initialized.
      // coverity[uninit_use:FALSE]
      pool->ops[freeOpEnd[i]].next = oldFree;
    } while (!COMPILER_ATOMIC_COMPARE_EXCHANGE(&pool->freeOps[i], &oldFree, newFree,
                                               /*success=*/std::memory_order_release,
                                               /*failure=*/std::memory_order_acquire));
  }
  ncclProfilerRecordProxyCtrlEventState(&eHandle, *added, ncclProfilerProxyCtrlAppendEnd);
  ncclProfilerStopProxyCtrlEvent(&eHandle);
  TIME_STOP(2);
  return ncclSuccess;
}

#include <signal.h>
static ncclProxyProgressState* ncclLastProxyState;
void ncclDumpProxyState(int signal) {
  dumpProxyState(ncclLastProxyState);
}

// Set to SIGUSR1 or SIGUSR2 to help debug proxy state during hangs
NCCL_PARAM(ProxyDumpSignal, "PROXY_DUMP_SIGNAL", -1);
NCCL_PARAM(ProgressAppendOpFreq, "PROGRESS_APPENDOP_FREQ", 8);

static ncclAffinity proxyCpuset;
static std::once_flag proxyCpusetOnceFlag;
void proxyCpusetOnceFunc() {
  const char* setEnv = ncclGetEnv("NCCL_PROXY_CPUSET");
  if (setEnv) {
    ncclResult_t res = ncclStrListToCpuset(setEnv, &proxyCpuset);
    if (res != ncclSuccess) {
      INFO(NCCL_ENV, "failed to decode NCCL_PROXY_CPUSET=%s. Ignoring", setEnv);
      goto fail;
    }
    // debug info
    char msg[1024] = {0};
    ncclAffinity currSet;
    ncclOsGetAffinity(&currSet);
    (void)ncclCpusetToStrList(&currSet, msg, sizeof(msg));
    snprintf(msg + strlen(msg), sizeof(msg) - strlen(msg), " changed to ");
    (void)ncclCpusetToStrList(&proxyCpuset, msg + strlen(msg), sizeof(msg) - strlen(msg));
    INFO(NCCL_ENV, "NCCL_PROXY_CPUSET = %s: %s", setEnv, msg);
    return;
  }
  // if we arrive here we have either no env or we have failed to decode it
fail:
  ncclOsCpuZero(proxyCpuset);
  return;
}

// Only the progress thread can inspect proxyAppend and its private pending list.
// The service excludes shared append slots and the caller has stopped submitting
// work on this connection. Other connections can keep making progress.
static void proxyProgressDrain(ncclProxyProgressState* state) {
  auto* connection = state->drainConnection;
  if (connection->proxyAppend) return;
  auto* pool = state->opsPool;
  for (int i = state->nextOps; i != -1; i = pool->ops[i].next) {
    if (pool->ops[i].connection == connection) return;
  }
  std::lock_guard<std::mutex> lock(pool->mutex);
  if (state->control.load(std::memory_order_relaxed) == proxyCtrlStop) return;
  for (int i = pool->nextOps; i != -1; i = pool->ops[i].next) {
    if (pool->ops[i].connection == connection) return;
  }
  state->drainConnection = nullptr;
  state->control.store(proxyCtrlRun, std::memory_order_release);
}

void* ncclProxyProgress(void* proxyState_) {
  struct ncclProxyState* proxyState = (struct ncclProxyState*)proxyState_;
  // This thread is created by proxyService, therefore setting the affinity is not needed.
  INFO(NCCL_INIT, "[Proxy Progress] Device %d CPU core %d", proxyState->cudaDev, ncclOsGetCpu());
  if (!CUDASUCCESS(cudaSetDevice(proxyState->cudaDev))) {
    ATTN("[Proxy Progress] Failed to set CUDA device %d", proxyState->cudaDev);
  }

  struct ncclProxyProgressState* state = &proxyState->progressState;
  state->nextOps = -1;
  const int sig = ncclParamProxyDumpSignal();
  if (sig != -1) signal(sig, ncclDumpProxyState);
  ncclLastProxyState = state;
  char threadName[NCCL_THREAD_NAMELEN];
  snprintf(threadName, NCCL_THREAD_NAMELEN, "NCCL Progress%2d", proxyState->cudaDev);
  nvtxNameOsThreadA(ncclOsGetTid(), threadName);

#if defined(NCCL_NET_RECV_TRACE) && defined(NCCL_OS_LINUX)
  ncclNetRecvTrace recvTrace;
#endif
  int lastIdle = 0;
  /* Too frequent call of ncclProxyGetPostedOps() will result in perf regression for small message
   * communication. proxyOpAppendCounter is a counter that helps us decide if we need to append proxy ops.
   * After each progress, proxyOpAppendCounter will increase by 1 and compare with environment variable
   * ncclParamProgressAppendOpFreq(). If they are equal, we will append proxy ops. This will decrease the
   * frequency of calling ncclProxyGetPostedOps() and reduce the perf impact. */
  int proxyOpAppendCounter = 0;
  do {
    int idle = 1;
    ncclResult_t ret = progressOps(proxyState, state, state->active, &idle);
    if (ret != ncclSuccess) {
      COMPILER_ATOMIC_STORE(&proxyState->asyncResult, ret, std::memory_order_release);
      INFO_LOC(NCCL_ALL, "-> %d [Progress Thread]", ret);
      break;
    }
    if ((lastIdle == 0 && idle == 1) || (lastIdle == 1 && idle == 0)) {
      struct ncclProfilerEventRef eHandle = {};
      ncclProfilerStartProxyCtrlEvent(proxyState->profilerContext, &eHandle);
      if (lastIdle == 0 && idle == 1) ncclProfilerRecordProxyCtrlEventState(&eHandle, 0, ncclProfilerProxyCtrlIdle);
      if (lastIdle == 1 && idle == 0) ncclProfilerRecordProxyCtrlEventState(&eHandle, 0, ncclProfilerProxyCtrlActive);
      ncclProfilerStopProxyCtrlEvent(&eHandle);
    }
    if (idle || !state->active || (++proxyOpAppendCounter == ncclParamProgressAppendOpFreq())) {
      int added = 0;
      proxyOpAppendCounter = 0;
      TIME_START(3);
      ret = ncclProxyGetPostedOps(proxyState, &added);
      if (added) TIME_STOP(3);
      else TIME_CANCEL(3);
      if (ret != ncclSuccess) {
        COMPILER_ATOMIC_STORE(&proxyState->asyncResult, ret, std::memory_order_release);
        INFO_LOC(NCCL_ALL, "-> %d [Progress Thread]", ret);
      }
      if (added == 0) {
        std::this_thread::yield(); // No request progressed. Let others run.
      }
    }
    lastIdle = idle;
    auto control = state->control.load(std::memory_order_acquire);
    if (control != proxyCtrlRun) {
      if (control == proxyCtrlDrain) proxyProgressDrain(state);
      else if (!state->active) break;
    }
  } while (COMPILER_ATOMIC_LOAD(proxyState->abortFlag, std::memory_order_acquire) == 0);
  return NULL;
}

static ncclResult_t proxyPostPending(ncclProxyOps* ops) {
  if (ops->pool && ops->nextOps != -1) {
    NCCLCHECK(ncclProxyPost(ops->pool, ops->nextOps, ops->nextOpsEnd));
    ops->nextOps = ops->nextOpsEnd = -1;
    ops->count = 0;
  }
  return ncclSuccess;
}

ncclResult_t ncclProxyStart(struct ncclComm* comm) {
  auto* state = comm->proxyState;
  TIME_START(1);
  if (state->dynamicPeers) {
    // Only visit attached progress queues, not every peer ever seen on the device.
    for (auto* peer = state->fabric->active.load(std::memory_order_acquire); peer; peer = peer->nextActive) {
      NCCLCHECK(proxyPostPending(&peer->ops));
    }
  } else if (state->proxyOps) {
    for (int i = 0; i < state->peerArraySize; ++i) NCCLCHECK(proxyPostPending(state->proxyOps + i));
  }
  TIME_STOP(1);
  return ncclSuccess;
}

static ncclResult_t ncclProxyProgressCreate(struct ncclProxyState* proxyState) {
  struct ncclProxyProgressState* state = &proxyState->progressState;
  if (!state->thread.joinable()) {
    state->thread = std::thread(ncclProxyProgress, proxyState);
    ncclSetThreadName(state->thread, "NCCL Progress%2d", proxyState->tpLocalnRanks);
  }
  return ncclSuccess;
}

ncclResult_t ncclProxyProgressDestroy(struct ncclProxyState* proxyState) {
  struct ncclProxyProgressState* state = &proxyState->progressState;

  // Request the proxy to stop and then wake it
  if (state->opsPool) {
    {
      std::lock_guard<std::mutex> lock(state->opsPool->mutex);
      state->control.store(proxyCtrlStop, std::memory_order_release);
#if defined(NCCL_OS_LINUX)
      state->opsPool->cond.notify_one();
#elif defined(NCCL_OS_WINDOWS)
      state->opsPool->cond.notify_one();
#endif
    }
    state->thread.join();
  }

  // Free off any memory allocated for the proxy arg pools
  while (state->pools != NULL) {
    struct ncclProxyPool* next = state->pools->next;
    free(state->pools);
    state->pools = next;
  }

  TIME_PRINT("Proxy");
  return ncclSuccess;
}

#define NCCL_PROXY_CONN_POOL_SIZE_POW2 7
#define NCCL_PROXY_CONN_POOL_SIZE (1 << (NCCL_PROXY_CONN_POOL_SIZE_POW2))
#define NCCL_PROXY_CONN_POOL_MASK ((NCCL_PROXY_CONN_POOL_SIZE) - 1)
struct ncclProxyConnectionPool {
  struct ncclProxyConnection** pools;
  int banks;
  int offset;
};

static ncclResult_t ncclProxyNewConnection(struct ncclProxyConnectionPool* pool, int* id) {
  if (pool->offset == NCCL_PROXY_CONN_POOL_SIZE) {
    NCCLCHECK(ncclRealloc(&pool->pools, pool->banks, pool->banks + 1));
    NCCLCHECK(ncclCalloc(pool->pools + pool->banks, NCCL_PROXY_CONN_POOL_SIZE));
    pool->banks++;
    pool->offset = 0;
  }
  *id = ((pool->banks - 1) << NCCL_PROXY_CONN_POOL_SIZE_POW2) + pool->offset;
  pool->offset++;
  return ncclSuccess;
}

static ncclResult_t ncclProxyGetConnection(struct ncclProxyConnectionPool* pool, int id,
                                           struct ncclProxyConnection** conn) {
  int bank = id >> NCCL_PROXY_CONN_POOL_SIZE_POW2;
  int offset = id & NCCL_PROXY_CONN_POOL_MASK;
  if ((pool->pools == NULL) || (bank > pool->banks) || (pool->pools[bank] == NULL)) return ncclInternalError;
  *conn = pool->pools[bank] + offset;
  return ncclSuccess;
}

static ncclResult_t ncclProxyValidateConnection(struct ncclProxyConnectionPool* pool, struct ncclProxyConnection* conn,
                                                uint64_t peerId) {
  for (int b = 0; b < pool->banks; b++) {
    struct ncclProxyConnection* base = pool->pools[b];
    if (base == NULL) continue;
    int slots = (b == pool->banks - 1) ? pool->offset : NCCL_PROXY_CONN_POOL_SIZE;
    uintptr_t connAddr = (uintptr_t)conn;
    uintptr_t startAddr = (uintptr_t)base;
    uintptr_t endAddr = (uintptr_t)(base + slots);
    if (connAddr >= startAddr && connAddr < endAddr) {
      if ((connAddr - startAddr) % sizeof(struct ncclProxyConnection) != 0) {
        WARN("Corrupted proxy connection address %p: wrong alignment", conn);
        return ncclInvalidArgument;
      }
      // Connection exists, so we can now look into it. Check peer id.
      if (conn->peerId != peerId) {
        WARN("Invalid proxy connection peer: %" PRIu64 " != %" PRIu64, conn->peerId, peerId);
        return ncclInvalidArgument;
      }
      return ncclSuccess;
    }
  }
  WARN("Invalid proxy connection address %p: not found", conn);
  return ncclInvalidArgument;
}

static ncclResult_t proxyFree(struct ncclProxyConnection* connection, struct ncclProxyState* proxyState) {
  if (connection->send) {
    if (ncclTransports[connection->transport]->send.proxyFree) {
      NCCLCHECK(ncclTransports[connection->transport]->send.proxyFree(connection, proxyState));
    }
  } else {
    if (ncclTransports[connection->transport]->recv.proxyFree) {
      NCCLCHECK(ncclTransports[connection->transport]->recv.proxyFree(connection, proxyState));
    }
  }
  return ncclSuccess;
}

static ncclResult_t ncclProxyFreeConnections(struct ncclProxyConnectionPool* pool, struct ncclProxyState* proxyState) {
  ncclResult_t result = ncclSuccess;
  for (int b = 0; b < pool->banks; b++) {
    int max = b == pool->banks - 1 ? pool->offset : NCCL_PROXY_CONN_POOL_SIZE;
    for (int i = 0; i < max; i++) {
      ncclProxyConnection* connection = pool->pools[b] + i;
      if (connection->state != connUninitialized) {
        NCCLCHECKIGNORE(proxyFree(connection, proxyState), result);
      }
    }
    free(pool->pools[b]);
  }
  free(pool->pools);
  return result;
}

#include "transport.h"

struct ncclProxyInitReq {
  int transport;
  int send;
  int tpLocalRank;
  int tpRank;
  int sameProcess;
  uint64_t udsHash; // Sender's service identity when the registry is dynamic
};

struct ncclProxyInitResp {
  ncclProxyConnection* connection;
  int producerSlot;
  char devShmPath[16]; // shared memory suffix - May or may not be set
};

ncclResult_t ncclProxyConnect(struct ncclComm* comm, int transport, int send, int proxyRank,
                              struct ncclProxyConnector* proxyConn) {
  struct ncclSocket* sock;
  int ready;
  struct ncclProxyState* sharedProxyState = comm->proxyState;
  if (proxyRank < 0 || proxyRank >= comm->nRanks) {
    WARN("ncclProxyConnect: proxyRank %d out of bounds [0, %d)", proxyRank, comm->nRanks);
    return ncclInternalError;
  }
  const bool dynamic = sharedProxyState->dynamicPeers;
  int tpProxyRank = dynamic ? comm->peerIds[proxyRank] : comm->topParentRanks[proxyRank];
  if (!dynamic && (tpProxyRank < 0 || tpProxyRank >= comm->sharedRes->tpNRanks)) {
    WARN("ncclProxyConnect: tpRank %d out of bounds [0, %d) for rank %d", tpProxyRank, comm->sharedRes->tpNRanks,
         proxyRank);
    return ncclInternalError;
  }

  proxyConn->sameProcess = ((comm->peerInfo[proxyRank].hostHash == comm->peerInfo[comm->rank].hostHash) &&
                            (comm->peerInfo[proxyRank].pidHash == comm->peerInfo[comm->rank].pidHash)) ?
                             1 :
                             0;
  // Keep one client socket per local peer ID, independent of communicator rank.
  proxyConn->connection = NULL;
  proxyConn->tpRank = tpProxyRank;
  proxyConn->rank = proxyRank;
  std::unique_lock<std::mutex> setupLock;
  ncclProxyFabricPeer* client = nullptr;
  if (dynamic) {
    setupLock = std::unique_lock<std::mutex>(sharedProxyState->fabric->setupMutex);
    client = sharedProxyState->fabric->get(tpProxyRank);
    if (!client) return ncclInternalError;
  } else if (sharedProxyState->peerSocks == NULL) {
    int peerArraySize = comm->sharedRes->tpNRanks;
    sharedProxyState->peerArraySize = peerArraySize;
    NCCLCHECK(ncclCalloc(&sharedProxyState->peerSocks, peerArraySize));
    NCCLCHECK(ncclCalloc(&sharedProxyState->proxyOps, peerArraySize));
    NCCLCHECK(ncclCalloc(&sharedProxyState->sharedDevMems, peerArraySize));
    for (int i = 0; i < peerArraySize; ++i) {
      NCCLCHECK(ncclSocketSetFd(-1, &sharedProxyState->peerSocks[i]));
    }
  }

  int peerIndex = proxyConn->tpRank;
  if (!dynamic && (peerIndex < 0 || peerIndex >= sharedProxyState->peerArraySize)) {
    WARN("ncclProxyConnect: peerIndex %d out of bounds [0, %d) for rank %d tpRank %d", peerIndex,
         sharedProxyState->peerArraySize, proxyRank, proxyConn->tpRank);
    return ncclInternalError;
  }
  proxyConn->tpLocalRank = peerIndex;
  sock = dynamic ? &client->sock : sharedProxyState->peerSocks + peerIndex;
  NCCLCHECK(ncclSocketReady(sock, &ready));
  if (!ready) {
    const auto* addr = dynamic ? &client->endpoint.addr : sharedProxyState->peerAddresses + peerIndex;
    uint64_t magic = dynamic ? client->endpoint.magic : comm->sharedRes->magic;
    NCCLCHECK(ncclSocketInit(sock, addr, magic, ncclSocketTypeProxy, comm->abortFlag));
    NCCLCHECK(ncclSocketConnect(sock));
    sock->abortFlag = &sharedProxyState->serviceAbortFlag;
  }

  struct ncclProxyInitReq req = {0};
  req.transport = transport;
  req.send = send;
  if (dynamic) {
    const auto& self = comm->peerInfo[comm->rank].fabricEndpoint;
    req.tpRank = self.udsRank;
    req.udsHash = self.udsHash;
  } else {
    req.tpLocalRank = comm->topParentLocalRanks[comm->localRank];
    req.tpRank = comm->topParentRanks[comm->rank];
  }
  req.sameProcess = proxyConn->sameProcess;

  struct ncclProxyInitResp resp = {0};
  // This usually sends proxyConn->connection to identify which connection this is.
  // However, this is part of the response and therefore is ignored
  NCCLCHECK(ncclProxyCallBlocking(comm, proxyConn, ncclProxyMsgInit, &req, sizeof(req), &resp, sizeof(resp)));
  proxyConn->connection = resp.connection;
  proxyConn->producerSlot = resp.producerSlot;

  // If we need proxy progress, map progress ops
  struct ncclTransportComm* tcomm = send ? &ncclTransports[transport]->send : &ncclTransports[transport]->recv;
  if (tcomm->proxyProgress) {
#if defined(NCCL_OS_LINUX)
    char poolPath[sizeof("/dev/shm/nccl-XXXXXX")];
    snprintf(poolPath, sizeof(poolPath), "/dev/shm/nccl-%.6s", resp.devShmPath);
#elif defined(NCCL_OS_WINDOWS)
    char poolPath[64];
    snprintf(poolPath, sizeof(poolPath), "Local\\nccl-shm-%s", resp.devShmPath);
#endif
    if (resp.producerSlot < 0 || resp.producerSlot >= NCCL_MAX_LOCAL_RANKS) return ncclInternalError;
    struct ncclProxyOps* proxyOps = dynamic ? &client->ops : sharedProxyState->proxyOps + proxyConn->tpLocalRank;
    if (proxyOps->pool == NULL) {
      NCCLCHECK(ncclShmOpen(poolPath, sizeof(poolPath), sizeof(struct ncclProxyOpsPool), (void**)(&proxyOps->pool),
                            NULL, -1, &proxyOps->handle));
      proxyOps->nextOps = proxyOps->nextOpsEnd = proxyOps->freeOp = -1;
      if (dynamic) {
        client->nextActive = sharedProxyState->fabric->active.load(std::memory_order_relaxed);
        sharedProxyState->fabric->active.store(client, std::memory_order_release);
      }
    }
  }
  if (dynamic) {
    if (comm->gproxyConn && proxyConn == comm->gproxyConn + proxyRank && !tcomm->proxyProgress)
      ++client->registrationUsers;
    else
      client->transportClient = true;
  }
  proxyConn->initialized = true;
  INFO(NCCL_PROXY, "Connected to proxy tpRank %d -> connection %p", proxyConn->tpRank, proxyConn->connection);
  return ncclSuccess;
}

// UDS support
ncclResult_t ncclProxyCallBlockingUDS(struct ncclComm* comm, struct ncclProxyConnector* proxyConn, int type,
                                      void* reqBuff, int reqSize, void* respBuff, int respSize, ncclIpcFd* reqFd,
                                      ncclIpcFd* respFd) {
  ncclResult_t res = ncclSuccess;
  struct ncclIpcSocket ipcSock = {0};
  void* opId;
  NCCLCHECK(getRandomData(&opId, sizeof(opId)));
  ncclIpcFd reqFdtmp = NCCL_INVALID_IPC_FD;

  int rank = comm->topParentLocalRanks[comm->localRank];
  struct ncclProxyState* sharedProxyState = comm->proxyState;
  int udsRank = proxyConn->tpRank;
  uint64_t pidHash;
  if (sharedProxyState->dynamicPeers) {
    auto* peer = sharedProxyState->fabric->get(proxyConn->tpRank);
    if (!peer) return ncclInternalError;
    udsRank = peer->endpoint.udsRank;
    pidHash = peer->endpoint.udsHash;
  } else {
    pidHash = sharedProxyState->peerAddressesUDS[proxyConn->tpRank];
  }

  INFO(NCCL_PROXY, "ProxyCall UDS comm %p rank %d tpRank %d(%lx) reqSize %d respSize %d respFd %p opId %p", comm, rank,
       proxyConn->tpRank, pidHash, reqSize, respSize, respFd, opId);

  // cuMem: Create a UDS socket to receive the response
  NCCLCHECK(ncclIpcSocketInit(&ipcSock, rank, (uint64_t)opId, comm->abortFlag));

  if (reqFd) {
    reqFdtmp = *reqFd;
  } else {
    // give a dummy fd for the other side of UDS socket
    NCCLCHECK(ncclIpcSocketGetFd(&ipcSock, &reqFdtmp));
  }

  ncclIpcHdr hdr;
  memset(&hdr, '\0', sizeof(hdr));
  hdr.type = type;
  hdr.rank = rank;
  hdr.reqSize = reqSize;
  hdr.respSize = respSize;
  hdr.opId = opId;

  if (reqSize > sizeof(hdr.data)) {
    WARN("Invalid UDS proxy request size %d, expected at most %zu", reqSize, sizeof(hdr.data));
    res = ncclInternalError;
    goto error;
  }
  memcpy(&hdr.data, reqBuff, reqSize);
  NCCLCHECKGOTO(ncclIpcSocketSendMsg(&ipcSock, &hdr, sizeof(hdr), reqFdtmp, udsRank, pidHash), res, error);
  NCCLCHECKGOTO(ncclIpcSocketRecvMsg(&ipcSock, respBuff, respSize, respFd), res, error);
  NCCLCHECKGOTO(ncclIpcSocketClose(&ipcSock), res, error);

  INFO(NCCL_PROXY, "ProxyCall UDS comm %p rank %d tpRank %d(%lx) reqSize %d respSize %d respFd %lld opId %p - DONE",
       comm, rank, proxyConn->tpRank, pidHash, reqSize, respSize, (long long)(respFd ? *respFd : NCCL_INVALID_IPC_FD),
       opId);

  return res;

error:
  NCCLCHECK(ncclIpcSocketClose(&ipcSock));
  WARN("ncclProxyCallBlockingUDS call to tpRank %d(%lx) failed : %d", proxyConn->tpRank, pidHash, res);
  return res;
}

// cuMem API support
// The request/response is sent out-of-band using ncclIpcSocket for this specific command
ncclResult_t ncclProxyClientGetFdBlocking(struct ncclComm* comm, int proxyRank, void* handle, ncclIpcFd* convertedFd) {
  ncclResult_t ret = ncclSuccess;

  // The slot already knows the remote UDS endpoint. A TCP control connection
  // solely for this request would keep the remote service alive past its last Comm.
  if (comm->proxyState->dynamicPeers) {
    ncclProxyConnector uds = {};
    uds.tpRank = comm->peerIds[proxyRank];
    return ncclProxyCallBlockingUDS(comm, &uds, ncclProxyMsgGetFd, handle,
                                    sizeof(CUmemGenericAllocationHandle), NULL, 0, NULL, convertedFd);
  }

  // Request the allocation of a UDS fd for the handle
  if (comm->gproxyConn[proxyRank].initialized == false) {
    NCCLCHECKGOTO(ncclProxyConnect(comm, TRANSPORT_P2P, 1, proxyRank, &comm->gproxyConn[proxyRank]), ret, error);
  }
  NCCLCHECKGOTO(ncclProxyCallBlockingUDS(comm, &comm->gproxyConn[proxyRank], ncclProxyMsgGetFd, handle,
                                         sizeof(CUmemGenericAllocationHandle), NULL, 0, NULL, convertedFd),
                ret, error);

  // We have now received the converted fd over UDS
  INFO(NCCL_PROXY, "UDS: ClientGetFd handle 0x%lx tpRank %d returned fd %lld sameProcess %d", *(uint64_t*)handle,
       comm->topParentRanks[proxyRank], (long long)*convertedFd, comm->gproxyConn[proxyRank].sameProcess);

  return ret;

error:
  WARN("ncclProxyClientGetFd call to tpRank %d handle 0x%lx failed : %d", comm->topParentRanks[proxyRank],
       *(uint64_t*)handle, ret);
  return ret;
}

ncclResult_t ncclProxyClientBatchQueryFdBlocking(struct ncclComm* comm, struct ncclProxyConnector* proxyConn,
                                                 ncclIpcFd* localFds, ncclIpcFd* rmtFds, int numSegments) {
  ncclResult_t ret = ncclSuccess;
  for (int segment = 0; segment < numSegments; segment++) {
    NCCLCHECKGOTO(ncclProxyCallBlockingUDS(comm, proxyConn, ncclProxyMsgQueryFd, NULL, 0, (void*)&rmtFds[segment],
                                           sizeof(ncclIpcFd), &localFds[segment], NULL),
                  ret, fail);
    // We have now received the converted fd for a segment over UDS
    INFO(NCCL_PROXY, "UDS: ClientQueryFdBatch localFd %lld tpRank %d remote fd %lld sameProcess %d segment %d",
         (long long)localFds[segment], proxyConn->tpRank, (long long)rmtFds[segment], proxyConn->sameProcess, segment);
  }
exit:
  return ret;
fail:
  goto exit;
}

ncclResult_t ncclProxyClientQueryFdBlocking(struct ncclComm* comm, struct ncclProxyConnector* proxyConn,
                                            ncclIpcFd localFd, ncclIpcFd* rmtFd) {
  ncclResult_t ret = ncclSuccess;
  NCCLCHECKGOTO(ncclProxyCallBlockingUDS(comm, proxyConn, ncclProxyMsgQueryFd, NULL, 0, (void*)rmtFd, sizeof(ncclIpcFd),
                                         &localFd, NULL),
                ret, fail);
exit:
  // We have now received the converted fd over UDS
  INFO(NCCL_PROXY, "UDS: ClientQueryFd localFd %lld tpRank %d remote fd %lld sameProcess %d", (long long)localFd,
       proxyConn->tpRank, (long long)*rmtFd, proxyConn->sameProcess);
  return ret;
fail:
  WARN("ncclProxyClientQueryFdBlocking call to tpRank %d localFd %lld failed : %d", proxyConn->tpRank,
       (long long)localFd, ret);
  goto exit;
}

const char* ncclProxyMsgTypeStr[] = {"Unknown", "Init", "SharedInit", "Setup",   "Connect",  "Start",     "Close",
                                     "Abort",   "Stop", "GetFd",      "QueryFd", "Register", "Deregister", "Drain",
                                     "Release"};
ncclResult_t ncclProxyCallAsync(struct ncclComm* comm, struct ncclProxyConnector* proxyConn, int type, void* reqBuff,
                                int reqSize, int respSize, void* opId) {
  struct ncclSocket* sock;
  ncclResult_t ret = ncclSuccess;
  struct ncclProxyState* sharedProxyState = comm->proxyState;

  std::unique_lock<std::mutex> rpcLock;
  if (sharedProxyState->dynamicPeers) rpcLock = std::unique_lock<std::mutex>(sharedProxyState->fabric->rpcMutex);
  sock = proxyPeerSocket(sharedProxyState, proxyConn->tpLocalRank);
  if (!sock) return ncclInternalError;

  NCCLCHECKGOTO(ncclSocketSend(sock, &type, sizeof(int)), ret, error);
  NCCLCHECKGOTO(ncclSocketSend(sock, &proxyConn->connection, sizeof(void*)), ret, error);
  NCCLCHECKGOTO(ncclSocketSend(sock, &reqSize, sizeof(int)), ret, error);
  NCCLCHECKGOTO(ncclSocketSend(sock, &respSize, sizeof(int)), ret, error);
  if (reqSize) NCCLCHECKGOTO(ncclSocketSend(sock, reqBuff, reqSize), ret, error);

  // Send opId to proxy
  NCCLCHECKGOTO(ncclSocketSend(sock, &opId, sizeof(opId)), ret, error);

  // Add proxyOp to expected response queue
  NCCLCHECK(expectedProxyResponseEnqueue(sharedProxyState, opId, respSize));

  return ncclSuccess;
error:
  return ret;
}

ncclResult_t ncclPollProxyResponse(struct ncclComm* comm, struct ncclProxyConnector* proxyConn, void* respBuff,
                                   void* opId) {
  struct ncclProxyState* sharedProxyState = comm->proxyState;
  // Receive the connection pointer from the Proxy
  if (COMPILER_ATOMIC_LOAD(comm->abortFlag, std::memory_order_acquire)) {
    WARN("Comm %p is in abort state", comm);
    return ncclInternalError;
  }
  std::unique_lock<std::mutex> rpcLock;
  if (sharedProxyState->dynamicPeers) rpcLock = std::unique_lock<std::mutex>(sharedProxyState->fabric->rpcMutex);

  // Check response queue
  int found = 0;
  ncclResult_t res = expectedProxyResponseDequeue(sharedProxyState, opId, respBuff, &found);
  if (found == 0) {
    // Attempt to read in a new response header from the proxy thread
    struct ncclSocket* sock = proxyPeerSocket(sharedProxyState, proxyConn->tpLocalRank);
    if (!sock) return ncclInternalError;
    ncclProxyRpcResponseHeader resp = {0};
    int offset = 0;
    if (ncclSuccess != ncclSocketProgress(NCCL_SOCKET_RECV, sock, &resp, sizeof(resp), &offset)) {
      WARN("Socket recv failed while polling for opId=%p", opId);
      return ncclInternalError;
    }

    if (offset == 0) {
      return ncclInProgress;
      // If we've returned a partial response, block to receive the rest of it
    } else if (offset < sizeof(resp)) {
      while (offset < sizeof(resp)) NCCLCHECK(ncclSocketProgress(NCCL_SOCKET_RECV, sock, &resp, sizeof(resp), &offset));
    }

    INFO(NCCL_PROXY, "ncclPollProxyResponse Received new opId=%p", resp.opId);

    // If there's a respSize to recv
    if (resp.respSize > 0) {
      if (resp.opId != opId) {
        // Unexpected response, need to buffer the socket data
        respBuff = malloc(resp.respSize);
        if (respBuff == NULL) {
          WARN("Could not allocate proxy response buffer for response opId=%p expected opId=%p response size %d",
               resp.opId, opId, resp.respSize);
          return ncclSystemError;
        }
      }
      if (respBuff == NULL) {
        WARN("Proxy response buffer is NULL for response opId=%p expected opId=%p response size %d", resp.opId, opId,
             resp.respSize);
        return ncclInternalError;
      }
      NCCLCHECK(ncclSocketRecv(sock, respBuff, resp.respSize));
    }

    if (resp.opId == opId) {
      INFO(NCCL_PROXY, "resp.opId=%p matches expected opId=%p", resp.opId, opId);
      NCCLCHECK(expectedProxyResponseRemove(sharedProxyState, resp.opId));
      return resp.res;
    } else {
      INFO(NCCL_PROXY, "Queuing opId=%p respBuff=%p respSize=%d", resp.opId, respBuff, resp.respSize);
      // Store the result and mark response as completed
      NCCLCHECK(expectedProxyResponseStore(sharedProxyState, resp.opId, respBuff, resp.respSize, resp.res));
      return ncclInProgress;
    }
  } else {
    INFO(NCCL_PROXY, "ncclPollProxyResponse Dequeued cached opId=%p", opId);
  }

  return res;
}

ncclResult_t ncclProxyCallBlocking(struct ncclComm* comm, struct ncclProxyConnector* proxyConn, int type, void* reqBuff,
                                   int reqSize, void* respBuff, int respSize) {
  // Alloc some memory to act as a handle
  ncclResult_t res = ncclSuccess;
  void* opId = malloc(1);

  NCCLCHECKGOTO(ncclProxyCallAsync(comm, proxyConn, type, reqBuff, reqSize, respSize, opId), res, fail);

  do {
    res = ncclPollProxyResponse(comm, proxyConn, respBuff, opId);
  } while (res == ncclInProgress);

exit:
  free(opId);
  return res;
fail:
  goto exit;
}

static ncclResult_t proxyConnectionControl(ncclComm* comm, ncclProxyConnector* connector, int type) {
  if (!comm || !connector) return ncclInvalidArgument;
  if (!connector->initialized && !connector->connection && type == ncclProxyMsgRelease) return ncclSuccess;
  if (!connector->initialized || !connector->connection || !comm->proxyState || !comm->proxyState->dynamicPeers)
    return ncclInvalidUsage;
  if (COMPILER_ATOMIC_LOAD(comm->abortFlag, std::memory_order_acquire)) return ncclInternalError;
  NCCLCHECK(ncclProxyCallBlocking(comm, connector, type, nullptr, 0, nullptr, 0));
  if (type == ncclProxyMsgRelease) *connector = {};
  return ncclSuccess;
}

ncclResult_t ncclProxyDrainConnection(ncclComm* comm, ncclProxyConnector* connector) {
  return proxyConnectionControl(comm, connector, ncclProxyMsgDrain);
}

ncclResult_t ncclProxyReleaseConnection(ncclComm* comm, ncclProxyConnector* connector) {
  return proxyConnectionControl(comm, connector, ncclProxyMsgRelease);
}

// Resolve the sender's service identity in the receiver's namespace. One
// producer can open multiple connectors and always gets the same queue.
static ncclProxyFabricPeer* proxyFindProducer(ncclProxyFabric* fabric, int udsRank, uint64_t udsHash) {
  for (auto* page = fabric->pages.load(std::memory_order_acquire); page; page = page->next) {
    uint64_t ready = page->ready.load(std::memory_order_acquire);
    for (int i = 0; i < kProxyPeerPageSize; ++i) {
      if (!(ready & (1ULL << i))) continue;
      auto* peer = &page->peers[i];
      if (peer->endpoint.udsRank == udsRank && peer->endpoint.udsHash == udsHash) return peer;
    }
  }
  return nullptr;
}

static void proxyInitProducerQueue(struct ncclProxyOpsPool* pool, int slot) {
  int first = slot * MAX_OPS_PER_PEER;
  for (int i = first; i < first + MAX_OPS_PER_PEER - 1; ++i) pool->ops[i].next = i + 1;
  pool->ops[first + MAX_OPS_PER_PEER - 1].next = -1;
  COMPILER_ATOMIC_STORE(&pool->freeOps[slot], first, std::memory_order_release);
}

static ncclResult_t proxyProgressInit(struct ncclProxyState* proxyState) {
  struct ncclProxyProgressState* state = &proxyState->progressState;
  if (state->opsPool == NULL) {
    int size = sizeof(struct ncclProxyOpsPool);
    struct ncclProxyOpsPool* pool = NULL;

#if defined(NCCL_OS_LINUX)
    char shmPath[sizeof("/dev/shm/nccl-XXXXXX")];
    shmPath[0] = '\0';
#elif defined(NCCL_OS_WINDOWS)
    char shmPath[sizeof("Local\\nccl-shm-XXXXXX")];
    shmPath[0] = '\0';
#endif
    // Each producer attaches at most once; reserve an owner reference so later
    // communicators can open the file until the service closes its own handle.
    int attachRefs = proxyState->tpLocalnRanks + (proxyState->dynamicPeers ? 1 : 0);
    NCCLCHECK(ncclShmOpen(shmPath, sizeof(shmPath), size, (void**)&pool, NULL, attachRefs,
                          &state->handle));
    // Init pool
    pool->nextOps = -1;

    if (!proxyState->dynamicPeers) {
      for (int r = 0; r < proxyState->tpLocalnRanks; r++) proxyInitProducerQueue(pool, r);
    }

    ncclOsSetMutexCondShared(pool->mutex, pool->cond, &pool->syncObjectsInitialized);

    state->opsPool = pool;

#if defined(NCCL_OS_LINUX)
    memcpy(state->opsPoolShmSuffix, shmPath + sizeof("/dev/shm/nccl-") - 1, sizeof("XXXXXX") - 1);
#elif defined(NCCL_OS_WINDOWS)
    const char* shmPrefix = "Local\\nccl-shm-";
    size_t prefixLen = strlen(shmPrefix);
    size_t suffixLen = strlen(shmPath) - prefixLen;
    memcpy(state->opsPoolShmSuffix, shmPath + prefixLen, suffixLen);
    state->opsPoolShmSuffix[suffixLen] = '\0';
#endif

    // All ops structures are created, we can start the progress thread
    NCCLCHECK(ncclProxyProgressCreate(proxyState));
  }
  return ncclSuccess;
}

static void proxyOpsFree(struct ncclProxyState* proxyState) {
  struct ncclProxyProgressState* state = &proxyState->progressState;
  if (state->opsPool) {
    ncclOsUnsetMutexCondShared(state->opsPool->mutex, state->opsPool->cond, &state->opsPool->syncObjectsInitialized);
  }
  if (ncclShmClose(state->handle) != ncclSuccess) {
    ATTN("[Service thread] shm close failed");
  }
  state->opsPool = NULL;
  state->handle = NULL;
}

ncclResult_t ncclProxyShmUnlink(struct ncclComm* comm) {
  if (comm->proxyState->dynamicPeers) return ncclSuccess;
  struct ncclProxyProgressState* state = &comm->proxyState->progressState;
  if (state->opsPool == NULL) return ncclSuccess;

  if (ncclShmUnlink(state->handle) != ncclSuccess) {
    ATTN("[Service thread] proxy ops shm unlink failed");
  }
  return ncclSuccess;
}

static ncclResult_t proxyConnInit(struct ncclProxyLocalPeer* peer, struct ncclProxyConnectionPool* connectionPool,
                                  struct ncclProxyState* proxyState, ncclProxyInitReq* req, ncclProxyInitResp* resp,
                                  struct ncclProxyConnection** connection) {
  int id;
  NCCLCHECK(ncclProxyNewConnection(connectionPool, &id));
  NCCLCHECK(ncclProxyGetConnection(connectionPool, id, connection));

  (*connection)->sock = &peer->sock;
  (*connection)->peerId = peer->id;
  (*connection)->transport = req->transport;
  (*connection)->send = req->send;
  (*connection)->tpLocalRank = proxyState->dynamicPeers ? -1 : req->tpLocalRank;
  (*connection)->sameProcess = req->sameProcess;
  ncclIntruQueueConstruct(&(*connection)->proxyMemHandleQueue);
  if (!proxyState->dynamicPeers) {
    peer->tpLocalRank = req->tpLocalRank;
    peer->tpRank = req->tpRank;
  }

  resp->connection = *connection;

  (*connection)->tcomm = (*connection)->send ? &ncclTransports[(*connection)->transport]->send :
                                               &ncclTransports[(*connection)->transport]->recv;
  // If we need proxy progress, let's allocate ops and start the thread
  if ((*connection)->tcomm->proxyProgress) {
    NCCLCHECK(proxyProgressInit(proxyState));
    struct ncclProxyProgressState* state = &proxyState->progressState;
    if (proxyState->dynamicPeers) {
      // Only this service thread allocates slots. Reuse the same slot for
      // every connector from a producer, including attachments via a new Comm.
      auto* fabric = proxyState->fabric;
      auto* producer = proxyFindProducer(fabric, req->tpRank, req->udsHash);
      if (!producer) return ncclInvalidArgument;
      if (producer->producerSlot < 0) {
        int slot = fabric->nProducers.load(std::memory_order_relaxed);
        if (slot >= NCCL_MAX_LOCAL_RANKS) return ncclInvalidUsage;
        proxyInitProducerQueue(state->opsPool, slot);
        producer->producerSlot = slot;
        fabric->nProducers.store(slot + 1, std::memory_order_release);
      }
      (*connection)->tpLocalRank = peer->tpLocalRank = producer->producerSlot;
    }
    memcpy(resp->devShmPath, state->opsPoolShmSuffix, sizeof(resp->devShmPath));
  }
  resp->producerSlot = (*connection)->tpLocalRank;
  INFO(NCCL_PROXY, "New proxy %s connection %d from local rank %d, transport %d", (*connection)->send ? "send" : "recv",
       id, (*connection)->tpLocalRank, (*connection)->transport);
  COMPILER_ATOMIC_STORE(&(*connection)->state, connInitialized, std::memory_order_release);
  return ncclSuccess;
}

static ncclResult_t proxyQueryFd(struct ncclProxyState* proxyState, int rank, void* opId, ncclIpcFd rmtFd) {
#if CUDART_VERSION >= 11030
  struct ncclIpcSocket ipcSock = {0};
  uint64_t hash = (uint64_t)opId;
  ncclResult_t ret = ncclSuccess;

  NCCLCHECKGOTO(ncclIpcSocketInit(&ipcSock, proxyState->tpRank, hash ^ 1, proxyState->abortFlag), ret, exit);
  NCCLCHECKGOTO(ncclIpcSocketSendMsg(&ipcSock, &rmtFd, sizeof(rmtFd), NCCL_INVALID_IPC_FD, rank, hash), ret, exit);
exit:
  NCCLCHECK(ncclIpcSocketClose(&ipcSock));
  return ncclSuccess;
#else
  return ncclInternalError;
#endif
}

// cuMem API support
static ncclResult_t proxyGetFd(struct ncclProxyState* proxyState, int rank, void* opId, uint64_t handle) {
#if CUDART_VERSION >= 11030
  // cuMem API support
  ncclResult_t ret = ncclSuccess;
  struct ncclIpcSocket ipcSock = {0};
  uint64_t hash = (uint64_t)opId;
  INFO(NCCL_PROXY, "UDS proxyGetFd received handle 0x%lx peer %d opId %lx", handle, rank, hash);

  CUmemAllocationHandleType type = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
  ncclIpcFd fd = NCCL_INVALID_IPC_FD;

  CUCHECK(cuMemExportToShareableHandle(&fd, handle, type, 0));
  // Send back the converted fd using UDS
  NCCLCHECKGOTO(ncclIpcSocketInit(&ipcSock, proxyState->tpRank, hash ^ 1, proxyState->abortFlag), ret, error);
  NCCLCHECKGOTO(ncclIpcSocketSendFd(&ipcSock, fd, rank, hash), ret, error);
error:
  NCCLCHECK(ncclIpcSocketClose(&ipcSock));
  // We can now safely close the exported fd
  SYSCHECK(ncclIpcFdClose(fd), "close");
  return ret;
#else
  return ncclInternalError;
#endif
}

static ncclResult_t proxyDrainOrRelease(ncclProxyAsyncOp* op, ncclProxyState* proxyState, ncclProxyLocalPeer* peer,
                                       int* done) {
  auto* connection = op->connection;
  if (!proxyState->dynamicPeers || connection->shared || !ncclIntruQueueEmpty(&connection->proxyMemHandleQueue))
    return ncclInvalidUsage;
  // A direct P2P setup is complete without a proxy Connect RPC.
  if (!((connection->transport == TRANSPORT_P2P && connection->state == connSetupDone) ||
        (connection->transport == TRANSPORT_NET && connection->state == connConnected &&
         connection->proxyAppendPtr == &connection->proxyAppend)))
    return ncclInvalidUsage;
  if (!op->draining) {
    for (auto* other = peer->asyncOps; other; other = other->next) {
      if (other != op && other->connection == connection) return ncclInvalidUsage;
    }
  }

  if (connection->proxyAppendPtr) {
    auto* progress = &proxyState->progressState;
    if (connection->proxyAppendPtr != &connection->proxyAppend || !progress->opsPool) return ncclInvalidUsage;
    if (COMPILER_ATOMIC_LOAD(proxyState->abortFlag, std::memory_order_acquire) ||
        COMPILER_ATOMIC_LOAD(&proxyState->asyncResult, std::memory_order_acquire) != ncclSuccess)
      return ncclInternalError;
    // Serialize requests on the existing progress control word. Return to the
    // service loop while waiting so unrelated RPCs keep moving.
    if (progress->control.load(std::memory_order_acquire) != proxyCtrlRun) {
      *done = 0;
      return ncclSuccess;
    }
    if (!op->draining) {
      std::lock_guard<std::mutex> lock(progress->opsPool->mutex);
      connection->draining = op->draining = true;
      progress->drainConnection = connection;
      progress->control.store(proxyCtrlDrain, std::memory_order_release);
      progress->opsPool->cond.notify_one();
      *done = 0;
      return ncclSuccess;
    }
    connection->draining = false;
  }

  if (op->type == ncclProxyMsgDrain) return ncclSuccess;
  // Callbacks need the original connection state. Retire even after a partial
  // failure: retrying the callback at service shutdown could double-free memory.
  ncclResult_t result = proxyFree(connection, proxyState);
  // Pool slots are never recycled. Retain only peer ownership and the result
  // so a duplicate release is idempotent and stale RPCs cannot hit a new slot.
  *connection = {};
  connection->peerId = peer->id;
  connection->releaseResult = result;
  return result;
}

static ncclResult_t proxyProgressAsync(struct ncclProxyAsyncOp* op, struct ncclProxyState* proxyState,
                                       int* asyncOpCount, struct ncclProxyLocalPeer* peer,
                                       struct ncclProxyConnectionPool* connectionPool) {
  int done = 1;
  ncclResult_t res = ncclInternalError;
  bool stale = op->type != ncclProxyMsgInit &&
               (op->connection->state == connUninitialized || (op->connection->draining && !op->draining));
  if (stale) {
    res = op->type == ncclProxyMsgRelease && op->connection->state == connUninitialized
            ? op->connection->releaseResult : ncclInvalidUsage;
  } else if (op->type == ncclProxyMsgDrain || op->type == ncclProxyMsgRelease) {
    res = proxyDrainOrRelease(op, proxyState, peer, &done);
  } else if (op->type == ncclProxyMsgSetup) {
    TRACE(NCCL_PROXY, "proxyProgressAsync::proxySetup() opId=%p", op->opId);
    res = op->connection->tcomm->proxySetup(op->connection, proxyState, op->reqBuff, op->reqSize, op->respBuff,
                                            op->respSize, &done);
  } else if (op->type == ncclProxyMsgConnect) {
    TRACE(NCCL_PROXY, "proxyProgressAsync::proxyConnect() opId=%p op.reqBuff=%p", op->opId, op->reqBuff);
    res = op->connection->tcomm->proxyConnect(op->connection, proxyState, op->reqBuff, op->reqSize, op->respBuff,
                                              op->respSize, &done);
  } else if (op->type == ncclProxyMsgSharedInit) {
    int nChannels = (int)*op->reqBuff;
    TRACE(NCCL_PROXY, "proxyProgressAsync::ncclProxyMsgSharedInit opId=%p op.reqBuff=%p nChannels=%d", op->opId,
          op->reqBuff, nChannels);
    if (op->connection->tcomm->proxySharedInit) {
      res = op->connection->tcomm->proxySharedInit(op->connection, proxyState, nChannels);
    }
    COMPILER_ATOMIC_STORE(&op->connection->state, static_cast<proxyConnectState>(connSharedInitialized),
                          std::memory_order_release);
  } else if (op->type == ncclProxyMsgInit) {
    TRACE(NCCL_PROXY, "proxyProgressAsync::ncclProxyMsgInit opId=%p op.reqBuff=%p", op->opId, op->reqBuff);
    res = proxyConnInit(peer, connectionPool, proxyState, (ncclProxyInitReq*)op->reqBuff,
                        (ncclProxyInitResp*)op->respBuff, &op->connection);
  } else if (op->type == ncclProxyMsgRegister) {
    TRACE(NCCL_PROXY, "proxyProgressAsync::ncclProxyMsgRegister opId=%p op.reqBuff=%p, op->reqSize=%d, op->respSize=%d",
          op->opId, op->reqBuff, op->reqSize, op->respSize);
    res = op->connection->tcomm->proxyRegister(op->connection, proxyState, op->reqBuff, op->reqSize, op->respBuff,
                                               op->respSize, &done);
  } else if (op->type == ncclProxyMsgDeregister) {
    TRACE(NCCL_PROXY,
          "proxyProgressAsync::ncclProxyMsgDeregister opId=%p op.reqBuff=%p, op->reqSize=%d, op->respSize=%d", op->opId,
          op->reqBuff, op->reqSize, op->respSize);
    res = op->connection->tcomm->proxyDeregister(op->connection, proxyState, op->reqBuff, op->reqSize, &done);
  } else {
    return ncclInternalError;
  }

  if (done) {
    INFO(NCCL_PROXY, "proxyProgressAsync opId=%p op.type=%d op.reqBuff=%p op.respSize=%d done", op->opId, op->type,
         op->reqBuff, op->respSize);
    if (!stale && op->type == ncclProxyMsgSetup) {
      COMPILER_ATOMIC_STORE(&op->connection->state, static_cast<proxyConnectState>(connSetupDone),
                            std::memory_order_release);
    } else if (!stale && op->type == ncclProxyMsgConnect) {
      COMPILER_ATOMIC_STORE(&op->connection->state, static_cast<proxyConnectState>(connConnected),
                            std::memory_order_release);
    }
    /* if setup or connect is done, we should not return any error at this point since
     * ncclSocketSend might already send the respBuff to the requester. If we still choose
     * to abort and close the connection, it can cause segfault if the requester is using
     * the respBuff. */

    ncclProxyRpcResponseHeader resp = {op->opId, res, op->respSize};

    // Send the opId for referencing async operation
    NCCLCHECK(ncclSocketSend(&peer->sock, &resp, sizeof(resp)));

    if (op->respSize) {
      // Send the response
      NCCLCHECK(ncclSocketSend(&peer->sock, op->respBuff, op->respSize));
    }

    asyncProxyOpDequeue(peer, op);
    (*asyncOpCount)--;
    return ncclSuccess;

  } else if (COMPILER_ATOMIC_LOAD(proxyState->abortFlag, std::memory_order_acquire) != 0) {
    return ncclInternalError;
  }

  return ncclInProgress;
}

static ncclResult_t proxyServiceInitOp(int type, struct ncclProxyLocalPeer* peer,
                                       struct ncclProxyConnectionPool* connectionPool,
                                       struct ncclProxyState* proxyState, int* asyncOpCount) {
  ncclResult_t ret = ncclSuccess;
  struct ncclSocket* sock = &peer->sock;
  struct ncclProxyAsyncOp* asyncOp;
  NCCLCHECK(ncclCalloc(&asyncOp, 1));

  asyncOp->type = type;
  NCCLCHECKGOTO(ncclSocketRecv(sock, &asyncOp->connection, sizeof(void*)), ret, fail);

  if (type != ncclProxyMsgInit) {
    // Ensure the connection is valid and owned by the correct peer.
    NCCLCHECKGOTO(ncclProxyValidateConnection(connectionPool, asyncOp->connection, peer->id), ret, fail);
  }

  NCCLCHECKGOTO(ncclSocketRecv(sock, &asyncOp->reqSize, sizeof(int)), ret, fail);
  NCCLCHECKGOTO(ncclSocketRecv(sock, &asyncOp->respSize, sizeof(int)), ret, fail);

  if ((type == ncclProxyMsgDrain || type == ncclProxyMsgRelease) && (asyncOp->reqSize || asyncOp->respSize)) {
    ret = ncclInvalidArgument;
    goto fail;
  }

  if (type == ncclProxyMsgInit) {
    if (asyncOp->reqSize != (int)sizeof(ncclProxyInitReq) || asyncOp->respSize != (int)sizeof(ncclProxyInitResp)) {
      WARN("[Proxy Service] rejecting Init from localRank %d: reqSize=%d (expected %d) respSize=%d (expected %d)",
           peer->tpLocalRank, asyncOp->reqSize, (int)sizeof(ncclProxyInitReq), asyncOp->respSize,
           (int)sizeof(ncclProxyInitResp));
      ret = ncclInvalidArgument;
      goto fail;
    }
  }

  if (asyncOp->reqSize) {
    NCCLCHECKGOTO(ncclCalloc(&asyncOp->reqBuff, asyncOp->reqSize), ret, fail);
    NCCLCHECKGOTO(ncclSocketRecv(sock, asyncOp->reqBuff, asyncOp->reqSize), ret, fail);
  }

  if (type == ncclProxyMsgInit) {
    ncclProxyInitReq* initReq = (ncclProxyInitReq*)asyncOp->reqBuff;
    bool invalidPeer = proxyState->dynamicPeers ?
      !proxyFindProducer(proxyState->fabric, initReq->tpRank, initReq->udsHash) :
      (initReq->tpLocalRank < 0 || initReq->tpLocalRank >= proxyState->tpLocalnRanks ||
       initReq->tpRank < 0 || initReq->tpRank >= proxyState->tpnRanks);
    if (initReq->transport < 0 || initReq->transport >= NTRANSPORTS || invalidPeer) {
      WARN("[Proxy Service] rejecting Init from localRank %d: transport=%d (max %d) tpLocalRank=%d (max %d) tpRank=%d "
           "(max %d)",
           peer->tpLocalRank, initReq->transport, NTRANSPORTS - 1, initReq->tpLocalRank, proxyState->tpLocalnRanks - 1,
           initReq->tpRank, proxyState->tpnRanks - 1);
      ret = ncclInvalidArgument;
      goto fail;
    }
  }

  // Store opId for completion response
  NCCLCHECKGOTO(ncclSocketRecv(sock, &asyncOp->opId, sizeof(asyncOp->opId)), ret, fail);

  if (asyncOp->respSize) NCCLCHECKGOTO(ncclCalloc(&asyncOp->respBuff, asyncOp->respSize), ret, fail);

  asyncProxyOpEnqueue(peer, asyncOp);

  (*asyncOpCount)++;
  NCCLCHECK(proxyProgressAsync(asyncOp, proxyState, asyncOpCount, peer, connectionPool));
exit:
  return ret;
fail:
  if (asyncOp->reqBuff) free(asyncOp->reqBuff);
  if (asyncOp->respBuff) free(asyncOp->respBuff);
  free(asyncOp);
  goto exit;
}

static bool proxyMatchOpType(int type) {
  switch (type) {
  case ncclProxyMsgInit:
  case ncclProxyMsgSharedInit:
  case ncclProxyMsgSetup:
  case ncclProxyMsgConnect:
  case ncclProxyMsgGetFd:
  case ncclProxyMsgRegister:
  case ncclProxyMsgDeregister:
  case ncclProxyMsgDrain:
  case ncclProxyMsgRelease:
    return true;
  default:
    return false;
  }
}

enum {
  PROXY_RUNNING = 0,
  PROXY_STOP = 1,
  PROXY_ABORT = 2
};

void* ncclProxyService(void* _args) {
  struct ncclProxyState* proxyState = (struct ncclProxyState*)_args;
  // set the thread affinity before cudaSetDevice
  std::call_once(proxyCpusetOnceFlag, proxyCpusetOnceFunc);
  if (ncclOsCpuCount(proxyCpuset)) ncclOsSetAffinity(proxyCpuset);
  INFO(NCCL_INIT, "[Proxy Service] Device %d CPU core %d", proxyState->cudaDev, ncclOsGetCpu());

  if (!CUDASUCCESS(cudaSetDevice(proxyState->cudaDev))) {
    ATTN("[Proxy Service] Failed to set CUDA device %d", proxyState->cudaDev);
  }

  // Prepare poll descriptor
  struct ncclProxyConnectionPool connectionPool;
  connectionPool.pools = NULL;
  connectionPool.banks = 0;
  connectionPool.offset = NCCL_PROXY_CONN_POOL_SIZE;

  // Size arrays based on tpnRanks to support cross-clique P2P with many peers
  int maxProxyConnections = std::max(proxyState->tpnRanks + 1, NCCL_MAX_PROXY_CONNECTIONS);
  int maxnpeers = 0;
  int npeers = 0;
  int stop = PROXY_RUNNING;
  int asyncOpCount = 0;
  uint64_t peerId = 0;
  ncclResult_t ret;
  struct pollfd* pollfds = NULL;
  struct ncclProxyLocalPeer* peers = NULL;
  struct pollfd* activePollfds = NULL;
  int* activePollSlots = NULL;
  NCCLCHECKGOTO(ncclCalloc(&pollfds, maxProxyConnections + 1), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&peers, maxProxyConnections), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&activePollfds, maxProxyConnections + 1), ret, fail);
  NCCLCHECKGOTO(ncclCalloc(&activePollSlots, maxProxyConnections + 1), ret, fail);
  for (int s = 0; s < maxProxyConnections; s++) {
    pollfds[s].fd = NCCL_INVALID_SOCKET;
    pollfds[s].events = POLLHUP | POLLIN;
  }
  NCCLCHECKGOTO(ncclSocketGetFd(proxyState->listenSock, &pollfds[maxProxyConnections].fd), ret, fail);

  pollfds[maxProxyConnections].events = NCCL_POLLIN;
  pollfds[maxProxyConnections].revents = 0;

  // Initialize peer sockets starting at index 1
  for (int s = 0; s < maxProxyConnections; s++) {
    pollfds[s].fd = NCCL_INVALID_SOCKET;
    pollfds[s].events = NCCL_POLLIN;
    pollfds[s].revents = 0;
  }

  {
    char line[SOCKET_NAME_MAXLEN + 1];
    INFO(NCCL_INIT, "proxy listening socket at %s", ncclSocketToString(&proxyState->listenSock->addr, line));
  }
  while (stop == PROXY_RUNNING || npeers > 0) {
    /* Even if local comm aborts, we cannot let proxy thread exit if we still have peer
     * connections. Need to wait until all other related comms call abort and safely exit
     * together, or we could face segmentation fault. */
    if (COMPILER_ATOMIC_LOAD(proxyState->abortFlag, std::memory_order_acquire) != 0) stop = PROXY_ABORT;
    /* never let proxy service thread blocks in poll, or it cannot receive abortFlag. */
    int ret = 0;
    const int timeout = asyncOpCount ? 0 : 500;
    int nfds_to_poll = 0;
    pollfds[maxProxyConnections].revents = 0;
    activePollSlots[nfds_to_poll] = maxProxyConnections;
    activePollfds[nfds_to_poll++] = pollfds[maxProxyConnections];
    for (int s = 0; s < maxnpeers; s++) {
      if (pollfds[s].fd == NCCL_INVALID_SOCKET) continue;
      pollfds[s].revents = 0;
      activePollSlots[nfds_to_poll] = s;
      activePollfds[nfds_to_poll++] = pollfds[s];
    }
#if defined(NCCL_OS_LINUX)
    do {
      ret = poll(activePollfds, nfds_to_poll, timeout);
    } while (ret < 0 && errno == EINTR);
#elif defined(NCCL_OS_WINDOWS)
    do {
      ret = WSAPoll((WSAPOLLFD*)activePollfds, nfds_to_poll, timeout);
      if (ret < 0) {
        int wsaError = WSAGetLastError();
        WARN("[Proxy Service] WSAPoll failed: error=%d", wsaError);
        if (wsaError != WSAEINTR) {
          break;
        }
      }
    } while (ret < 0);
#endif
    for (int i = 0; i < nfds_to_poll; i++) {
      pollfds[activePollSlots[i]].revents = activePollfds[i].revents;
    }
    if (ret < 0) {
      WARN("[Proxy Service] Poll failed: %s", strerror(errno));
      goto fail;
    }
    if (pollfds[maxProxyConnections].revents) {
      // We got an event on the listenSock
      int s = 0;
      while (s < maxProxyConnections && pollfds[s].fd != NCCL_INVALID_SOCKET) s++;
      if (s == maxProxyConnections) {
        WARN("[Proxy service] Too many connections (%d max)", maxProxyConnections);
        goto fail;
      }
      if (maxnpeers < s + 1) maxnpeers = s + 1;
      NCCLCHECKGOTO(ncclSocketInit(&peers[s].sock), ret, fail);
      if (ncclSocketAccept(&peers[s].sock, proxyState->listenSock, /*retry=*/false) != ncclSuccess) {
        ATTN("[Service thread] Accept failed %s", strerror(errno));
      } else {
        NCCLCHECKGOTO(ncclSocketGetFd(&peers[s].sock, &pollfds[s].fd), ret, fail);
        if (pollfds[s].fd == NCCL_INVALID_SOCKET) {
          (void)ncclSocketClose(&peers[s].sock);
        } else {
          pollfds[s].events = NCCL_POLLIN;
          pollfds[s].revents = 0;
          npeers++;
          peers[s].tpLocalRank = -1;
          peers[s].id = ++peerId;
        }
      }
    }
    for (int s = 0; s < maxnpeers; s++) {
      struct ncclProxyLocalPeer* peer = peers + s;
      struct ncclSocket* sock = &peer->sock;
      int closeConn = 0;
      int type = 0;
      ncclResult_t res = ncclSuccess;
      if (pollfds[s].fd == NCCL_INVALID_SOCKET) continue;

      // Progress all ops for this ncclProxyLocalPeer
      if (stop == PROXY_ABORT && proxyState->cuMemHostEnabled && !proxyState->directMode &&
          COMPILER_ATOMIC_LOAD(&proxyState->stop, std::memory_order_acquire)) {
        closeConn = 1;
      }
      ncclProxyAsyncOp* op = peer->asyncOps;
      while (op != nullptr) {
        ncclProxyAsyncOp* opnext = op->next; /* in case op is freed in proxyProgressAsync */
        type = op->type;
        // Coverity gets confused here by complex code structure.  Yes, connectionPool.pools gets dereferenced, and
        // while calling proxyProgressAsync() connectionPool.pools is NULL, but that changes before it's dereferenced.
        // coverity[var_deref_model:FALSE]
        res = proxyProgressAsync(op, proxyState, &asyncOpCount, peer, &connectionPool);
        if (res == ncclSuccess || res == ncclInProgress) {
          op = opnext;
        } else {
          // Res is a bad result
          closeConn = 1;
          WARN("[Service thread] Error encountered progressing operation=%s, res=%d, closing connection",
               ncclProxyMsgTypeStr[type], res);
          break;
        }
      }

      // Check for additional ops coming in
      const int readableFlag = NCCL_POLLIN;
      if (pollfds[s].revents & readableFlag) {
        bool closed;
        res = ncclSocketTryRecv(sock, &type, sizeof(int), &closed, false /*blocking*/);
        if (res != ncclSuccess && res != ncclInProgress) {
          if (!COMPILER_ATOMIC_LOAD(proxyState->abortFlag, std::memory_order_relaxed)) {
            ATTN("[Service thread] Could not receive type from localRank %d, res=%u, closed=%d", peer->tpLocalRank, res,
                 closed ? 1 : 0);
          }
          closeConn = 1;
        } else if (closed) {
          INFO(NCCL_DESTROY | NCCL_NET | NCCL_PROXY, "[Service thread] Connection closed by localRank %d",
               peer->tpLocalRank);
          closeConn = 1;
        } else if (res == ncclSuccess) {
          // We received something from the sock
          if (type == ncclProxyMsgStop) {
            stop = PROXY_STOP;
            closeConn = 1;
          } else if (type == ncclProxyMsgClose) {
            closeConn = 1;
          } else if (proxyMatchOpType(type)) {
            res = proxyServiceInitOp(type, peers + s, &connectionPool, proxyState, &asyncOpCount);
          } else {
            ATTN("[Service thread] Unknown command %d from localRank %d", type, peer->tpLocalRank);
            closeConn = 1;
          }

          INFO(NCCL_PROXY, "Received and initiated operation=%s res=%d", ncclProxyMsgTypeStr[type], res);
        }

        // Check for socket error conditions
      } else if (pollfds[s].revents & NCCL_POLLERR) {
        closeConn = 1;
      }
      if (res != ncclSuccess && res != ncclInProgress) {
        if (!COMPILER_ATOMIC_LOAD(proxyState->abortFlag, std::memory_order_relaxed)) {
          WARN("[Proxy Service %d] Failed to execute operation %s from rank %d, retcode %d", proxyState->tpRank,
               ncclProxyMsgTypeStr[type], peer->tpRank, res);
        }
        closeConn = 1;
      }

      if (closeConn) {
        (void)ncclSocketClose(sock);

        // Drain every op still queued for this peer, not just the failed one.
        while (peer->asyncOps != nullptr) {
          asyncProxyOpDequeue(peer, peer->asyncOps);
          asyncOpCount--;
        }
        pollfds[s].fd = NCCL_INVALID_SOCKET;
        pollfds[s].events = 0; // Clear events for invalid socket descriptors on Windows
        npeers--;
      }
    }
  }

  // Wait for all operations to complete and stop progress thread before freeing any resource
  if (ncclProxyProgressDestroy(proxyState) != ncclSuccess) {
    ATTN("[Proxy Service] proxyDestroy failed");
  }
  for (int s = 0; s < maxnpeers; s++) {
    (void)ncclSocketClose(&peers[s].sock);
  }
  if (ncclProxyFreeConnections(&connectionPool, proxyState) != ncclSuccess) {
    ATTN("[Proxy Service] one or more transport connections failed to close");
  }
  (void)ncclSocketClose(proxyState->listenSock);
  free(proxyState->listenSock);
  proxyOpsFree(proxyState);
fail:
  free(activePollfds);
  free(activePollSlots);
  free(pollfds);
  free(peers);
  return NULL;
}

// Process a request on the UDS socket
static ncclResult_t proxyUDSRecvReq(struct ncclProxyState* proxyState, ncclIpcFd reqFd) {
  ncclIpcHdr hdr;
  ncclIpcFd rmtFd = NCCL_INVALID_IPC_FD;

  NCCLCHECK(ncclIpcSocketRecvMsg(&proxyState->ipcSock, &hdr, sizeof(hdr), &rmtFd));
  if (hdr.type == ncclProxyMsgGetFd) {
    // cuMem API support for non-UB case, and rmtFd is not used since UDS proxy thread need to export
    // fd from handle and send it back to the main thread to import the buffer. We just need to close
    // this dummy rmtFd.
    uint64_t handle = *(uint64_t*)hdr.data;
    INFO(NCCL_PROXY, "proxyUDSRecvReq::ncclProxyMsgGetFd rank %d opId %p handle=0x%lx", hdr.rank, hdr.opId, handle);
    ncclIpcFdClose(rmtFd);
    return proxyGetFd(proxyState, hdr.rank, hdr.opId, handle);
  } else if (hdr.type == ncclProxyMsgQueryFd) {
    // remote main thread registers buffer into this rank, it querys rmtFd of this rank through UDS
    // and the rmtFd is returned unchanged back to remote main thread which will use rmtFd to call into
    // proxy service thread for buffer registration.
    INFO(NCCL_PROXY, "proxyUDSRecvReq::proxyQueryFd rank %d opId %p rmtFd %lld", hdr.rank, hdr.opId, (long long)rmtFd);
    return proxyQueryFd(proxyState, hdr.rank, hdr.opId, rmtFd);
  }

  return ncclInternalError;
}

// UDS fd handle support
void* ncclProxyServiceUDS(void* _args) {
  struct ncclProxyState* proxyState = (struct ncclProxyState*)_args;
  struct pollfd pollfds[1];

  // set the thread affinity before cudaSetDevice
  std::call_once(proxyCpusetOnceFlag, proxyCpusetOnceFunc);
  if (ncclOsCpuCount(proxyCpuset)) ncclOsSetAffinity(proxyCpuset);
  INFO(NCCL_INIT, "[Proxy Service UDS] Device %d CPU core %d", proxyState->cudaDev, ncclOsGetCpu());

  if (!CUDASUCCESS(cudaSetDevice(proxyState->cudaDev))) {
    ATTN("[Proxy Service UDS] Failed to set CUDA device %d", proxyState->cudaDev);
  }

  ncclIpcFd ipcFd;
  {
    if (ncclIpcSocketGetFd(&proxyState->ipcSock, &ipcFd) != ncclSuccess) {
      WARN("[Proxy Service UDS] Get listenSock fd fails");
      return NULL;
    }
    pollfds[0].fd = (decltype(pollfds[0].fd))ipcFd;
  }
  pollfds[0].events = POLLIN | POLLHUP;

  while (1) {
    /* never let proxy service thread blocks in poll, or it cannot receive abortFlag. */
    int ret;
#if defined(NCCL_OS_LINUX)
    do {
      ret = poll(pollfds, 1, 500);
    } while (ret < 0 && errno == EINTR);
    if (ret < 0) {
      WARN("[Proxy Service UDS] Poll failed: %s", strerror(errno));
      return NULL;
    }
#elif defined(NCCL_OS_WINDOWS)
    HANDLE hPipe = reinterpret_cast<HANDLE>(ipcFd);
    DWORD bytesAvail = 0;
    BOOL peekResult = PeekNamedPipe(hPipe, NULL, 0, NULL, &bytesAvail, NULL);
    if (!peekResult) {
      DWORD peekError = GetLastError();
      if (peekError == ERROR_BROKEN_PIPE || peekError == ERROR_PIPE_NOT_CONNECTED) break;
      ret = 0;
    } else {
      ret = (bytesAvail > 0) ? 1 : 0;
    }
    pollfds[0].revents = (ret > 0) ? POLLIN : 0;
    if (ret == 0) Sleep(500);
#endif

    // Check for stop/abort
    if (COMPILER_ATOMIC_LOAD(&proxyState->stop, std::memory_order_acquire) ||
        COMPILER_ATOMIC_LOAD(proxyState->abortFlag, std::memory_order_acquire)) {
      break;
    }

    if (pollfds[0].revents) {
      // A request was seen on the UDS fd
      proxyUDSRecvReq(proxyState, pollfds[0].fd);
    }
  }

  (void)ncclIpcSocketClose(&proxyState->ipcSock);
  INFO(NCCL_PROXY, "[Proxy Service UDS] exit: stop %d abortFlag %d", proxyState->stop,
       (int)COMPILER_ATOMIC_LOAD(proxyState->abortFlag, std::memory_order_acquire));
  return NULL;
}

ncclResult_t ncclProxyInit(struct ncclComm* comm, struct ncclSocket* sock, union ncclSocketAddress* peerAddresses,
                           uint64_t* peerAddressesUDS) {
  if (comm->sharedRes->proxyState != nullptr) {
    WARN("Proxy state is already initialized");
    return ncclInternalError;
  }
  comm->sharedRes->proxyState = new ncclProxyState{};
  comm->proxyState = comm->sharedRes->proxyState;
  comm->proxyState->refCount = 1;
  comm->proxyState->listenSock = sock;
  comm->proxyState->peerAddresses = peerAddresses;
  comm->proxyState->peerAddressesUDS = peerAddressesUDS;
  comm->proxyState->netAttr = NCCL_NET_ATTR_INIT;

  // UDS support
  NCCLCHECK(ncclIpcSocketInit(&comm->proxyState->ipcSock, comm->rank, peerAddressesUDS[comm->rank], comm->abortFlag));
  return ncclSuccess;
}

ncclResult_t ncclProxyCreate(struct ncclComm* comm) {
  /* proxyState is shared among parent comm and split comms. comm->proxyState->thread is
   * join()'d by commFree() in init.cc when the refCount reduces down to 0. */
  struct ncclProxyState* proxyState = comm->proxyState;
  if (proxyState->refCount == 1) {
    /* we have to make sure all following fields in comm have been initialized. */
    proxyState->comm = comm;
    proxyState->memManager = comm->memManager; // Set shared memory manager for proxy allocations
    proxyState->bufferPreparation = comm->context ? &comm->context->bufferPreparation : nullptr;
    proxyState->bufferManager = comm->context ? comm->context->bufferManager : nullptr;
    proxyState->tpRank = proxyState->dynamicPeers ? comm->peerIds[comm->rank] : comm->rank;
    proxyState->tpnRanks = comm->nRanks;
    proxyState->tpLocalnRanks = proxyState->dynamicPeers ? NCCL_MAX_LOCAL_RANKS : comm->localRanks;
    proxyState->cudaDev = comm->cudaDev;
    proxyState->abortFlag = comm->abortFlag;
    proxyState->p2pnChannels = comm->p2pnChannels;
    // The slot can outlive its first communicator. Each shared NET page must
    // admit the maximum SIMPLE step, even if its first user was a small DP group.
    proxyState->p2pChunkSize = proxyState->dynamicPeers ? comm->buffSizes[NCCL_PROTO_SIMPLE] / NCCL_STEPS
                                                       : comm->p2pChunkSize;
    proxyState->nChannels = comm->nChannels;
    proxyState->allocP2pNetLLBuffers = comm->allocP2pNetLLBuffers;
    proxyState->dmaBufSupport = comm->dmaBufSupport;
    proxyState->ncclNet = comm->ncclNet;
    proxyState->ncclCollNet = comm->ncclCollNet;
    proxyState->netContext = comm->netContext;
    proxyState->collNetContext = comm->collNetContext;
    proxyState->profilerContext = comm->profilerContext;
    proxyState->directMode = comm->directMode;
    memcpy(proxyState->buffSizes, comm->buffSizes, sizeof(comm->buffSizes));

    comm->proxyState->thread = std::thread(ncclProxyService, comm->proxyState);
    ncclSetThreadName(comm->proxyState->thread, "NCCL Service %2d", comm->cudaDev);

    // UDS support
    INFO(NCCL_PROXY, "UDS: Creating service thread comm %p rank %d", comm, comm->rank);
    comm->proxyState->threadUDS = std::thread(ncclProxyServiceUDS, comm->proxyState);
    ncclSetThreadName(comm->proxyState->threadUDS, "NCCL UDS Svc%2d", comm->cudaDev);
  }
  return ncclSuccess;
}

static ncclResult_t proxyCloseClient(ncclSocket* sock, ncclProxyOps* ops, void** mems, int nMems,
                                     ncclMemManager* manager) {
  ncclResult_t result = ncclSuccess;
  ncclSocketDescriptor fd;
  NCCLCHECK(ncclSocketGetFd(sock, &fd));
  if (ops->pool) NCCLCHECKIGNORE(ncclShmClose(ops->handle), result);
  for (int p = 0; p < nMems; ++p) {
    if (!mems[p]) continue;
    if (ncclCuMemEnable()) {
      NCCLCHECKIGNORE(ncclCuMemFreeImported(mems[p], manager), result);
    } else if (cudaIpcCloseMemHandle(mems[p]) != cudaSuccess && result == ncclSuccess) {
      result = ncclUnhandledCudaError;
    }
  }
  if (fd != NCCL_INVALID_SOCKET) {
    int type = ncclProxyMsgClose;
    (void)ncclSocketSend(sock, &type, sizeof(type));
    NCCLCHECKIGNORE(ncclSocketClose(sock), result);
  }
  return result;
}

// The remote service drains all connected clients before exiting. If the
// last common communicator goes away, keeping its registration socket open
// until an unrelated communicator is destroyed can deadlock that drain.
// Graph callbacks and registration RPCs for this comm have already drained.
static ncclResult_t proxyDropRegistrations(ncclComm* comm) {
  auto* state = comm->proxyState;
  if (!state->dynamicPeers || !comm->gproxyConn) return ncclSuccess;
  auto* fabric = state->fabric;
  std::lock_guard<std::mutex> guard(fabric->setupMutex);
  ncclResult_t result = ncclSuccess;
  for (int r = 0; r < comm->nRanks; ++r) {
    auto& reg = comm->gproxyConn[r];
    if (!reg.initialized) continue;
    auto* client = fabric->get(reg.tpRank);
    if (!client || !client->registrationUsers) continue;
    reg.initialized = false;
    if (--client->registrationUsers || client->transportClient) continue;
    // No progress queues or transport mappings can belong to this client.
    // Reset the closed socket so a later communicator can reconnect.
    NCCLCHECKIGNORE(proxyCloseClient(&client->sock, &client->ops, nullptr, 0, state->memManager), result);
    client->sock = {};
    NCCLCHECK(ncclSocketSetFd(NCCL_INVALID_SOCKET, &client->sock));
    INFO(NCCL_PROXY, "Closed idle registration client for peer %d", reg.tpRank);
  }
  return result;
}

ncclResult_t ncclProxyStop(struct ncclComm* comm) {
  ncclResult_t result = ncclSuccess;
  if (comm->proxyState) {
    struct ncclProxyState* sharedProxyState = comm->proxyState;
    if (COMPILER_ATOMIC_LOAD(comm->abortFlag, std::memory_order_acquire) != 0) {
      recordAbortedCommInProxyPools(sharedProxyState, comm->commHash != 0 ? comm->commHash : 1ULL);
    }

    NCCLCHECKIGNORE(proxyDropRegistrations(comm), result);
    if ((comm->proxyRefCountOld = ncclAtomicRefCountDecrement(&sharedProxyState->refCount)) == 0) {
      if (COMPILER_ATOMIC_LOAD(comm->abortFlag, std::memory_order_acquire) != 0) {
        COMPILER_ATOMIC_STORE(&sharedProxyState->serviceAbortFlag, 1u, std::memory_order_release);
      }
      if (COMPILER_ATOMIC_LOAD(comm->abortFlag, std::memory_order_acquire) == 0 && sharedProxyState->peerAddresses) {
        // We need to send a ncclProxyMsgStop message to our own proxy
        struct ncclSocket sock;
        int type = ncclProxyMsgStop;
        // Last releaser may have a completely different rank layout than the owner.
        const auto* self = sharedProxyState->dynamicPeers ? sharedProxyState->fabric->get(sharedProxyState->tpRank)
                                                         : nullptr;
        if (sharedProxyState->dynamicPeers && !self) return ncclInternalError;
        const auto* addr = self ? &self->endpoint.addr : sharedProxyState->peerAddresses + comm->topParentRanks[comm->rank];
        uint64_t magic = self ? self->endpoint.magic : comm->sharedRes->magic;
        NCCLCHECK(ncclSocketInit(&sock, addr, magic, ncclSocketTypeProxy, comm->abortFlag));
        if (ncclSocketConnect(&sock) == ncclSuccess) {
          (void)ncclSocketSend(&sock, &type, sizeof(int));
        }
        (void)ncclSocketClose(&sock);
      }

      if (sharedProxyState->dynamicPeers) {
        for (auto* page = sharedProxyState->fabric->pages.load(); page; page = page->next) {
          uint64_t ready = page->ready.load();
          for (int i = 0; i < kProxyPeerPageSize; ++i) {
            if (!(ready & (1ULL << i))) continue;
            auto& client = page->peers[i];
            NCCLCHECKIGNORE(proxyCloseClient(&client.sock, &client.ops, client.sharedDevMems, kProxyMemPages,
                                             sharedProxyState->memManager), result);
          }
        }
      } else if (sharedProxyState->peerSocks) {
        for (int i = 0; i < sharedProxyState->peerArraySize; ++i) {
          NCCLCHECKIGNORE(proxyCloseClient(sharedProxyState->peerSocks + i, sharedProxyState->proxyOps + i,
                                           sharedProxyState->sharedDevMems + i, 1, sharedProxyState->memManager), result);
        }
      }
      // Now we notify proxy service and UDS thread to exit.
      COMPILER_ATOMIC_STORE(&comm->proxyState->stop, 1, std::memory_order_release);
    }
  }

  return result;
}

ncclResult_t ncclProxyDestroy(struct ncclComm* comm) {
  struct ncclProxyState* sharedProxyState = comm->sharedRes->proxyState;

  if (sharedProxyState) {
    if (sharedProxyState->refCount != 0) {
      WARN("Proxy state refCount is %d, expected 0", sharedProxyState->refCount);
      return ncclInternalError;
    }
    free(sharedProxyState->peerAddresses);
    free(sharedProxyState->peerAddressesUDS);
    free(sharedProxyState->peerSocks);
    free(sharedProxyState->proxyOps);
    free(sharedProxyState->sharedDevMems);
    delete sharedProxyState->fabric;
    expectedProxyResponseFree(sharedProxyState);
    delete sharedProxyState;
  }
  return ncclSuccess;
}
