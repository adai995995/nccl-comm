/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *************************************************************************/
#include "fabric/ownership.h"
#include "fabric/buffer_manager.h"
#include <cinttypes>
#include "bootstrap.h"
#include "comm.h"
#include "param.h"
#include "proxy.h"
#include "transport.h"
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <unordered_map>
#include <vector>

NCCL_PARAM(FabricTrack, "FABRIC_TRACK", 0);
NCCL_PARAM(FabricReclaim, "FABRIC_RECLAIM", 0);

namespace {
// The pointer denotes one (execution group, channel, physical peer, direction,
// connIndex). Peer pages don't move. Peer IDs and pointers are never sent.
using Edge = ncclResourceRegistry::Edge;
struct Users {
  unsigned count = 0;
  bool retiring = false;
  bool pinned = false;
};
} // namespace

struct ncclFabricLedger {
  std::mutex mutex;
  std::condition_variable changed;
  std::unordered_map<ncclConnector*, Users> users;
  std::atomic<uint64_t> submitEpoch{0};
};

void ncclFabricOfferReclaim(ncclPeerInfo* info) {
  info->fabricReclaim = ncclParamFabricReclaim() == 1;
}

// Called under fabricMutex when the slot maps a new communicator.
ncclResult_t ncclFabricInitLedger(ncclComm* comm) {
  if (!ncclParamFabricTrack() && !ncclParamFabricReclaim()) return ncclSuccess;
  auto& ledger = comm->sharedRes->fabricLedger;
  if (!ledger) NEW_NOTHROW(ledger, ncclFabricLedger);
  bool enabled = true;
  for (int r = 0; r < comm->nRanks; r++) enabled &= comm->peerInfo[r].fabricReclaim;
  comm->fabricReclaim = enabled;
  return ncclSuccess;
}

void ncclFabricDeleteLedger(ncclSharedResources* shared) {
  delete shared->fabricLedger;
  shared->fabricLedger = nullptr;
}

// Claim even when connected/hasSeen short-circuits setup. Multiple algorithms
// of one communicator using the same edge contribute only one reference.
void ncclFabricUse(ncclComm* comm, int channel, int peer, bool send, int index) {
  auto* ledger = comm->sharedRes->fabricLedger;
  auto* p = comm->channels[channel].peers[peer];
  auto* conn = (send ? p->send : p->recv) + index;
  // The optional reclaim ledger serializes a retiring connector with reuse.
  // It alone maintains counts. All paths share the same set of dependencies.
  std::unique_lock<std::mutex> lock;
  if (ledger) {
    lock = std::unique_lock<std::mutex>(ledger->mutex);
    ledger->changed.wait(lock, [&] { return !ledger->users[conn].retiring; });
  }
  const int id = comm->peerIds ? comm->peerIds[peer] : comm->topParentRanks[peer];
  if (!comm->context->resourceRegistry.use(comm->registryEntry.row.localId, conn,
                                          Edge{peer, channel, send, index, id}) || !ledger) return;
  auto& u = ledger->users[conn];
  ++u.count;
  INFO(NCCL_ALLOC, "FABRIC_USE comm=%p slot=%p connector=%p channel=%d peer=%d dir=%s index=%d hit=%d users=%u",
       comm, comm->sharedRes, conn, channel, comm->peerIds[peer], send ? "send" : "recv", index, conn->connected, u.count);
}

// A host submission hint only. CUDA Graph replay need not pass through here.
void ncclFabricSubmitted(ncclComm* comm) {
  auto* ledger = comm->sharedRes->fabricLedger;
  COMPILER_ATOMIC_STORE(&comm->fabricLastSubmit, 1 + ledger->submitEpoch.fetch_add(1, std::memory_order_relaxed),
                        std::memory_order_relaxed);
}

namespace {
struct Candidate {
  ncclConnector* conn;
  Edge edge;
  int transport;
};
struct Proposal {
  int peer;
  unsigned char channel, send, index, transport;
};

// Uncoordinated detach, abort or init failure must not make an edge
// reclaimable while asynchronous work from that comm might still exist.
void drop(ncclComm* comm, std::vector<Candidate>* candidates) {
  auto* ledger = comm->sharedRes->fabricLedger;
  std::lock_guard<std::mutex> lock(ledger->mutex);
  auto edges = comm->context->resourceRegistry.take(comm->registryEntry.row.localId);
  for (const auto& item : edges) {
    auto* conn = item.first;
    auto& u = ledger->users.at(conn);
    if (comm->context && comm->context->bufferManager && conn->proxyConn.sameProcess &&
        ncclDebugShouldLog(NCCL_LOG_INFO, NCCL_ALLOC, ncclDebugMask)) {
      uint64_t id = ncclBufferConnectionId(comm->context->bufferManager, conn->proxyConn.connection);
      if (id) INFO(NCCL_ALLOC, "BUFFER_USER comm=%" PRIu64 " allocation=%" PRIu64 " channel=%d peer=%d send=%d",
                   comm->commHash, id, item.second.channel, item.second.peer, int(item.second.send));
      if (!item.second.send && conn->transportComm == &p2pTransport.recv) {
        id = ncclBufferConnectionId(comm->context->bufferManager, ncclP2pSimpleOwner(conn));
        if (id) INFO(NCCL_ALLOC, "BUFFER_USER comm=%" PRIu64 " allocation=%" PRIu64
                     " channel=%d peer=%d send=0 protocol=SIMPLE", comm->commHash, id, item.second.channel,
                     item.second.peer);
      }
    }
    if (!candidates) u.pinned = true;
    --u.count;
    INFO(NCCL_ALLOC, "FABRIC_DROP comm=%p connector=%p proxyConn=%p users=%u pinned=%d",
         comm, conn, conn->proxyConn.connection, u.count, int(u.pinned));
    if (!u.count && !u.pinned && candidates) {
      u.retiring = true;
      candidates->push_back({conn, item.second, -1});
    }
  }
}

// Only dedicated NET and direct interprocess cuMem P2P have a supported
// teardown protocol. Keep shared NET, PXN, CE, and registered endpoints.
int eligible(ncclComm* comm, const Candidate& c) {
  auto* conn = c.conn;
  auto& pc = conn->proxyConn;
  if (comm->memManager && comm->memManager->released) return -1;
  if (!conn->connected || !conn->transportResources || !pc.initialized || !pc.sameProcess || !pc.connection ||
      pc.tpRank != comm->proxyState->tpRank || comm->regCache.population) return -1;
  bool send = c.edge.send;
  if (conn->transportComm == (send ? &p2pTransport.send : &p2pTransport.recv) && ncclP2pCanRelease(conn))
    return TRANSPORT_P2P;
  if (conn->transportComm == (send ? &netTransport.send : &netTransport.recv) && ncclNetCanRelease(conn, send))
    return TRANSPORT_NET;
  return -1;
}

// Opt-in collective finalize only. Even ranks without candidates participate.
// Never infer remote idleness from a local stream query. Do not hold any
// slot mutex across bootstrap, proxy RPCs or CUDA calls.
ncclResult_t releaseAgreed(ncclComm* comm, std::vector<Candidate>& candidates, int* released) {
  int rank = comm->rank;
  std::vector<int> counts(comm->nRanks);
  for (auto& c : candidates) {
    c.transport = eligible(comm, c);
    if (c.transport == TRANSPORT_NET) {
      ncclResult_t res = ncclProxyDrainConnection(comm, &c.conn->proxyConn);
      if (res != ncclSuccess) {
        INFO(NCCL_ALLOC, "FABRIC_RETAIN connector=%p proxy drain failed rc=%d", c.conn, int(res));
        c.transport = -1;
      }
    }
    if (c.transport >= 0) ++counts[rank];
  }
  NCCLCHECK(bootstrapAllGather(comm->bootstrap, counts.data(), sizeof(int)));
  size_t width = *std::max_element(counts.begin(), counts.end());
  // Bound host workspace for very large sparse jobs. Retaining is always safe.
  if (!width || width > (64u << 20) / sizeof(Proposal) / comm->nRanks) return ncclSuccess;
  std::vector<Proposal> all(width * comm->nRanks);
  auto* out = all.data() + rank * width;
  for (const auto& c : candidates) {
    if (c.transport < 0) continue;
    const Edge& e = c.edge;
    *out++ = {e.peer, (unsigned char)e.channel, (unsigned char)e.send, (unsigned char)e.index,
              (unsigned char)c.transport};
  }
  NCCLCHECK(bootstrapAllGather(comm->bootstrap, all.data(), int(width * sizeof(Proposal))));
  ncclResult_t result = ncclSuccess;
  for (auto& c : candidates) {
    if (c.transport < 0) continue;
    const Edge& e = c.edge;
    const auto* begin = all.data() + e.peer * width;
    const auto* end = begin + counts[e.peer];
    if (std::none_of(begin, end, [&](const Proposal& p) {
      return p.peer == rank && p.channel == e.channel && p.send != e.send &&
             p.index == e.index && p.transport == c.transport;
    })) continue;

    auto* conn = c.conn;
    // Both ends have drained. Existing cuMem imports retain the backing
    // until unmapped. Do not return a B1 page until its last slice is gone.
    auto* proxyConnection = conn->proxyConn.connection;
    ncclResult_t res = conn->transportComm->free(comm, conn);
    if (res == ncclSuccess) res = ncclProxyReleaseConnection(comm, &conn->proxyConn);
    INFO(NCCL_ALLOC, "FABRIC_RELEASE comm=%p connector=%p proxyConn=%p transport=%d channel=%d peer=%d dir=%s index=%d rc=%d",
         comm, conn, proxyConnection, c.transport, e.channel, comm->peerIds[e.peer],
         e.send ? "send" : "recv", e.index, int(res));
    // Invalidate even on partial failure. A new setup copies the entire
    // ncclConnInfo to this stable device address before any subsequent use.
    comm->context->resourceRegistry.disconnect(conn);
    *conn = {};
    if (res == ncclSuccess) ++*released;
    else result = res;
  }
  return result;
}
} // namespace

void ncclFabricForget(ncclComm* comm) {
  if (comm->sharedRes && comm->sharedRes->fabricLedger) drop(comm, nullptr);
  else if (comm->context) comm->context->resourceRegistry.take(comm->registryEntry.row.localId);
  comm->fabricReclaim = false;
}

ncclResult_t ncclFabricFinalizeEdges(ncclComm* comm, bool drained) {
  auto* ledger = comm->sharedRes->fabricLedger;
  if (!ledger) {
    // Finalize retires the same dependencies with tracing and reclaim off.
    comm->context->resourceRegistry.take(comm->registryEntry.row.localId);
    return ncclSuccess;
  }
  std::vector<Candidate> candidates;
  drop(comm, drained ? &candidates : nullptr);
  int released = 0;
  ncclResult_t res = comm->fabricReclaim ? releaseAgreed(comm, candidates, &released) : ncclSuccess;
  {
    std::lock_guard<std::mutex> lock(ledger->mutex);
    for (auto& c : candidates) ledger->users.erase(c.conn);
  }
  ledger->changed.notify_all();
  INFO(NCCL_INIT | NCCL_ALLOC, "FABRIC_FINALIZE comm=%p rank=%d lastSubmit=%llu unused=%zu released=%d rc=%d",
       comm, comm->rank, (unsigned long long)comm->fabricLastSubmit, candidates.size(), released, int(res));
  return res;
}
