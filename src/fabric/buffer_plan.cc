// SPDX-License-Identifier: Apache-2.0
#include "comm.h"
#include "transport.h"
#include "fabric/buffer_plan.h"

// Compile each actual edge on the first scheduler traversal, before
// finishPlan. Fixed slots use the table already indexed by channel, peer,
// direction, connection index and protocol. Do not allocate a second table,
// replay the proxy walk, or republish a pointer on a live connector.
bool ncclBufferPlanBindEdge(ncclComm* comm, ncclKernelPlan* plan, const ncclConnector* c, const ncclProxyOp* op,
                            int peer, bool send, int index) {
  bool fixed = false;
  if (op->protocol == NCCL_PROTO_SIMPLE && index == 0 && peer < comm->nRanks &&
      c->transportComm == (send ? &p2pTransport.send : &p2pTransport.recv)) {
    const auto& channel = comm->channels[op->channelId];
#ifdef NCCL_P2P_CREDITS
    if (!send && channel.ringRecvSlots && peer == channel.ring.prev && op->coll != ncclFuncAllGatherV &&
        (op->pattern == ncclPatternRing || op->pattern == ncclPatternRingTwice ||
         op->pattern == ncclPatternPipelineFrom || op->pattern == ncclPatternPipelineTo))
      plan->buffers.dynamicRecv |= uint64_t(1) << op->channelId;
#endif
    if (!ncclP2pCheckFixedBuffer(c, comm->buffSizes[NCCL_PROTO_SIMPLE], &fixed) ||
        (fixed && (!channel.devPeersHostPtr || !channel.devPeersHostPtr[peer]))) {
      WARN("Invalid fixed SIMPLE slot for op %llu channel %d peer %d send %d",
           (unsigned long long)op->opCount, int(op->channelId), peer, int(send));
      return false;
    }
  }
  plan->buffers.edge(op->channelId, send, fixed);
  return true;
}

void ncclBufferPlanReport(const ncclComm* comm, const ncclKernelPlan* plan) {
  const auto& b = plan->buffers;
  const char* route = b.route == ncclBufferRma ? "rma" : b.route == ncclBufferCe ? "ce" :
    b.route == ncclBufferGinRail ? "gin-rail" : b.route == ncclBufferGinDirect ? "gin-direct" :
    b.route == ncclBufferGenk ? "genk" : b.route == ncclBufferSymmetric ? "symmetric" : "connectors";
  INFO(NCCL_ALLOC, "BufferPlan rank=%d graph=%d route=%s channels=%llx edges=%u fixed=%u reg=%x protocols=%x "
       "recv=%llx send=%llx native=%llx registered=%llx",
       comm->rank, int(plan->persistent), route, (unsigned long long)plan->channelMask,
       b.edges, b.fixed, unsigned(b.registration), unsigned(b.protocols),
       (unsigned long long)b.fixedChannels[0], (unsigned long long)b.fixedChannels[1],
       (unsigned long long)b.nativeChannels, (unsigned long long)b.registeredChannels);
}


#ifdef NCCL_BUFFER_PLAN_TRACE
#include "alloc.h"
#include "param.h"
#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <new>
#include <tuple>
#include <unistd.h>

namespace {
enum Path : uint8_t { Other, P2pWrite, P2pRead, Net };
const char* const names[] = {"other", "p2pw", "p2pr", "net"};

struct Edge {
  uint64_t op;
  int peer, block;
  uint8_t channel, send, index, protocol, reg;
  Path path;
  auto key() const { return std::make_tuple(channel, peer, index); }
  bool candidate() const { return path == P2pWrite && !send && protocol == NCCL_PROTO_SIMPLE; }
};

struct Schedule {
  uint64_t mask;
  const char* kind;
  unsigned first, n, blocks;
  bool persistent;
};
} // namespace

// One bounded ledger per communicator. Only the thread building this comm's
// plan writes host entries. Never retain a pointer to a reclaimed kernel plan.
struct ncclBufferTrace {
  static constexpr unsigned maxPlans = 32768, maxEdges = 1u << 18;
  unsigned plans = 0, edges = 0, dropped = 0;
  bool building = false, dumped = false;
  ncclBufferGpuTrace* gpu = nullptr;
  Schedule schedules[maxPlans];
  Edge demands[maxEdges];
};

void ncclBufferTraceInit(ncclComm* comm, ncclKernelComm* kernel, cudaStream_t stream) {
  const char* dir = ncclGetEnv("NCCL_BUFFER_PLAN_TRACE_DIR");
  if (!dir || !dir[0]) return;
  if (!comm->bufferTrace) {
    std::unique_ptr<ncclBufferTrace> t(new (std::nothrow) ncclBufferTrace);
    if (!t) {
      WARN("Cannot allocate buffer plan trace");
      return;
    }
    // Device-only scratch for diagnostic events. Never aliases transport storage.
    ncclResult_t result = ncclCudaCallocAsync(&t->gpu, 1, stream, comm->memManager);
    if (t->gpu) ncclCommPushCudaFree(comm, t->gpu);
    if (result != ncclSuccess) {
      WARN("Cannot allocate device trace, buffer diagnostics disabled");
      return;
    }
    comm->bufferTrace = t.release();
  }
  kernel->bufferTrace = comm->bufferTrace->gpu;
}

void ncclBufferPlanBegin(ncclComm* comm, ncclKernelPlan* plan) {
  auto* t = comm->bufferTrace;
  if (!t) return;
  if (t->building || t->plans == t->maxPlans) {
    ++t->dropped;
    t->building = false;
    return;
  }
  t->building = true;
  t->schedules[t->plans] = {0, "incomplete", t->edges, 0, 0, plan->persistent};
  plan->bufferPlanId = ++t->plans;
}

void ncclBufferPlanObserve(ncclComm* comm, const ncclConnector* c, const ncclProxyOp* op, int peer, bool send,
                           int index) {
  auto* t = comm->bufferTrace;
  if (!t || !t->building) return;
  if (t->edges == t->maxEdges) {
    ++t->dropped;
    return;
  }
  Path path = Other;
  if (c->transportComm == (send ? &netTransport.send : &netTransport.recv)) {
    path = Net;
  } else if (c->transportComm == (send ? &p2pTransport.send : &p2pTransport.recv)) {
    if (c->conn.flags & NCCL_P2P_READ) path = P2pRead;
    if ((c->conn.flags & NCCL_P2P_WRITE) && c->conn.ptrExchange && !c->conn.connFifo) path = P2pWrite;
  }
  t->demands[t->edges++] = {op->opCount, peer, -1, op->channelId, uint8_t(send), uint8_t(index),
                            op->protocol, op->reg, path};
}

void ncclBufferPlanEnd(ncclComm* comm, const ncclKernelPlan* plan) {
  auto* t = comm->bufferTrace;
  if (!t || !t->building) return;
  t->building = false;
  Schedule& s = t->schedules[t->plans - 1];
  s.kind = plan->isRma ? "rma" : plan->isCeColl ? "ce" : plan->isSymColl ? "sym" : "normal";
  s.mask = plan->channelMask;
  s.n = t->edges - s.first;
  // The candidate layout assumes distinct receive edges can overlap. Pack
  // channel/peer/index tuples across the entire plan, never separately per work.
  // This is a hypothetical local layout only. Do not update conn.buffs.
  Edge* begin = t->demands + s.first;
  Edge* end = std::partition(begin, begin + s.n, [](const Edge& e) { return e.candidate(); });
  std::sort(begin, end, [](const Edge& a, const Edge& b) { return a.key() < b.key(); });
  for (Edge* e = begin; e != end; ++e) {
    if (e == begin || e->key() != (e - 1)->key()) ++s.blocks;
    e->block = int(s.blocks - 1);
  }
}

void ncclBufferTraceDump(ncclComm* comm) {
  auto* t = comm->bufferTrace;
  if (!t || t->dumped) return;
  t->dumped = true;
  const char* dir = ncclGetEnv("NCCL_BUFFER_PLAN_TRACE_DIR");
  if (!dir || !dir[0]) return;
  std::unique_ptr<ncclBufferGpuTrace> gpu(new (std::nothrow) ncclBufferGpuTrace);
  if (!gpu || ncclCudaMemcpy(gpu.get(), t->gpu, 1) != ncclSuccess) {
    WARN("Could not read buffer access trace");
    return;
  }
  char path[4096];
  int n = snprintf(path, sizeof(path), "%s/plan-XXXXXX", dir);
  if (n < 0 || size_t(n) >= sizeof(path)) return;
  int fd = mkstemp(path);
  FILE* out = fd < 0 ? nullptr : fdopen(fd, "w");
  if (!out) {
    if (fd >= 0) close(fd);
    WARN("Could not open buffer plan trace");
    return;
  }
  unsigned events = gpu->count < gpu->capacity ? gpu->count : gpu->capacity;
  unsigned runs = gpu->runs < gpu->capacity ? gpu->runs : gpu->capacity;
  unsigned dropped = t->dropped + t->building + (gpu->count - events) + (gpu->runs - runs);
  fprintf(out, "M,%d,%" PRIu64 ",%u,%u,%u,%u,%d,%d,%d,%u\n", comm->cudaDev, comm->commHash, t->plans, t->edges,
          events, dropped, comm->buffSizes[NCCL_PROTO_SIMPLE], comm->rank, comm->nRanks, runs);
  for (unsigned i = 0; i < t->plans; ++i) {
    const Schedule& s = t->schedules[i];
    fprintf(out, "P,%u,%s,%" PRIu64 ",%d,%u,%u\n", i + 1, s.kind, s.mask, int(s.persistent), s.n, s.blocks);
    for (unsigned j = 0; j < s.n; ++j) {
      const Edge& e = t->demands[s.first + j];
      int bytes = e.candidate() ? comm->buffSizes[NCCL_PROTO_SIMPLE] : 0;
      fprintf(out, "E,%u,%" PRIu64 ",%d,%d,%d,%d,%s,%d,%d,%d,%d\n", i + 1, e.op, e.channel, e.peer,
              e.send, e.index, names[e.path], e.protocol, e.reg, bytes, e.block);
    }
  }
  for (unsigned i = 0; i < events; ++i) {
    const ncclBufferAccess& e = gpu->events[i];
#ifdef NCCL_P2P_CREDITS
    fprintf(out, "G,%u,%d,%d,%d,%d,%d,%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 "\n",
            unsigned(e.plan), e.channel, e.peer, e.send, e.index, e.paths, e.first, e.last, e.grant, e.grantEnd,
            e.creditEnd);
#else
    fprintf(out, "G,%u,%d,%d,%d,%d,%d,%" PRIu64 ",%" PRIu64 "\n", unsigned(e.plan), e.channel, e.peer,
            e.send, e.index, e.paths, e.first, e.last);
#endif
  }
  for (unsigned i = 0; i < runs; ++i) {
    const ncclBufferFifoSteps& s = gpu->steps[i];
    fprintf(out, "S,%u,%" PRIu64 ",%" PRIu64 "\n", s.event, s.first, s.first + s.count);
  }
  int failed = ferror(out);
  if (fclose(out) || failed || dropped) WARN("Incomplete buffer plan trace");
#ifdef NCCL_P2P_CREDITS
  // Preserve the existing plan schema. W.event indexes the zero-based G
  // records in the plan with this communicator hash and rank.
  if (events) {
    n = snprintf(path, sizeof(path), "%s/wait-XXXXXX", dir);
    if (n < 0 || size_t(n) >= sizeof(path)) return;
    fd = mkstemp(path);
    out = fd < 0 ? nullptr : fdopen(fd, "w");
    if (!out) {
      if (fd >= 0) close(fd);
      WARN("Could not open buffer wait trace");
      return;
    }
    fprintf(out, "M,%" PRIu64 ",%d,%u,%u\n", comm->commHash, comm->rank, events, dropped);
    for (unsigned i = 0; i < events; ++i) {
      const auto& w = gpu->waits[i];
      fprintf(out, "W,%u,%u,%u,%u,%" PRIu64 ",%u,%u,%" PRIu64 "\n", i, w.checks, w.firstMiss,
              w.firstPolls, w.firstNs, w.laterMisses, w.laterPolls, w.laterNs);
    }
    failed = ferror(out);
    if (fclose(out) || failed || dropped) WARN("Incomplete buffer wait trace");
  }
  if (gpu->aliasCount) {
    // Keep the historical plan format unchanged. Join on communicator,
    // receiver, plan, channel and logical step, never on a virtual address.
    n = snprintf(path, sizeof(path), "%s/alias-XXXXXX", dir);
    if (n < 0 || size_t(n) >= sizeof(path)) return;
    fd = mkstemp(path);
    out = fd < 0 ? nullptr : fdopen(fd, "w");
    if (!out) {
      if (fd >= 0) close(fd);
      WARN("Could not open alias trace");
      return;
    }
    fprintf(out, "M,%" PRIu64 ",%d,%u,%d\n", comm->commHash, comm->rank, gpu->aliasCount,
            comm->buffSizes[NCCL_PROTO_SIMPLE]);
    for (unsigned i = 0; i < gpu->aliasCount && i < gpu->capacity; ++i) {
      const auto& a = gpu->aliasSpans[i];
      const auto& c = comm->channels[a.channel];
      fprintf(out, "A,%d,%d,%d,%" PRIu64 ",%zu,%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 "\n",
              a.plan, a.channel, c.ringSource, c.ringRecvPage,
              c.ringOffset + size_t(a.slot) * comm->buffSizes[NCCL_PROTO_SIMPLE],
              a.begin, a.end, a.firstStep, a.endStep);
    }
    failed = ferror(out);
    if (fclose(out) || failed || gpu->aliasCount > gpu->capacity) WARN("Incomplete alias trace");
  }
#endif
}

void ncclBufferTraceFree(ncclComm* comm) {
  delete comm->bufferTrace;
  comm->bufferTrace = nullptr;
}
#endif
