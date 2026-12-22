// SPDX-License-Identifier: Apache-2.0
#include "comm.h"
#include "transport.h"
#include "fabric/buffer_plan.h"
#include "fabric/buffer_pool.h"

// Compile each actual edge on the first scheduler traversal, before
// finishPlan. Fixed slots use the table already indexed by channel, peer,
// direction, connection index and protocol. Do not allocate a second table,
// replay the proxy walk, or republish a pointer on a live connector.
bool ncclBufferPlanBindEdge(ncclComm* comm, ncclKernelPlan* plan, ncclConnector* c, const ncclProxyOp* op,
                            int peer, bool send, int index) {
  bool fixed = false;
  const bool ring = op->pattern == ncclPatternRing || op->pattern == ncclPatternRingTwice ||
                    op->pattern == ncclPatternPipelineFrom || op->pattern == ncclPatternPipelineTo;
  if (op->protocol == NCCL_PROTO_SIMPLE && index == 0 && peer < comm->nRanks &&
      c->transportComm == (send ? &p2pTransport.send : &p2pTransport.recv)) {
    const auto& channel = comm->channels[op->channelId];
    if (!ncclP2pCheckFixedBuffer(c, comm->buffSizes[NCCL_PROTO_SIMPLE], &fixed) ||
        (fixed && (!channel.devPeersHostPtr || !channel.devPeersHostPtr[peer]))) {
      WARN("Invalid fixed SIMPLE slot for op %llu channel %d peer %d send %d",
           (unsigned long long)op->opCount, int(op->channelId), peer, int(send));
      return false;
    }
  }
  auto& bindings = plan->buffers.bindings;
  if (bindings.seq) {
    if (!bindings.last || bindings.last->used == ncclBufferBindingBlock::capacity)
      bindings.append(ncclMemoryStackAlloc<ncclBufferBindingBlock>(&comm->memScoped));
    auto& b = bindings.last->entries[bindings.last->used++];
    b.connector = c;
    b.work = op->opCount;
    b.channel = op->channelId;
    b.peer = peer;
    b.send = send;
    b.index = index;
    b.protocol = op->protocol;
    b.kind = ncclResourceRegistry::Unknown;
    const bool net = c->transportComm == (send ? &netTransport.send : &netTransport.recv);
    // LL128 has a stable address from setup. Back it before the first
    // matching edge, including capture. Replay does not walk the plan.
    if (net && !index && op->protocol == NCCL_PROTO_LL128 && ncclNetEnsureLl128(c, send) != ncclSuccess) {
      WARN("Could not prepare LL128 FIFO channel %d peer %d send %d", b.channel, peer, send);
      return false;
    }
    // NET SIMPLE direct registration bypasses the transport FIFO. IPC
    // registration alone is insufficient evidence of a bypass.
    if (net && op->protocol == NCCL_PROTO_SIMPLE && op->reg && (index == 1 || (ring && op->ringAlgo)))
      b.type = ncclBufferBinding::User;
    else if (net && op->protocol == NCCL_PROTO_SIMPLE && !op->reg &&
             (b.arena = send ? ncclNetSendArena(c) : ncclNetRecvArena(c)) != nullptr) {
      b.type = ncclBufferBinding::Pooled;
      b.bytes = comm->buffSizes[NCCL_PROTO_SIMPLE];
    } else if (!net && c->transportComm != (send ? &p2pTransport.send : &p2pTransport.recv))
      b.type = ncclBufferBinding::Native;
    // Check the actual selected protocol against the published view.
    // An untracked bank is fine. A missing staging FIFO is not.
    if (net && index == 0 && b.type != ncclBufferBinding::User &&
        (op->protocol >= NCCL_NUM_PROTOCOLS || !c->conn.buffs[op->protocol])) {
      WARN("No NET FIFO for protocol %d channel %d peer %d send %d",
           int(op->protocol), int(op->channelId), peer, int(send));
      return false;
    }
  }
  plan->buffers.edge(op->channelId, send, fixed);
  return true;
}

// Called once before queue publication. Do not infer device completion
// from host submission. NET tickets are handled at execution, including on replay.
bool ncclBufferPlanResolve(ncclComm* comm, ncclKernelPlan* plan) {
  auto& bindings = plan->buffers.bindings;
  comm->context->resourceRegistry.resolveBindings(bindings.local, bindings.first);
  ncclBufferFifoCheck check = {};
  // Preflight a single work's demand. Queued works reuse capacity. This
  // is a floor only: actual overlap is determined by the progress owners.
  // Keep one arena per direction on the stack. Only mixed access modes
  // within a direction need extra scratch storage.
  struct Demand {
    ncclBufferArena* arena;
    uint64_t work;
    unsigned count, peak;
    Demand* next;
  } first[2] = {};
  for (auto* block = bindings.first; block; block = block->next) {
    for (unsigned i = 0; i < block->used; ++i) {
      auto& b = block->entries[i];
      const bool fixedNet = b.kind == ncclResourceRegistry::NetPool || b.kind == ncclResourceRegistry::NetSendPool;
      if (fixedNet) {
        if (b.send != (b.kind == ncclResourceRegistry::NetSendPool) ||
            b.protocol != NCCL_PROTO_SIMPLE || b.bytes != size_t(comm->buffSizes[NCCL_PROTO_SIMPLE]) ||
            !check.accept(b)) return false;
      } else if (b.type == ncclBufferBinding::Pooled) {
        auto* d = &first[b.send];
        while (d->arena && d->arena != b.arena) {
          if (!d->next) d->next = ncclMemoryStackAlloc<Demand>(&comm->memScoped);
          d = d->next;
        }
        d->arena = b.arena;
        if (d->work != b.work) { d->work = b.work; d->count = 0; }
        if (++d->count > d->peak) d->peak = d->count;
      }
      if (fixedNet || b.type == ncclBufferBinding::Pooled) {
        if (b.send) ++bindings.tx;
        else ++bindings.rx;
      }
      bindings.count(b);
    }
  }
  for (auto& list : first)
    for (auto* d = &list; d && d->arena; d = d->next)
      if (ncclPoolPrepare(d->arena, d->peak) != ncclSuccess) return false;
  // Append-only blocks are scoped to ncclGroupEnd. Eager kernels already
  // use published device tables. Keep the summary but drop scratch.
  if (!plan->persistent) bindings.first = bindings.last = nullptr;
  return true;
}

// Promote graph plans only once a destructor owns them. A failed capture
// before that point leaves no persistent allocations or outstanding leases.
void ncclBufferPlanPersist(ncclComm* comm, ncclKernelPlan* plan) {
  auto& bindings = plan->buffers.bindings;
  auto* source = bindings.first;
  bindings.first = bindings.last = nullptr;
  bindings.retained = true;
  for (; source; source = source->next) {
    auto* copy = ncclMemoryPoolAlloc<ncclBufferBindingBlock>(&comm->memPool_ncclBufferBindings, &comm->memPermanent);
    *copy = *source;
    copy->next = nullptr;
    for (unsigned i = 0; i < copy->used; ++i) copy->entries[i].sameWork = nullptr;
    bindings.append(copy);
  }
}

void ncclBufferPlanRelease(ncclComm* comm, ncclKernelPlan* plan) {
  auto& bindings = plan->buffers.bindings;
  if (!bindings.retained) return;
  bindings.retained = false;
  while (bindings.first) {
    auto* b = bindings.first;
    bindings.first = b->next;
    ncclMemoryPoolFree(&comm->memPool_ncclBufferBindings, b);
  }
  bindings.last = nullptr;
}

void ncclBufferPlanReport(const ncclComm* comm, const ncclKernelPlan* plan) {
  const auto& b = plan->buffers;
  const char* route = b.route == ncclBufferRma ? "rma" : b.route == ncclBufferCe ? "ce" :
    b.route == ncclBufferGinRail ? "gin-rail" : b.route == ncclBufferGinDirect ? "gin-direct" :
    b.route == ncclBufferGenk ? "genk" : b.route == ncclBufferSymmetric ? "symmetric" : "connectors";
  const auto& ids = b.bindings;
  if (ids.seq) {
    INFO(NCCL_ALLOC, "DEVICE_PLAN local=%llu resource=%llu seq=%llu graph=%d route=%s edges=%u "
         "ranges=%u candidates=%u user=%u unknown=%u native=%u tx=%u rx=%u work=%u nvls=%u collnet=%u p2p=%u",
         (unsigned long long)ids.local, (unsigned long long)ids.resource, (unsigned long long)ids.seq,
         int(plan->persistent), route, b.edges, ids.ranges, ids.pooled, ids.user, ids.unknown,
         ids.native, ids.tx, ids.rx, ids.work, ids.nvls, ids.collnet, ids.p2p);
  }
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
#ifdef NCCL_BUFFER_FOOTPRINT_TRACE
  // The host address of a multicast window is not another allocation.
  // This format covers independent comms. Refuse shared-parent accounting
  // in the reader rather than charging the same segment to each child.
  size_t credit = 0, data = 0, fifo = 0;
  int channels = 0, heads = 0, refs = 0;
#if CUDART_VERSION >= 12010
  if (auto* r = comm->nvlsResources) {
    credit = r->creditUc.size;
    data = r->dataUc.size;
    channels = r->nChannels;
    heads = r->nHeads;
    fifo = size_t(r->chunkSize) * NCCL_STEPS;
    refs = r->refCount;
  }
#endif
  fprintf(out, "V,%d,%zu,%zu,%zu,%d,%d,%zu,%d,%d\n", int(getpid()), sizeof(*gpu), credit, data,
          channels, heads, fifo, refs, comm->node);
#endif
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
    fprintf(out, "G,%u,%d,%d,%d,%d,%d,%" PRIu64 ",%" PRIu64 "\n", unsigned(e.plan), e.channel, e.peer,
            e.send, e.index, e.paths, e.first, e.last);
  }
  for (unsigned i = 0; i < runs; ++i) {
    const ncclBufferFifoSteps& s = gpu->steps[i];
    fprintf(out, "S,%u,%" PRIu64 ",%" PRIu64 "\n", s.event, s.first, s.first + s.count);
  }
  int failed = ferror(out);
  if (fclose(out) || failed || dropped) WARN("Incomplete buffer plan trace");
}

void ncclBufferTraceFree(ncclComm* comm) {
  delete comm->bufferTrace;
  comm->bufferTrace = nullptr;
}
#endif
