// SPDX-License-Identifier: Apache-2.0
// Internal P2P setup helpers. Included after PoolSetup in p2p.cc.
#ifndef NCCL_TRANSPORT_P2P_ALIAS_H_
#define NCCL_TRANSPORT_P2P_ALIAS_H_

#include "fabric/channel_slab.h"

// Imports and owned pages survive individual communicators. Their handles
// must remain stable across suspend/resume of a subset of the participants.
struct ncclP2pAliasPool {
  struct Page {
    uint64_t id;
    ncclP2pBuff descriptor;
    ncclP2pSimplePage* storage;
    unsigned long long* leases; // One bit per full FIFO, local to the receiving GPU.
  };
  struct View {
    int peer;
    uint64_t id;
    ncclP2pSimplePage* storage;
  };
  std::vector<Page> pages;
  std::vector<View> views;
};

namespace {
struct AliasOffer {
  uint64_t channels;
  uint32_t count;
  // Explicit page and slice ordinals. Neither endpoint derives an offset
  // from its rank, channel number or the other peer's channel mask.
  uint8_t page[MAXCHANNELS], slice[MAXCHANNELS];
  struct Export {
    uint64_t id;
    ncclP2pBuff descriptor;
  } exports[MAXCHANNELS];

  void add(int channel, const ncclP2pAliasPool::Page& p, unsigned index) {
    unsigned i = 0;
    while (i < count && exports[i].id != p.id) ++i;
    if (i == count) exports[count++] = {p.id, p.descriptor};
    channels |= 1ULL << channel;
    page[channel] = i;
    slice[channel] = index;
  }
};

static void destroyAliases(ncclComm* comm) {
  auto*& pool = comm->sharedRes->p2pAliasPool;
  if (!pool) return;
  for (auto& v : pool->views) {
    ncclCuMemFreeImported(v.storage->base, comm->memManager);
    free(v.storage);
  }
  for (auto& p : pool->pages) {
    if (p.leases) (void)ncclControlSlabFreeDev(comm->context, p.leases, comm->memManager);
    releaseSimplePage(comm, p.storage);
  }
  delete pool;
  pool = nullptr;
}

// One setup owner per sharedRes. The operation's complete incoming set
// gets distinct slices, even for a single peer. Another ordered operation
// starts its own layout at the beginning of the same compatible pool.
static ncclResult_t planAliases(ncclComm* comm, PoolSetup& setup, ncclP2pAliasPool* pool,
                                 std::vector<AliasOffer>& offers) {
  auto* me = comm->peerInfo + comm->rank;
  const size_t bytes = comm->buffSizes[NCCL_PROTO_SIMPLE];
  const int tuning = NCCL_ALGO_RING * NCCL_NUM_PROTOCOLS + NCCL_PROTO_SIMPLE;
  bool enabled = false;
  for (int f = 0; f < NCCL_NUM_FUNCTIONS; f++) enabled |= comm->tuningContext.enabled[tuning][f] != 0;
  if (!enabled || !bytes || !pool) return ncclSuccess;

  // Control experiment: partition only the receiver's physical pages by
  // source. Offers, imports, device code and credit handling stay identical.
  const bool disjoint = ncclParamP2pSimpleAliasDisjoint() == 1;
  struct Layout {
    int source; // -1 shares capacity across all physical sources.
    unsigned demand, index;
    size_t page;
  } layouts[MAXCHANNELS] = {};
  unsigned nlayouts = 0;
  // Each distinct layout has at least one of the Ring's incoming channels.
  auto layoutFor = [&](int i) -> Layout& {
    const int source = disjoint ? comm->peerIds[comm->localRankToRank[i]] : -1;
    for (unsigned j = 0; j < nlayouts; ++j)
      if (layouts[j].source == source) return layouts[j];
    layouts[nlayouts].source = source;
    return layouts[nlayouts++];
  };
  for (int i = 0; i < comm->localRanks; ++i) {
    auto& peer = setup.peers[i];
    if (!peer.recv) continue;
    int r = comm->localRankToRank[i];
    auto* other = comm->peerInfo + r;
    int can = 0, read = 0, intermediate = -1;
    NCCLCHECK(p2pCanConnect(&can, comm, &comm->graphs[NCCL_ALGO_RING], me, other));
    if (!can) continue;
    NCCLCHECK(p2pGetInfo(comm, me, other, &read, &intermediate));
    if (!canSplitSimple(comm, me, other, read, intermediate)) continue;
    for (int c = 0; c < comm->nChannels; c++) {
      if (!(peer.recv & (1ULL << c))) continue;
      auto* conn = &comm->channels[c].peers[r]->recv[0];
      // An existing ordinary FIFO is already paid for. Never repurpose it.
      if (conn->connected && !ncclP2pMissingSimple(conn)) continue;
      peer.candidates |= 1ULL << c;
    }
    if (peer.candidates) layoutFor(i).demand += __builtin_popcountll(peer.candidates);
  }

  for (unsigned j = 0; j < nlayouts; ++j) {
    const int source = layouts[j].source;
    const unsigned demand = layouts[j].demand;
    unsigned resident = 0;
    for (const auto& p : pool->pages)
      if (bool(p.leases) == comm->p2pDynamic && p.storage->slice == bytes && p.storage->physicalPeer == source)
        resident += p.descriptor.size / bytes;
    // A compatible alias can be used only through the existing credit protocol.
    const unsigned ordered = demand < resident ? demand : resident;
    ncclBufferReservation reservation(comm->context->bufferPreparation,
      {ncclPrepareAlias, bytes, demand, 0, ordered, demand});
    if (reservation.uncovered) return ncclSuccess; // No partial layout or offer.
    if (reservation.grow) {
      static std::atomic<uint64_t> nextId{1};
      ncclP2pAliasPool::Page p = {};
      const unsigned extra = reservation.grow;
      if (allocateSimplePage(comm, -1, bytes, extra, &p.descriptor, &p.storage, ncclMemPersist) != ncclSuccess) {
        INFO(NCCL_ALLOC, "P2P_ALIAS fallback demand=%u resident=%u", demand, resident);
        return ncclSuccess;
      }
      // An isolated eight-byte cuMem allocation can cost an entire page.
      // Use the same context slab and lifetime as other slot metadata.
      if (comm->p2pDynamic &&
          ncclControlSlabAllocDev(comm->context, (void**)&p.leases, sizeof(*p.leases), nullptr,
                                  comm->memManager) != ncclSuccess) {
        releaseSimplePage(comm, p.storage);
        return ncclSuccess; // No offer was published. Keep the ordinary path.
      }
      p.id = nextId.fetch_add(1, std::memory_order_relaxed);
      p.storage->slice = bytes;
      p.storage->physicalPeer = source;
      pool->pages.push_back(p);
      // The pool owns this allocation even if a particular import is refused.
      reservation.attach(p.storage->allocation);
      p.storage->allocation.publish();
      INFO(NCCL_ALLOC, "P2P_ALIAS allocate page=%llu slices=%u bytes=%zu", (unsigned long long)p.id, extra, p.descriptor.size);
    }
  }

  for (int i = 0; i < comm->localRanks; i++) {
    uint64_t mask = setup.peers[i].candidates;
    if (!mask) continue;
    auto& layout = layoutFor(i);
    auto& page = layout.page;
    auto& index = layout.index;
    while (mask) {
      while (page < pool->pages.size() &&
             (bool(pool->pages[page].leases) != comm->p2pDynamic || pool->pages[page].storage->slice != bytes ||
              pool->pages[page].storage->physicalPeer != layout.source ||
              index == pool->pages[page].descriptor.size / bytes)) {
        ++page;
        index = 0;
      }
      if (page == pool->pages.size()) return ncclInternalError;
      offers[i].add(__builtin_ctzll(mask), pool->pages[page], index++);
      mask &= mask - 1;
    }
  }
  return ncclSuccess;
}

// Validate and stage an entire offer before exposing any channel address.
// Successfully imported pages stay in the cache if a later import fails.
static bool acceptAliases(ncclComm* comm, ncclP2pAliasPool* pool, int rank, uint64_t send, AliasOffer& offer) {
  size_t bytes = comm->buffSizes[NCCL_PROTO_SIMPLE];
  if (!pool || !bytes || (offer.channels & ~send) || !offer.count || offer.count > MAXCHANNELS) return false;
  int peer = comm->peerIds[rank];
  char* bases[MAXCHANNELS] = {};
  for (unsigned j = 0; j < offer.count; j++) {
    auto& e = offer.exports[j];
    auto& d = e.descriptor;
    if (!e.id || e.id > (UINT64_MAX >> 8) || !d.directPtr || !d.size || d.size % bytes ||
        d.size / bytes > MAXCHANNELS) return false;
    for (const auto& v : pool->views) {
      if (v.peer == peer && v.id == e.id) {
        if (v.storage->bytes != d.size || v.storage->owner != d.directPtr) return false;
        bases[j] = static_cast<char*>(v.storage->base);
        break;
      }
    }
    if (!bases[j]) {
      ncclP2pSimplePage* view = nullptr;
      if (importSimplePage(comm, rank, &d, &view, ncclMemPersist) != ncclSuccess) return false;
      pool->views.push_back({peer, e.id, view});
      bases[j] = static_cast<char*>(view->base);
    }
  }
  for (uint64_t mask = offer.channels; mask; mask &= mask - 1) {
    int c = __builtin_ctzll(mask);
    auto* conn = &comm->channels[c].peers[rank]->send[0];
    if (conn->connected && !ncclP2pMissingSimple(conn)) return false;
    unsigned j = offer.page[c];
    if (j >= offer.count || offer.slice[c] >= offer.exports[j].descriptor.size / bytes) return false;
  }
  for (uint64_t mask = offer.channels; mask; mask &= mask - 1) {
    int c = __builtin_ctzll(mask);
    auto& ch = comm->channels[c];
    const auto& e = offer.exports[offer.page[c]];
    ch.ringSendSlice = bases[offer.page[c]] + (comm->p2pDynamic ? 0 : bytes * offer.slice[c]);
    ch.ringSendPage = e.id;
    ch.ringSendSlots = comm->p2pDynamic ? e.descriptor.size / bytes : 0;
  }
  comm->p2pHasAlias = true;
  return true;
}

static ncclResult_t prepareAliases(ncclComm* comm, PoolSetup& setup) {
  static_assert(MAXCHANNELS <= 64, "One bitmap must cover an entire page");
  comm->p2pDynamic = true;
  for (int r = 0; r < comm->nRanks; ++r) comm->p2pDynamic &= comm->peerInfo[r].p2pSimpleDynamic;
  // The existing strong stream orders independent launch cliques on this
  // slot. Exclude cliques with multiple in-process ranks. Other slots use
  // separate pages. No rank changes layout based on local stream readiness.
  ncclP2pAliasPool* pool = nullptr;
  if (setup.active && comm->intraRanks == 1) {
    auto*& p = comm->sharedRes->p2pAliasPool;
    if (!p) p = new (std::nothrow) ncclP2pAliasPool;
    pool = p;
  }
  std::vector<AliasOffer> offers(comm->localRanks);
  NCCLCHECK(planAliases(comm, setup, pool, offers));
  constexpr int offerTag = 1 << 26, ackTag = offerTag + 1;
  for (int i = 0; i < comm->localRanks; ++i) {
    if (!setup.peers[i].recv) continue;
    auto& o = offers[i];
    int n = offsetof(AliasOffer, exports) + o.count * sizeof(o.exports[0]);
    NCCLCHECK(bootstrapSend(comm->bootstrap, comm->localRankToRank[i], offerTag, &o, n));
  }
  for (int i = 0; i < comm->localRanks; ++i) {
    if (!setup.peers[i].send) continue;
    int rank = comm->localRankToRank[i];
    AliasOffer o = {};
    NCCLCHECK(bootstrapRecv(comm->bootstrap, rank, offerTag, &o, sizeof(o)));
    if (!o.channels) continue;
    int accepted = acceptAliases(comm, pool, rank, setup.peers[i].send, o);
    NCCLCHECK(bootstrapSend(comm->bootstrap, rank, ackTag, &accepted, sizeof(accepted)));
  }
  for (int i = 0; i < comm->localRanks; ++i) {
    const auto& o = offers[i];
    if (!o.channels) continue;
    int rank = comm->localRankToRank[i];
    int accepted = 0;
    NCCLCHECK(bootstrapRecv(comm->bootstrap, rank, ackTag, &accepted, sizeof(accepted)));
    if (!accepted) continue;
    for (uint64_t mask = o.channels; mask; mask &= mask - 1) {
      const int c = __builtin_ctzll(mask);
      auto& ch = comm->channels[c];
      const auto& e = o.exports[o.page[c]];
      const size_t bytes = comm->buffSizes[NCCL_PROTO_SIMPLE];
      // The setup ordinal only proves capacity. Dynamic layouts select
      // offsets later against the union of live channels in a kernel plan.
      const size_t offset = comm->p2pDynamic ? 0 : bytes * o.slice[c];
      ch.ringRecvPage = e.id;
      ch.ringRecvSlots = comm->p2pDynamic ? e.descriptor.size / bytes : 0;
      // The offer ID identifies a wire layout, not the local allocation.
      // Only acknowledged offers produce a communicator-specific binding.
      const ncclP2pAliasPool::Page* owner = nullptr;
      for (const auto& page : pool->pages) {
        if (page.id == e.id) {
          owner = &page;
          break;
        }
      }
      if (comm->p2pDynamic) {
        if (!owner || !owner->leases) return ncclInternalError;
        ch.ringLeases = owner->leases;
      }
      ch.ringRecvSlice = static_cast<char*>(e.descriptor.directPtr) + offset;
      if (owner) {
        // Dynamic plans may select any slice of this page. No lease is implied.
        comm->context->resourceRegistry.bind(&ch.peers[rank]->recv[0], owner->storage->allocation.id,
                                             NCCL_PROTO_SIMPLE, offset, comm->p2pDynamic ? e.descriptor.size : bytes,
                                             comm->registryEntry.row.localId, comm->p2pDynamic);
      }
#ifdef NCCL_BUFFER_PLAN_TRACE
      ch.ringOffset = offset;
      ch.ringSource = comm->peerIds[rank];
#endif
      INFO(NCCL_ALLOC, "P2P_ALIAS recv comm=%llx peer=%d channel=%d page=%llu offset=%zu dynamicSlots=%u",
           (unsigned long long)comm->commHash, comm->peerIds[rank], c, (unsigned long long)e.id, offset,
           unsigned(ch.ringRecvSlots));
    }
    comm->p2pHasAlias = true;
  }
  return ncclSuccess;
}
} // namespace
#endif
