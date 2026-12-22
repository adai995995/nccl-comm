// SPDX-License-Identifier: Apache-2.0
#ifndef NCCL_FABRIC_BUFFER_PREPARE_H_
#define NCCL_FABRIC_BUFFER_PREPARE_H_

#include <stddef.h>
#include <stdint.h>
#include <mutex>
#include "resource_registry.h"

// Physical backing reservations at setup or in the context worker. Keep historic NET trace IDs.
enum ncclPrepareKind { ncclPrepareP2p, ncclPrepareNet = 2, ncclPrepareNetSend, ncclPreparePhysical, ncclPrepareKinds };

struct ncclBufferDemand {
  ncclPrepareKind kind;
  size_t slice;
  unsigned count;   // Distinct FIFOs required together in this layout.
  unsigned bound;   // Already mapped to the exact connector.
  unsigned ordered; // Reusable under existing device credits or proxy ordering.
  unsigned growth;  // Layout limit on additional slices, not existing coverage.
};

struct ncclPrepareStats {
  size_t pending, resident, peak, byKind[ncclPrepareKinds];
  uint64_t requests, commits, cancels, releases, bound, ordered, uncovered;
};

struct ncclBufferPreparation;
// Zero initialized in host page descriptors. Only the allocator owns a
// ticket. Imports, MRs and virtual views never take a second charge.
struct ncclPreparedPage {
  ncclBufferPreparation* owner;
  uint64_t id;
  size_t bytes;
  ncclPrepareKind kind;
  bool published;

  void publish();
  void retire(); // After final free, including rejected offers.
};

struct ncclBufferPreparation {
  // An optional finite admission limit is used by host tests. Production
  // enforces existing transport layout limits, not a fixed device budget.
  explicit ncclBufferPreparation(size_t limit = SIZE_MAX) : limit(limit) {}
  ncclResourceRegistry* resources = nullptr;
  ncclPrepareStats snapshot() {
    std::lock_guard<std::mutex> lock(mutex);
    return stats;
  }
  void (*trace)(const char*, const ncclPreparedPage&, const ncclBufferDemand*, unsigned) = nullptr;

 private:
  friend struct ncclPreparedPage;
  friend struct ncclBufferReservation;
  std::mutex mutex;
  const size_t limit;
  ncclPrepareStats stats = {};
};

struct ncclBufferReservation {
  unsigned grow = 0, uncovered = 0;
  ncclBufferReservation(ncclBufferPreparation& state, const ncclBufferDemand& d) {
    if ((d.kind != ncclPrepareP2p && d.kind != ncclPrepareNet && d.kind != ncclPrepareNetSend &&
         d.kind != ncclPreparePhysical) ||
        !d.slice || d.bound > d.count || d.ordered > d.count - d.bound ||
        (d.kind == ncclPrepareP2p ? d.ordered != 0 : d.bound != 0)) {
      uncovered = d.count;
      return;
    }
    const unsigned missing = d.count - d.bound - d.ordered;
    {
      std::lock_guard<std::mutex> lock(state.mutex);
      auto& s = state.stats;
      const size_t available = state.limit - s.pending - s.resident;
      grow = missing < d.growth ? missing : d.growth;
      // One export per request. Do not partially admit an indivisible layout.
      if (grow > available / d.slice) grow = 0;
      uncovered = missing - grow;
      page = {&state, ++s.requests, grow * d.slice, d.kind, false};
      s.pending += page.bytes;
      s.bound += d.bound;
      s.ordered += d.ordered;
      s.uncovered += uncovered;
    }
    if (state.trace) state.trace("prepare", page, &d, grow);
  }
  ncclBufferReservation(const ncclBufferReservation&) = delete;
  ncclBufferReservation& operator=(const ncclBufferReservation&) = delete;
  ~ncclBufferReservation() { page.retire(); }

  // Move the pending charge to the unique allocation before any offer.
  void attach(ncclPreparedPage& allocation) {
    allocation = page;
    page = {};
  }

 private:
  ncclPreparedPage page = {};
};

inline void ncclPreparedPage::publish() {
  if (!owner || !bytes || published) return;
  {
    std::lock_guard<std::mutex> lock(owner->mutex);
    auto& s = owner->stats;
    s.pending -= bytes;
    s.resident += bytes;
    s.byKind[kind] += bytes;
    if (s.peak < s.resident) s.peak = s.resident;
    ++s.commits;
    published = true;
  }
  if (owner->resources) {
    auto scope = kind == ncclPreparePhysical ? ncclResourceRegistry::Physical :
                 kind == ncclPrepareNetSend ? ncclResourceRegistry::NetSendPool :
                 kind == ncclPrepareNet ? ncclResourceRegistry::NetPool :
                 ncclResourceRegistry::P2p;
    owner->resources->addPage(id, scope, bytes);
  }
  if (owner->trace) owner->trace("commit", *this, nullptr, 0);
}

inline void ncclPreparedPage::retire() {
  if (!owner || !bytes) return;
  {
    std::lock_guard<std::mutex> lock(owner->mutex);
    auto& s = owner->stats;
    if (published) {
      s.resident -= bytes;
      s.byKind[kind] -= bytes;
      ++s.releases;
    } else {
      s.pending -= bytes;
      ++s.cancels;
    }
  }
  if (published && owner->resources) owner->resources->release(id);
  if (owner->trace) owner->trace(published ? "free" : "cancel", *this, nullptr, 0);
  *this = {};
}
#endif // NCCL_FABRIC_BUFFER_PREPARE_H_
