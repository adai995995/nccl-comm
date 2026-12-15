// SPDX-License-Identifier: Apache-2.0
#include "buffer_manager.h"
#include <algorithm>
#include <atomic>
#include <mutex>
#include <new>

namespace {
struct Range {
  size_t offset, length;
  ncclBufferLeaseSlot slot;
  uint64_t commHash, opCount;
};
} // namespace

struct ncclBufferRecord {
  ncclBufferManager* owner;
  ncclBufferRecord* next;
  const void* connection;
  uintptr_t base;
  size_t bytes;
  uint64_t id, serial;
  ncclBufferKind kind;
  int channel, peer, index, netDev;
  Range ranges[ncclBufferProtocolCount + 1];
};

// Only setup and teardown touch this list. Recycle records at high water so
// a stale ticket always references valid metadata until context destruction.
struct ncclBufferManager {
  explicit ncclBufferManager(int device) : device(device) {}
  const int device;
  std::mutex mutex;
  ncclBufferRecord* records = nullptr;
  ncclBufferStats totals = {};
  std::atomic<uint64_t> issued{0}, released{0}, canceled{0}, errors{0};
  std::atomic<uint64_t> activeBytes{0}, peakActiveBytes{0};
};

ncclBufferManager* ncclBufferManagerCreate(int device) {
  return new (std::nothrow) ncclBufferManager(device);
}

void ncclBufferManagerDestroy(ncclBufferManager*& manager) {
  if (!manager) return;
  while (manager->records) {
    auto* r = manager->records;
    manager->records = r->next;
    delete r;
  }
  delete manager;
  manager = nullptr;
}

static bool overlaps(uintptr_t a, size_t an, uintptr_t b, size_t bn) {
  return a <= b ? b - a < an : a - b < bn;
}

ncclBufferRecord* ncclBufferRegister(ncclBufferManager* m, const void* base, size_t bytes, ncclBufferKind kind,
                                     int channel, int peer, int index, int netDev, const void* connection) {
  if (!m) return nullptr;
  const uintptr_t addr = reinterpret_cast<uintptr_t>(base);
  std::lock_guard<std::mutex> lock(m->mutex);
  auto& t = m->totals;
  if (!base || !bytes || bytes > UINTPTR_MAX - addr || unsigned(kind) >= ncclBufferKindCount ||
      t.registered == UINT64_MAX) {
    ++m->errors;
    return nullptr;
  }
  ncclBufferRecord* r = nullptr;
  for (auto* entry = m->records; entry; entry = entry->next) {
    if (!entry->id) r = entry;
    else if (overlaps(addr, bytes, entry->base, entry->bytes)) {
      ++m->errors;
      return nullptr;
    }
  }
  if (!r) {
    r = new (std::nothrow) ncclBufferRecord{};
    if (!r) {
      ++m->errors;
      return nullptr;
    }
    r->next = m->records;
    m->records = r;
  }
  r->owner = m;
  r->connection = connection;
  r->id = ++t.registered;
  r->serial = 0;
  r->base = addr;
  r->bytes = bytes;
  r->kind = kind;
  r->channel = channel;
  r->peer = peer;
  r->index = index;
  r->netDev = netDev;
  t.byKind[kind] += bytes;
  t.residentBytes += bytes;
  t.peakBytes = std::max(t.peakBytes, t.residentBytes);
  return r;
}

void ncclBufferEndpoint(ncclBufferRecord* r, int channel, int peer, int index) {
  if (!r) return;
  std::lock_guard<std::mutex> lock(r->owner->mutex);
  r->channel = channel;
  r->peer = peer;
  r->index = index;
}

bool ncclBufferRange(ncclBufferRecord* r, int protocol, const void* ptr, size_t bytes) {
  if (!r) return false;
  auto* m = r->owner;
  std::lock_guard<std::mutex> lock(m->mutex);
  const size_t offset = reinterpret_cast<uintptr_t>(ptr) - r->base;
  if (!r->id || unsigned(protocol) > ncclBufferControl || !bytes || offset > r->bytes ||
      bytes > r->bytes - offset || r->ranges[protocol].length) {
    ++m->errors;
    return false;
  }
  for (const auto& other : r->ranges) {
    if (other.length && overlaps(other.offset, other.length, offset, bytes)) {
      ++m->errors;
      return false;
    }
  }
  r->ranges[protocol].offset = offset;
  r->ranges[protocol].length = bytes;
  m->totals.ranges[protocol] += bytes;
  return true;
}

void ncclBufferUnregister(ncclBufferRecord*& record) {
  auto* r = record;
  if (!r) return;
  record = nullptr;
  auto* m = r->owner;
  std::lock_guard<std::mutex> lock(m->mutex);
  if (!r->id) return;
  auto& t = m->totals;
  for (unsigned i = 0; i <= ncclBufferControl; ++i) {
    auto& range = r->ranges[i];
    if (range.slot.generation) {
      // An abort can discard a pending Proxy op without proving completion.
      // Discard this allocation's identity, never grant it to another request.
      ++t.abandoned;
      m->activeBytes.fetch_sub(range.length, std::memory_order_relaxed);
    }
    t.ranges[i] -= range.length;
    range = {};
  }
  ++t.unregistered;
  t.byKind[r->kind] -= r->bytes;
  t.residentBytes -= r->bytes;
  r->id = 0;
  r->connection = nullptr;
}

uint64_t ncclBufferConnectionId(ncclBufferManager* m, const void* connection) {
  if (!m || !connection) return 0;
  std::lock_guard<std::mutex> lock(m->mutex);
  for (auto* r = m->records; r; r = r->next)
    if (r->id && r->connection == connection) return r->id;
  return 0;
}

// A batch addresses the original prepared ranges. The owner may reserve
// them together and retire each independently. Nothing is published to a
// transport before every member has been reserved.
bool ncclBufferTryAcquireBatch(const ncclBufferRequest* reqs, size_t n, uint64_t commHash, uint64_t opCount,
                               ncclBufferLease* out) {
  if (!n) return true;
  if (!reqs || !out || !reqs[0].record) return false;
  auto* m = reqs[0].record->owner;
  uint64_t bytes = 0;
  size_t i = 0;
  for (; i < n; ++i) {
    auto* r = reqs[i].record;
    const unsigned p = reqs[i].protocol;
    if (!r || r->owner != m || !r->id || p >= ncclBufferProtocolCount || out[i].record ||
        r->serial == UINT64_MAX) break;
    auto& range = r->ranges[p];
    if (!range.length || range.slot.generation) break;
    out[i] = {r, range.slot.issue(r->id, p, ++r->serial)};
    range.commHash = commHash;
    range.opCount = opCount;
    bytes += range.length;
  }
  if (i != n) {
    while (i) {
      auto& lease = out[--i];
      auto* r = lease.record;
      r->ranges[lease.ticket.block].slot.retire(r->id, lease.ticket);
      lease = {};
    }
    return false;
  }
  m->issued.fetch_add(n, std::memory_order_relaxed);
  const uint64_t active = m->activeBytes.fetch_add(bytes, std::memory_order_relaxed) + bytes;
  uint64_t peak = m->peakActiveBytes.load(std::memory_order_relaxed);
  while (peak < active && !m->peakActiveBytes.compare_exchange_weak(peak, active, std::memory_order_relaxed)) {}
  return true;
}

bool ncclBufferTryAcquire(ncclBufferRecord* r, int protocol, uint64_t commHash, uint64_t opCount,
                          ncclBufferLease* out) {
  const ncclBufferRequest request = {r, protocol};
  return ncclBufferTryAcquireBatch(&request, 1, commHash, opCount, out);
}

static bool finish(ncclBufferLease* lease, bool cancel) {
  if (!lease || !lease->record || lease->ticket.block >= ncclBufferProtocolCount) return false;
  auto* r = lease->record;
  auto& range = r->ranges[lease->ticket.block];
  if (!range.slot.retire(r->id, lease->ticket)) return false;
  auto* m = r->owner;
  m->activeBytes.fetch_sub(range.length, std::memory_order_relaxed);
  (cancel ? m->canceled : m->released).fetch_add(1, std::memory_order_relaxed);
  *lease = {};
  return true;
}

bool ncclBufferCancel(ncclBufferLease* lease) { return finish(lease, true); }
bool ncclBufferRelease(ncclBufferLease* lease) { return finish(lease, false); }

void ncclBufferRecordError(ncclBufferManager* m) {
  if (m) m->errors.fetch_add(1, std::memory_order_relaxed);
}

bool ncclBufferDescribe(ncclBufferRecord* r, int protocol, ncclBufferInfo* out) {
  if (!r || !r->id || !out || unsigned(protocol) > ncclBufferControl) return false;
  const auto& range = r->ranges[protocol];
  if (!range.length) return false;
  const bool active = range.slot.generation != 0;
  *out = {r->id, r->kind, r->channel, r->peer, r->index, r->netDev, r->bytes, range.offset, range.length,
          active ? range.commHash : 0, active ? range.opCount : 0, active};
  return true;
}

ncclBufferStats ncclBufferSummary(ncclBufferManager* m) {
  if (!m) return {};
  std::lock_guard<std::mutex> lock(m->mutex);
  auto stats = m->totals;
  stats.activeBytes = m->activeBytes.load(std::memory_order_relaxed);
  stats.peakActiveBytes = m->peakActiveBytes.load(std::memory_order_relaxed);
  stats.released = m->released.load(std::memory_order_relaxed);
  stats.canceled = m->canceled.load(std::memory_order_relaxed);
  stats.issued = m->issued.load(std::memory_order_relaxed);
  stats.active = stats.issued - stats.released - stats.canceled - stats.abandoned;
  stats.errors = m->errors.load(std::memory_order_relaxed);
  return stats;
}
