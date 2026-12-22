// SPDX-License-Identifier: Apache-2.0
#include "buffer_manager.h"
#include <algorithm>
#include <atomic>
#include <memory>
#include <mutex>
#include <new>

namespace {
// A ticket for slice zero keeps the original protocol number.
constexpr uint32_t blockStride = ncclBufferControl + 1;

struct Slice {
  ncclBufferLeaseSlot slot;
  uint64_t commHash, opCount;
};

struct Range {
  size_t offset, length, sliceBytes, count;
  Slice first;
  std::unique_ptr<Slice[]> extra;

  Slice* at(size_t index) {
    if (index >= count) return nullptr;
    return index ? &extra[index - 1] : &first;
  }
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
  ncclBufferManager(int device, bool track) : track(track), device(device) { pages.manager = this; }
  ncclContextPages pages;
  const bool track;
  const int device;
  std::mutex mutex;
  ncclBufferRecord* records = nullptr;
  ncclBufferStats totals = {};
  std::atomic<uint64_t> issued{0}, released{0}, canceled{0}, errors{0};
  std::atomic<uint64_t> activeBytes{0}, peakActiveBytes{0};
};

ncclContextPages* ncclBufferPages(ncclBufferManager* manager) {
  return manager ? &manager->pages : nullptr;
}

ncclBufferManager* ncclBufferManagerCreate(int device, bool track) {
  return new (std::nothrow) ncclBufferManager(device, track);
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
  if (!m || !m->track) return nullptr;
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
  auto& range = r->ranges[protocol];
  range.offset = offset;
  range.length = range.sliceBytes = bytes;
  range.count = 1;
  m->totals.ranges[protocol] += bytes;
  return true;
}

bool ncclBufferSplitRange(ncclBufferRecord* r, int protocol, size_t sliceBytes) {
  if (!r || unsigned(protocol) >= ncclBufferProtocolCount || !sliceBytes) return false;
  std::lock_guard<std::mutex> lock(r->owner->mutex);
  auto& range = r->ranges[protocol];
  if (!r->id || range.count != 1 || range.first.slot.generation || range.length % sliceBytes) return false;
  const size_t count = range.length / sliceBytes;
  if (count > UINT32_MAX / blockStride || count > PTRDIFF_MAX / sizeof(Slice)) return false;
  if (count == 1) return true;
  // Allocate only metadata. Accounting and overlap checks use the full range.
  range.extra.reset(new (std::nothrow) Slice[count - 1]{});
  if (!range.extra) return false;
  range.sliceBytes = sliceBytes;
  range.count = count;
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
    for (size_t j = 0; j < range.count; ++j) {
      if (!range.at(j)->slot.generation) continue;
      // An abort can discard a pending Proxy op without proving completion.
      // Discard this allocation's identity, never grant it to another request.
      ++t.abandoned;
      m->activeBytes.fetch_sub(range.sliceBytes, std::memory_order_relaxed);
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

// Decode the ticket against the current allocation. A stale lease must never
// retain a pointer into a slice table after the page has been unregistered.
static size_t retire(ncclBufferLease* lease) {
  auto* r = lease->record;
  if (!r || !r->id || r->id != lease->ticket.epoch) return 0;
  auto& range = r->ranges[lease->ticket.block % blockStride];
  auto* slice = range.at(lease->ticket.block / blockStride);
  if (!slice || !slice->slot.retire(r->id, lease->ticket)) return 0;
  *lease = {};
  return range.sliceBytes;
}

// Reserve a batch of prepared slices together and retire each independently.
// Nothing is published to a transport before every member has been reserved.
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
    auto* slice = range.at(reqs[i].sliceIndex);
    if (!slice || slice->slot.generation) break;
    const uint32_t block = uint32_t(reqs[i].sliceIndex) * blockStride + p;
    out[i] = {r, slice->slot.issue(r->id, block, ++r->serial)};
    slice->commHash = commHash;
    slice->opCount = opCount;
    bytes += range.sliceBytes;
  }
  if (i != n) {
    while (i) retire(&out[--i]);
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
  if (!lease || !lease->record) return false;
  auto* m = lease->record->owner;
  const size_t bytes = retire(lease);
  if (!bytes) return false;
  m->activeBytes.fetch_sub(bytes, std::memory_order_relaxed);
  (cancel ? m->canceled : m->released).fetch_add(1, std::memory_order_relaxed);
  return true;
}

bool ncclBufferCancel(ncclBufferLease* lease) { return finish(lease, true); }
bool ncclBufferRelease(ncclBufferLease* lease) { return finish(lease, false); }

void ncclBufferRecordError(ncclBufferManager* m) {
  if (m) m->errors.fetch_add(1, std::memory_order_relaxed);
}

bool ncclBufferDescribe(ncclBufferRecord* r, int protocol, ncclBufferInfo* out) {
  return ncclBufferDescribeSlice(r, protocol, 0, out);
}

bool ncclBufferDescribeSlice(ncclBufferRecord* r, int protocol, size_t sliceIndex, ncclBufferInfo* out) {
  if (!r || !r->id || !out || unsigned(protocol) > ncclBufferControl) return false;
  auto& range = r->ranges[protocol];
  const auto* slice = range.at(sliceIndex);
  if (!slice) return false;
  const bool active = slice->slot.generation != 0;
  *out = {r->id, r->kind, r->channel, r->peer, r->index, r->netDev, r->bytes,
          range.offset + sliceIndex * range.sliceBytes, range.sliceBytes,
          active ? slice->commHash : 0, active ? slice->opCount : 0, active};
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
