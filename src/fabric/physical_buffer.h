// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <atomic>
#include <stddef.h>
#include <stdint.h>
#include <memory>
#include <new>

// A physical allocation may have several mappings / registrations. The
// ownership bitmap belongs to the allocation, never to one of these views.
// No CUDA or transport dependency here: the same allocator runs in host tests.
struct ncclPhysicalBuffer;
struct ncclPoolSlot {
  std::atomic<uint64_t> generation{0};
  size_t offset = 0; // Bytes from the stable context base
  ncclPhysicalBuffer* owner = nullptr;

  uint64_t claim() {
    uint64_t g = generation.load(std::memory_order_relaxed);
    if ((g & 1) || !generation.compare_exchange_strong(g, g + 1, std::memory_order_acquire,
                                                       std::memory_order_relaxed)) return 0;
    return g + 1;
  }
  bool release(uint64_t g) {
    return (g & 1) && generation.compare_exchange_strong(g, g + 1, std::memory_order_release,
                                                          std::memory_order_relaxed);
  }
};

// A lease covers a whole logical FIFO, never a single protocol step.
// Tickets can be copied for progress polling. Only one copy can retire.
struct ncclPoolLease {
  ncclPoolSlot* slot;
  uint64_t generation;
  size_t bytes;
  bool retire();
};

struct ncclPhysicalBuffer {
  // Metadata granularity, independent of the protocol, CUDA allocation
  // granularity, number of channels, number of devices and number of Comms.
  static constexpr size_t quantum = 64 * 1024;
  uint64_t id = 0;
  size_t offset = 0, bytes = 0;
  void (*trace)(const ncclPoolLease&, bool) = nullptr;
  // Long-lived views with remote write access cannot count toward the
  // capacity of short-lived operations. Only pin/unpin update this value.
  std::atomic<size_t> pinned{0};

  size_t reusable(size_t stride) const {
    const size_t held = pinned.load(std::memory_order_relaxed);
    return !stride || held >= bytes ? 0 : (bytes - held) / stride * stride;
  }

  bool init(size_t start, size_t capacity) {
    if (start % quantum || !capacity || capacity % quantum || capacity > SIZE_MAX - start || slots) return false;
    const size_t n = capacity / quantum;
    slots.reset(new (std::nothrow) ncclPoolSlot[n]);
    const size_t words = (n + 63) / 64;
    occupied.reset(new (std::nothrow) std::atomic<uint64_t>[words]);
    if (!slots || !occupied) return false;
    offset = start;
    bytes = capacity;
    for (size_t w = 0; w < words; ++w) occupied[w].store(0, std::memory_order_relaxed);
    for (size_t i = 0; i < n; ++i) {
      slots[i].owner = this;
      slots[i].offset = start + i * quantum;
    }
    return true;
  }

  bool tryAt(ncclPoolSlot* preferred, size_t length, ncclPoolLease* out) {
    if (!preferred || preferred->owner != this || !length || length > bytes || out->slot) return false;
    const size_t first = (preferred->offset - offset) / quantum;
    return take(first, (length - 1) / quantum + 1, length, out);
  }

  // Align relative to the physical handle for multicast bind offsets.
  // Keep equal-size requests packed. On a conflict skip the entire busy
  // prefix, including when the conflicting lease starts at a different slot.
  bool tryRange(size_t length, size_t align, ncclPoolLease* out) {
    if (!length || length > bytes || !align || align % quantum || out->slot) return false;
    const size_t n = (length - 1) / quantum + 1, step = align / quantum;
    const size_t end = bytes / quantum;
    for (size_t first = 0; first + n <= end;) {
      size_t next = first + 1;
      if (take(first, n, length, out, &next)) return true;
      first = ((next - 1) / step + 1) * step;
    }
    return false;
  }

  size_t outstanding() const {
    size_t count = 0;
    for (size_t i = 0; i < bytes / quantum; ++i)
      count += slots[i].generation.load(std::memory_order_relaxed) & 1;
    return count;
  }

 private:
  friend struct ncclPoolLease;
  std::unique_ptr<ncclPoolSlot[]> slots;
  std::unique_ptr<std::atomic<uint64_t>[]> occupied;
  static uint64_t mask(size_t i, size_t end) {
    const size_t remain = end - i;
    return (~uint64_t(0) << (i % 64)) & (remain >= 64 - i % 64 ? ~uint64_t(0) :
                                        (uint64_t(1) << (end % 64)) - 1);
  }
  void clear(size_t first, size_t end) {
    for (size_t i = first; i < end; i = (i / 64 + 1) * 64)
      occupied[i / 64].fetch_and(~mask(i, end), std::memory_order_release);
  }
  bool take(size_t first, size_t n, size_t length, ncclPoolLease* out, size_t* next = nullptr) {
    if (first >= bytes / quantum || n > bytes / quantum - first) return false;
    const size_t end = first + n;
    for (size_t i = first; i < end; i = (i / 64 + 1) * 64) {
      auto& word = occupied[i / 64];
      const uint64_t want = mask(i, end);
      uint64_t was = word.load(std::memory_order_relaxed);
      do {
        if (was & want) {
          if (next) *next = i / 64 * 64 + 64 - __builtin_clzll(was & want);
          clear(first, i); // Roll back only words held by THIS attempt.
          return false;
        }
      } while (!word.compare_exchange_weak(was, was | want, std::memory_order_acquire,
                                           std::memory_order_relaxed));
    }
    ncclPoolSlot* slot = &slots[first];
    uint64_t generation = slot->claim();
    if (!generation) {
      clear(first, end);
      return false;
    }
    *out = {slot, generation, length};
    if (trace) trace(*out, true);
    return true;
  }
};

inline bool ncclPoolLease::retire() {
  if (!slot || (slot->owner && (!bytes || bytes > slot->owner->bytes - (slot->offset - slot->owner->offset))) ||
      !slot->release(generation)) return false;
  if (auto* b = slot->owner) {
    const size_t first = (slot->offset - b->offset) / b->quantum;
    if (b->trace) b->trace(*this, false);
    b->clear(first, first + (bytes - 1) / b->quantum + 1);
  }
  *this = {};
  return true;
}
