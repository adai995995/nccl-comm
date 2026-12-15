// SPDX-License-Identifier: Apache-2.0
#ifndef NCCL_FABRIC_BUFFER_SHADOW_H_
#define NCCL_FABRIC_BUFFER_SHADOW_H_

#include <stdint.h>
#include <memory>
#include <new>

// One serialized owner per class of interchangeable blocks. Give each pool
// lifetime a distinct epoch, including after a reset or resize.
class ncclBufferShadowPool {
 public:
  struct Lease {
    uint64_t epoch;
    uint32_t block;
    uint64_t generation;
  };

  ncclBufferShadowPool(uint64_t epoch, uint32_t capacity) noexcept
      : epoch_(epoch), capacity_(capacity),
        blocks_(capacity ? new (std::nothrow) Block[capacity] : nullptr) {
    if (blocks_) {
      for (uint32_t i = 0; i < capacity_; ++i) blocks_[i] = Block{0, i + 1};
    }
  }

  ncclBufferShadowPool(const ncclBufferShadowPool&) = delete;
  ncclBufferShadowPool& operator=(const ncclBufferShadowPool&) = delete;

  // A zero-capacity pool is valid and accepts only empty reservations.
  bool valid() const noexcept { return capacity_ == 0 || blocks_ != nullptr; }
  uint32_t capacity() const noexcept { return capacity_; }
  uint32_t active() const noexcept { return active_; }
  uint32_t peak() const noexcept { return peak_; }

  // Caller provides space for n leases. Check the entire batch before
  // changing either the free list or the output, including on counter wrap.
  bool reserve(uint32_t n, Lease* out) noexcept {
    if (!valid() || (n && !out) || n > capacity_ - active_ || n > UINT64_MAX - lastGeneration_) return false;
    for (uint32_t i = 0; i < n; ++i) {
      const uint32_t id = firstFree_;
      Block& block = blocks_[id];
      firstFree_ = block.next;
      block.generation = ++lastGeneration_;
      out[i] = Lease{epoch_, id, block.generation};
    }
    active_ += n;
    if (active_ > peak_) peak_ = active_;
    return true;
  }

  // The transport must establish that all accesses have completed first.
  bool retire(const Lease& lease) noexcept {
    if (!valid() || lease.epoch != epoch_ || lease.block >= capacity_ || !lease.generation) return false;
    Block& block = blocks_[lease.block];
    if (block.generation != lease.generation) return false;
    block.generation = 0;
    block.next = firstFree_;
    firstFree_ = lease.block;
    --active_;
    return true;
  }

 private:
  struct Block {
    uint64_t generation; // Zero while free.
    uint32_t next;       // Free list ends at capacity_.
  };

  const uint64_t epoch_;
  const uint32_t capacity_;
  std::unique_ptr<Block[]> blocks_;
  uint64_t lastGeneration_ = 0;
  uint32_t firstFree_ = 0;
  uint32_t active_ = 0;
  uint32_t peak_ = 0;
};

#endif // NCCL_FABRIC_BUFFER_SHADOW_H_
