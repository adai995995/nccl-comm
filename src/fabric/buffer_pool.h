// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <atomic>
#include <stddef.h>
#include <stdint.h>

struct ncclBufferArena;
struct ncclBufferPreparation;
struct ncclContextPages;
struct ncclConnector;

// Stable for the lifetime of the context. Odd generations belong to exactly
// one execution. A stale completion must not free a later execution's slice.
struct ncclPoolSlot {
  std::atomic<uint64_t> generation{0};
  size_t offset = 0;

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

struct ncclPoolLease {
  ncclPoolSlot* slot;
  uint64_t generation;
  bool retire() {
    if (!slot || !slot->release(generation)) return false;
    *this = {};
    return true;
  }
};

#ifndef NCCL_POOL_HOST_TEST
#include "nccl.h"
ncclResult_t ncclPoolOpen(ncclContextPages*, ncclBufferPreparation*, size_t, ncclBufferArena**, char**);
ncclResult_t ncclPoolPrepare(ncclBufferArena*, unsigned);
ncclResult_t ncclPoolAcquire(ncclBufferArena*, ncclPoolSlot*, ncclPoolLease*);
void ncclPoolDestroy(ncclContextPages*);
ncclBufferArena* ncclNetRecvArena(ncclConnector*);
#endif
