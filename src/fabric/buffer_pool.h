// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <atomic>
#include <stddef.h>
#include <stdint.h>

struct ncclBufferArena;
struct ncclPoolClient;

// Prepare a single work at first use. Grow only under pressure, in batches
// bounded by the observed work size and the number of live connectors.
// Round small bursts up to a fraction of one work to amortize driver calls.
inline unsigned ncclPoolBatch(unsigned resident, unsigned work, unsigned pending, unsigned live) {
  if (resident < work) return work - resident;
  if (!pending || !work) return 0;
  const unsigned half = work - work / 2;
  const unsigned quarter = half - half / 2;
  unsigned n = pending <= quarter ? quarter : (pending <= half ? half : work);
  const unsigned boundary = work - resident % work;
  if (n > boundary) n = boundary;
  if (live <= resident) return 1; // A quarantined slot cannot make progress.
  return n < live - resident ? n : live - resident;
}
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
ncclResult_t ncclPoolOpen(ncclContextPages*, ncclBufferPreparation*, size_t, int, ncclBufferArena**, char**,
                          bool send = false);
struct ncclPoolRegistration {
  void* endpoint;
  ncclResult_t (*create)(void*, char*, size_t, void**);
  ncclResult_t (*destroy)(void*, void*);
};
ncclResult_t ncclPoolJoin(ncclBufferArena*, int, ncclPoolRegistration, ncclPoolClient**);
ncclResult_t ncclPoolLeave(ncclPoolClient*);
ncclResult_t ncclPoolPoll(ncclPoolClient*, ncclPoolLease*, void**);
ncclResult_t ncclPoolPrepare(ncclBufferArena*, unsigned);
ncclResult_t ncclPoolAcquire(ncclBufferArena*, ncclPoolSlot*, ncclPoolLease*);
void ncclPoolDestroy(ncclContextPages*);
ncclResult_t ncclNetEnsureLl128(ncclConnector*, bool send);
ncclBufferArena* ncclNetRecvArena(ncclConnector*);
ncclBufferArena* ncclNetSendArena(ncclConnector*);
#endif
