// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "physical_buffer.h"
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

// A request describes the current access. A cached view is not a lease.
struct ncclPoolRequest {
  size_t bytes;
  uint64_t comm, work;
  int protocol;
};

// A fixed remote view pins a range until the mapping is revoked. The
// allocator owns the CUDA handle. The transport owns the external view.
struct ncclPoolPin {
  ncclPoolLease lease;
  void* ptr;
  uint64_t handle;
  size_t offset;

  bool release() {
    if (!lease.slot) return false;
    auto* owner = lease.slot->owner;
    const size_t bytes = lease.bytes;
    if (!lease.retire()) return false;
    owner->pinned.fetch_sub(bytes, std::memory_order_relaxed);
    *this = {};
    return true;
  }
};

#ifndef NCCL_POOL_HOST_TEST
#include "nccl.h"
// A private FIFO size is only needed for endpoint-private plugin MRs.
// Shared arenas are keyed by CUDA context, not by algorithm or protocol.
ncclResult_t ncclPoolOpen(ncclContextPages*, ncclBufferPreparation*, size_t privateBytes,
                          ncclBufferArena**, char**);
struct ncclPoolRegistration {
  void* endpoint;
  ncclResult_t (*create)(void*, char*, size_t, void**);
  ncclResult_t (*destroy)(void*, void*);
};
ncclResult_t ncclPoolJoin(ncclBufferArena*, int dev, int mode, bool send, ncclPoolRegistration, ncclPoolClient**);
// Record only registration domains touched by an actual planned FIFO.
void ncclPoolNeedView(ncclPoolClient*);
ncclResult_t ncclPoolLeave(ncclPoolClient*);
ncclResult_t ncclPoolPoll(ncclPoolClient*, const ncclPoolRequest&, ncclPoolLease*, void**);
ncclResult_t ncclPoolPrepare(ncclBufferArena*, size_t peakBytes, size_t largest);
ncclResult_t ncclPoolAcquire(ncclBufferArena*, ncclPoolSlot*, ncclPoolLease*);
ncclResult_t ncclPoolPinRange(ncclContextPages*, ncclBufferPreparation*, size_t bytes, size_t align,
                             uint64_t comm, ncclPoolPin*);
void ncclPoolDestroy(ncclContextPages*);
ncclBufferArena* ncclNetArena(ncclConnector*, bool send, int protocol);
ncclBufferArena* ncclP2pCopyArena(ncclConnector*);
#endif
