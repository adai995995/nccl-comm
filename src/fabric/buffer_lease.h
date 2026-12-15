// SPDX-License-Identifier: Apache-2.0
#ifndef NCCL_FABRIC_BUFFER_LEASE_H_
#define NCCL_FABRIC_BUFFER_LEASE_H_

#include <stdint.h>

// A ticket is local to the allocation owner. Never put host pointers on the wire.
struct ncclBufferTicket {
  uint64_t epoch;
  uint32_t block;
  uint64_t generation;
};

struct ncclBufferRecord;
struct ncclBufferLease {
  ncclBufferRecord* record;
  ncclBufferTicket ticket;
};

// Serialized by a single progress owner, or by the caller during replay.
// The epoch identifies one incarnation of the storage, even if its VA recurs.
struct ncclBufferLeaseSlot {
  uint64_t generation;

  ncclBufferTicket issue(uint64_t epoch, uint32_t block, uint64_t serial) noexcept {
    generation = serial;
    return {epoch, block, serial};
  }
  bool retire(uint64_t epoch, const ncclBufferTicket& ticket) noexcept {
    if (ticket.epoch != epoch || !generation || ticket.generation != generation) return false;
    generation = 0;
    return true;
  }
};

#endif
