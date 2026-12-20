// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <mutex>
#include <stddef.h>
#include <stdint.h>

// Local metadata only. Neither ID is a wire ID or a grant to use a buffer.
struct ncclCommSnapshot {
  enum State { Detached, Preparing, Ready, Retiring };
  uint64_t localId, commHash, resourceId;
  int rank, nRanks, localRanks, nNodes;
  int fabricSlot; // One-based. Zero means no Fabric binding.
  int state;
};

// Embedded in a zero-initialized communicator. No extra reference to its owner.
struct ncclCommRegistryEntry {
  ncclCommRegistryEntry *prev, *next;
  ncclCommSnapshot row;
};

class ncclCommRegistry {
public:
  void begin(ncclCommRegistryEntry* e, uint64_t hash, int rank, int nRanks);
  // resourceId belongs to the shared resource instance. Access it only here.
  void publish(ncclCommRegistryEntry* e, uint64_t* resourceId, int localRanks, int nNodes, int fabricSlot);
  void unbind(ncclCommRegistryEntry* e);
  void retire(ncclCommRegistryEntry* e);
  void remove(ncclCommRegistryEntry* e);

  // The caller pins the context and supplies storage. No partial snapshots.
  // If the return value exceeds capacity, resize outside the lock and retry.
  size_t snapshot(ncclCommSnapshot* rows, size_t capacity) const;

private:
  friend class ncclResourceRegistry; // Read-only join under both registry locks.
  mutable std::mutex mutex;
  ncclCommRegistryEntry* head = nullptr;
  size_t count = 0;
  uint64_t nextComm = 1, nextResource = 1;
};
