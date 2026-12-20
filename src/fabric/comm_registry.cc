// SPDX-License-Identifier: Apache-2.0
#include "comm_registry.h"

void ncclCommRegistry::begin(ncclCommRegistryEntry* e, uint64_t hash, int rank, int nRanks) {
  std::lock_guard<std::mutex> guard(mutex);
  if (e->row.state != ncclCommSnapshot::Detached) return;
  e->row = {nextComm++, hash, 0, rank, nRanks, 0, 0, 0, ncclCommSnapshot::Preparing};
  e->prev = nullptr;
  e->next = head;
  if (head) head->prev = e;
  head = e;
  ++count;
}

void ncclCommRegistry::publish(ncclCommRegistryEntry* e, uint64_t* resourceId, int localRanks, int nNodes,
                               int fabricSlot) {
  std::lock_guard<std::mutex> guard(mutex);
  if (e->row.state != ncclCommSnapshot::Preparing) return;
  if (*resourceId == 0) *resourceId = nextResource++;
  e->row.resourceId = *resourceId;
  e->row.localRanks = localRanks;
  e->row.nNodes = nNodes;
  e->row.fabricSlot = fabricSlot;
  e->row.state = ncclCommSnapshot::Ready;
}

void ncclCommRegistry::unbind(ncclCommRegistryEntry* e) {
  std::lock_guard<std::mutex> guard(mutex);
  if (e->row.state == ncclCommSnapshot::Ready) e->row.state = ncclCommSnapshot::Preparing;
  e->row.resourceId = 0;
  e->row.fabricSlot = 0;
}

void ncclCommRegistry::retire(ncclCommRegistryEntry* e) {
  std::lock_guard<std::mutex> guard(mutex);
  if (e->row.state != ncclCommSnapshot::Detached) e->row.state = ncclCommSnapshot::Retiring;
}

void ncclCommRegistry::remove(ncclCommRegistryEntry* e) {
  std::lock_guard<std::mutex> guard(mutex);
  if (e->row.state == ncclCommSnapshot::Detached) return;
  if (e->prev) e->prev->next = e->next;
  else head = e->next;
  if (e->next) e->next->prev = e->prev;
  *e = {};
  --count;
}

size_t ncclCommRegistry::snapshot(ncclCommSnapshot* rows, size_t capacity) const {
  std::lock_guard<std::mutex> guard(mutex);
  if (rows && capacity >= count) {
    for (auto* e = head; e; e = e->next) *rows++ = e->row;
  }
  return count;
}
