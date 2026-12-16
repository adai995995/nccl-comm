// SPDX-License-Identifier: Apache-2.0
#include "p2p_credit.h"
#include <algorithm>
#include <cassert>
#include <initializer_list>

// Compare the precomputed limit with advancing every slice in a Ring loop.
// The last chunk advances in full even when it contains only a partial slice.
static void checkLoop(uint64_t count, uint64_t elems, uint64_t chunks, int slices, int steps) {
  ncclRingTraffic ring = {count != 0, count != 0, count, elems, chunks};
  const uint64_t quantum = slices * steps;
  for (uint64_t previous : {0ull, 3ull, 9ull, (1ull << 40) + 3}) {
    const uint64_t start = (previous + quantum - 1) / quantum * quantum;
    uint64_t actual = start;
    for (uint64_t elem = 0; elem < count; elem += elems)
      for (uint64_t chunk = 0; chunk < chunks; chunk++)
        for (int slice = 0; slice < slices; slice++) actual += steps;
    assert(ring.endStep(start, quantum) == actual);
    const int depth = 8;
    // Model the unmodified waitPeer condition. Only the sender's wait
    // cursor is biased. The connection step and FIFO index never change.
    uint64_t cursor = start + depth;
    uint64_t cached = previous;
    assert(cached + depth < cursor + steps);
    uint64_t consumed = start;
    uint64_t published = ncclP2pWritableEnd(consumed, actual, depth);
    for (uint64_t sent = start; sent < actual; sent += steps) {
      assert(cursor % depth == sent % depth);
      if (cached + depth < cursor + steps) cached = published;
      if (cached + depth < cursor + steps) {
        // The FIFO is full. Let the receiver consume one slice.
        assert(sent == consumed + depth);
        consumed += steps;
        published = ncclP2pWritableEnd(consumed, actual, depth);
        cached = published;
      }
      assert(cached + depth >= cursor + steps);
      assert(cached == std::min(consumed + depth, actual));
      cursor += steps;
    }
    // Even after all the storage has been returned, the next work remains blocked.
    for (; consumed <= actual; consumed += steps) {
      published = ncclP2pWritableEnd(consumed, actual, depth);
      assert(published == actual);
      assert(published + depth < cursor + steps);
    }
    if (actual != start) assert(cached == actual);
  }
}

int main() {
  for (uint64_t ranks : {2, 3, 7, 8, 16, 33}) {
    const uint64_t chunk = 512;
    for (uint64_t n : {0ull, 1ull, 511ull, 512ull, 513ull, 16385ull}) {
      checkLoop(n, ranks * chunk, 2 * (ranks - 1), 2, 2); // AllReduce
      checkLoop(n, chunk, ranks - 1, 2, 2); // AllGather and ReduceScatter
      checkLoop(n, chunk, 1, 1, 1); // Active Broadcast and Reduce directions
    }
  }
}
