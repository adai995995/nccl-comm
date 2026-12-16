// SPDX-License-Identifier: Apache-2.0
#include "p2p_pool.h"
#include <cassert>

int main() {
  // Candidate masks are per physical peer. Their shared budget is per slot.
  ncclP2pPoolPlan initial = {0, 4};
  const uint64_t high = uint64_t(1) << 63;
  const uint64_t sparse = high | 0x11;
  assert(initial.reserve(sparse) == sparse);
  assert(initial.reserve(0x62) == 2);
  assert(initial.resident == 4);
  assert(ncclP2pPoolPlan::ordinal(sparse, 0) == 0);
  assert(ncclP2pPoolPlan::ordinal(sparse, 4) == 1);
  assert(ncclP2pPoolPlan::ordinal(sparse, 63) == 2);

  // Repeated and smaller routes cannot grow the pool or steal a live slice.
  assert(initial.reserve(high) == 0);
  ncclP2pPoolPlan small = {initial.resident, 2};
  assert(small.reserve(3) == 0);
  ncclP2pPoolPlan grow = {small.resident, 7};
  assert(grow.reserve(0) == 0);
  assert(grow.reserve(0x1f0) == 0x70);
  assert(grow.resident == 7);

  for (unsigned count = 0; count <= 64; ++count) {
    ncclP2pPoolPlan all = {0, count};
    uint64_t mask = all.reserve(UINT64_MAX);
    assert(unsigned(__builtin_popcountll(mask)) == count);
    assert(all.reserve(UINT64_MAX) == 0);
  }
}
