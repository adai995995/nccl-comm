// SPDX-License-Identifier: Apache-2.0
#ifndef NCCL_FABRIC_P2P_POOL_H_
#define NCCL_FABRIC_P2P_POOL_H_

#include <stdint.h>

// One receiver's Ring has at most one incoming edge per channel. Until the
// protocol can revoke remote writes, never give one entry to two distinct
// physical connectors. Uncovered edges retain their normal setup path.
struct ncclP2pPoolPlan {
  unsigned resident;
  unsigned demand;

  uint64_t reserve(uint64_t candidates) {
    uint64_t selected = 0;
    while (candidates && resident < demand) {
      selected |= candidates & -candidates;
      candidates &= candidates - 1;
      ++resident;
    }
    return selected;
  }

  static unsigned ordinal(uint64_t mask, int channel) {
    return __builtin_popcountll(mask & ((uint64_t(1) << channel) - 1));
  }
};

#endif
