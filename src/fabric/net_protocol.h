// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <stdint.h>

// The receiver may inherit arbitrary data, including flags identical to a
// new step. Invalidate only slots that this lease can touch. For physical
// slot s a valid flag is always congruent to s+1 modulo the step count,
// even across LL's 32-bit wrap. s itself is therefore never a valid flag.
struct ncclLlHandoff {
  static constexpr int address = 0, firstStep = 1;
  static constexpr unsigned cancelled = 1u << 31; // No peer bit, no subsequent memory access.
#ifdef __CUDACC__
  __host__ __device__
#endif
  static constexpr unsigned slots(uint64_t first, uint64_t end, unsigned depth) {
    return end > first ? (end - first < depth ? unsigned(end - first) : depth) : 0;
  }

#ifdef __CUDACC__
  __host__ __device__
#endif
  static constexpr unsigned invalidFlag(uint64_t step, unsigned depth) {
    return unsigned(step % depth);
  }
};
