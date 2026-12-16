// SPDX-License-Identifier: Apache-2.0
#ifndef NCCL_P2P_CREDIT_H_
#define NCCL_P2P_CREDIT_H_

#include <stdint.h>

// Describe a Ring loop, including the last partially populated chunk. Each
// active direction advances by whole chunks, even for empty tail slices.
struct ncclRingTraffic {
  bool recv, send;
  uint64_t count, loopElems, chunksPerLoop;

#ifdef __CUDACC__
  __host__ __device__
#endif
  uint64_t endStep(uint64_t start, int stepsPerChunk) const {
    if (!count) return start;
    const uint64_t loops = count <= loopElems ? 1 : 1 + (count - 1) / loopElems;
    return start + loops * chunksPerLoop * stepsPerChunk;
  }
};

// waitPeer caches head and adds depth when testing the next slice. Encode
// min(head + depth, end) in that same representation. As in NET shared mode,
// unsigned subtraction intentionally wraps for fewer than depth credits.
#ifdef __CUDACC__
__host__ __device__
#endif
inline uint64_t ncclP2pBoundHead(uint64_t head, uint64_t end, int depth) {
  return head + depth > end ? end - depth : head;
}

#endif
