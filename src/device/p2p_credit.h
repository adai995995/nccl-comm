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

// Publish an absolute, exclusive step. The wait role shifts its private
// cursor by one FIFO depth, cancelling waitPeer's implicit initial credits.
// This preserves the FIFO index and keeps zero-filled headers closed.
#ifdef __CUDACC__
__host__ __device__
#endif
inline uint64_t ncclP2pWritableEnd(uint64_t consumed, uint64_t end, int depth) {
  return consumed + depth < end ? consumed + depth : end;
}

#endif
