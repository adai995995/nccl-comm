// SPDX-License-Identifier: Apache-2.0
#pragma once

// Each lane in the first warp tracks one peer per direction. Only FIFOs
// touched by a nonempty operation or by LL flag cleanup produce a record.
// Measure the enclosing local primitive, including its credit/flag waits.
// This does not establish when the remote GPU has stopped using the FIFO.
struct ncclLlFifoTrace {
  uint64_t first = 0;
  int recvPeer = -1, sendPeer = -1;
  uint8_t recvIndex = 0, sendIndex = 0;
  bool received = false, sent = false;

  __device__ __forceinline__ void begin(int tid, int nr, int ns, const int* recv, const int* send, uint8_t ri,
                                        uint8_t si) {
    if (ncclShmem.args.bufferPlanId && ncclShmem.comm.bufferTrace && (tid < nr || tid < ns)) {
      first = globaltimer();
      if (tid < nr) recvPeer = recv[tid];
      if (tid < ns) sendPeer = send[tid];
      recvIndex = ri;
      sendIndex = si;
    }
  }

  __device__ __forceinline__ void emit(uint64_t last, int peer, uint8_t index, uint8_t send, uint8_t path) {
    auto* trace = ncclShmem.comm.bufferTrace;
    unsigned pos = atomicAdd(&trace->count, 1u);
    if (pos < ncclBufferGpuTrace::capacity) {
      trace->events[pos] = {first, last, peer, ncclShmem.args.bufferPlanId, uint8_t(ncclShmem.channelId),
                            index, send, path};
    }
  }

  __device__ __forceinline__ void finish(uint8_t path) {
    if (first) {
      const uint64_t last = globaltimer();
      if (received && recvPeer >= 0) emit(last, recvPeer, recvIndex, 0, path);
      if (sent && sendPeer >= 0) emit(last, sendPeer, sendIndex, 1, path);
    }
  }
};
