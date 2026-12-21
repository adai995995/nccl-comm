// SPDX-License-Identifier: Apache-2.0
#ifndef NCCL_FABRIC_BUFFER_PLAN_H_
#define NCCL_FABRIC_BUFFER_PLAN_H_

#include <stdint.h>
#include "plan_bindings.h"

struct ncclComm;
struct ncclKernelComm;
struct ncclKernelPlan;
struct ncclConnector;
struct ncclProxyOp;

enum ncclBufferRoute : uint8_t {
  ncclBufferConnectors, ncclBufferSymmetric, ncclBufferGenk,
  ncclBufferGinRail, ncclBufferGinDirect, ncclBufferCe, ncclBufferRma
};

// A compiled view, owned by the kernel plan. The real device table and
// symmetric resource windows are owned by the communicator. No graph can
// capture a pointer into host planning scratch. All masks can overlap.
struct ncclBufferPlan {
  ncclKernelComm* table;
  uint64_t fixedChannels[2]; // recv/send with a validated SIMPLE binding
  uint64_t nativeChannels;   // transport-specific storage or bypass
  uint64_t registeredChannels;
  uint32_t edges, fixed;
  uint8_t protocols, registration;
  ncclBufferRoute route;
  ncclBufferBindings bindings;

  // Work-level information is required even when no connector is visited
  // (e.g. local NVLS). A registration alone cannot prove a FIFO is unused.
  void work(unsigned channel, unsigned proto, unsigned reg, bool native) {
    const uint64_t bit = uint64_t(1) << channel;
    if (proto < 8) protocols |= uint8_t(1u << proto);
    registration |= uint8_t(reg);
    if (reg) registeredChannels |= bit;
    if (native) nativeChannels |= bit;
  }

  void edge(unsigned channel, bool send, bool bound) {
    const uint64_t bit = uint64_t(1) << channel;
    ++edges;
    if (bound) {
      ++fixed;
      fixedChannels[send] |= bit;
    } else {
      nativeChannels |= bit;
    }
  }
};

bool ncclBufferPlanBindEdge(ncclComm*, ncclKernelPlan*, ncclConnector*, const ncclProxyOp*,
                            int peer, bool send, int index);
bool ncclBufferPlanResolve(ncclComm*, ncclKernelPlan*);
void ncclBufferPlanPersist(ncclComm*, ncclKernelPlan*);
void ncclBufferPlanRelease(ncclComm*, ncclKernelPlan*);
void ncclBufferPlanReport(const ncclComm*, const ncclKernelPlan*);

#ifdef NCCL_BUFFER_PLAN_TRACE
#include "nccl.h"
void ncclBufferTraceInit(ncclComm*, ncclKernelComm*, cudaStream_t);
void ncclBufferTraceDump(ncclComm*);
void ncclBufferTraceFree(ncclComm*);
void ncclBufferPlanBegin(ncclComm*, ncclKernelPlan*);
void ncclBufferPlanObserve(ncclComm*, const ncclConnector*, const ncclProxyOp*, int peer, bool send, int index);
void ncclBufferPlanEnd(ncclComm*, const ncclKernelPlan*);
#endif
#endif
