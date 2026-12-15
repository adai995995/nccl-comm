// SPDX-License-Identifier: Apache-2.0
#ifndef NCCL_FABRIC_BUFFER_PLAN_H_
#define NCCL_FABRIC_BUFFER_PLAN_H_

#ifdef NCCL_BUFFER_PLAN_TRACE
#include "nccl.h"

struct ncclComm;
struct ncclKernelComm;
struct ncclKernelPlan;
struct ncclConnector;
struct ncclProxyOp;

void ncclBufferTraceInit(ncclComm*, ncclKernelComm*, cudaStream_t);
void ncclBufferTraceDump(ncclComm*);
void ncclBufferTraceFree(ncclComm*);
void ncclBufferPlanBegin(ncclComm*, ncclKernelPlan*);
void ncclBufferPlanObserve(ncclComm*, const ncclConnector*, const ncclProxyOp*, int peer, bool send, int index);
void ncclBufferPlanEnd(ncclComm*, const ncclKernelPlan*);
#endif
#endif
