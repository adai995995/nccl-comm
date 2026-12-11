/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef NCCL_FABRIC_DEVICE_FABRIC_H_
#define NCCL_FABRIC_DEVICE_FABRIC_H_

#include "nccl.h"
#include <cuda_runtime.h>
#include <stdint.h>
#include <vector>

struct ncclComm;
struct ncclCudaContext;
struct ncclSharedResources;
struct ncclNvlsSharedRes;
struct ncclChannelPeer;
struct ncclDevChannelPeer;
struct ncclFabricAtlas;

struct ncclPhysPeerKey {
  cudaUUID_t gpuUuid;
  uint64_t rawHostHash;
  uint64_t rawPidHash;

  bool operator==(const ncclPhysPeerKey& o) const;
};

int ncclFabricShareEnabled();
int ncclFabricMaxSlots();

// Reserve an exclusive attachment ticket on an eligible DeviceFabric slot on
// this context before AllGather1. Returns 0 when no eligible slot should bind.
uint64_t ncclDeviceFabricTryReserveTicket(struct ncclComm* comm);

// Release a reserved ticket if init fails before AllGather1 completes.
void ncclDeviceFabricReleaseTicket(struct ncclComm* comm);

// After AllGather1, attach an independent communicator to the reserved
// DeviceFabric slot if and only if all ranks unanimously advertised the same
// fabricCandidateId and all physical peers exist in the fabric table.
ncclResult_t ncclDeviceFabricTryBindIndependent(struct ncclComm* comm, bool cuMemHostEnabled);

// Propagate boundFabric reference to a splitShare child communicator.
void ncclDeviceFabricBindFromParent(struct ncclComm* child, struct ncclComm* parent);

// Publish a newly initialized root communicator's resources into an available
// DeviceFabric slot on the current CUDA context.
ncclResult_t ncclDeviceFabricPublishRoot(struct ncclComm* comm);

// NVLS clique lookup/registration by physical local peer set + head set.
bool ncclDeviceFabricMatchNvlsClique(struct ncclComm* comm,
                                     struct ncclNvlsSharedRes** outRes,
                                     struct ncclChannelPeer* outOwnerPeers[64],
                                     struct ncclDevChannelPeer* outOwnerDevPeers[64],
                                     std::vector<int>* outSlotMap);
void ncclDeviceFabricRegisterNvlsClique(struct ncclComm* comm, struct ncclNvlsSharedRes* nvlsRes);
void ncclDeviceFabricUnregisterNvlsClique(struct ncclComm* comm, struct ncclNvlsSharedRes* nvlsRes);

bool ncclDeviceFabricGetNvlsTuning(struct ncclComm* comm, int* outMaxChannels,
                                   int* outChunkSize, int* outTreeMaxChunkSize);
int ncclDeviceFabricMaxNvlsChannels(struct ncclComm* comm);

// Retire the matching DeviceFabric slot from accepting future attachments when
// an attached communicator aborts. Does not trigger asymmetric collective
// rebuilds on surviving communicators.
void ncclDeviceFabricRetireOnAbort(struct ncclComm* comm);

// Launch-prep hook and explicit collective standalone detachment/rebuild.
void ncclDeviceFabricOnCommPrep(struct ncclComm* comm);
bool ncclDeviceFabricNeedsRebuild(const struct ncclComm* comm);
ncclResult_t ncclDeviceFabricRebuildComm(struct ncclComm* comm);
ncclResult_t ncclDeviceFabricDetachComm(struct ncclComm* comm);

// Drop comm->boundFabric reference during commFree().
void ncclDeviceFabricReleaseBound(struct ncclComm* comm);

// Called from commDestroySync when sharedRes->refCount reaches 0.
void ncclDeviceFabricOnSharedResDestroy(struct ncclComm* comm, struct ncclSharedResources* sharedRes);

#endif
