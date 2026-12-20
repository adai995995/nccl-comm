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

// Bootstrap exchanges a snapshot. Only the subsequent AllGather1 offer pins a slot.
struct ncclFabricSlotMasks {
  uint8_t available; // empty or attachable
  uint8_t empty;
};
ncclFabricSlotMasks ncclDeviceFabricSlotMasks(struct ncclComm* comm);
uint8_t ncclDeviceFabricChooseSlot(uint64_t commHash, uint8_t available, uint8_t allEmpty, uint8_t anyEmpty);

// Offer a slot and its service endpoint through the existing AllGather1.
void ncclDeviceFabricOffer(struct ncclComm* comm, struct ncclPeerInfo* info);
void ncclDeviceFabricDestroyRegistry(struct ncclCudaContext* ctx);
ncclResult_t ncclFabricChannelPeers(struct ncclComm* comm, int channelId, struct ncclChannelPeer** host,
                                    struct ncclDevChannelPeer** device, cudaStream_t stream);
void ncclFabricFreePeerPages(struct ncclComm* comm);

// Release a reserved ticket if init fails before AllGather1 completes.
void ncclDeviceFabricReleaseTicket(struct ncclComm* comm);

// All ranks must agree on the slot and allocation policy, not on a founding communicator.
// Each context can join an existing slot or start its own service for this slot.
ncclResult_t ncclDeviceFabricTryBindIndependent(struct ncclComm* comm, bool cuMemHostEnabled);

// Propagate boundFabric reference to a splitShare child communicator.
void ncclDeviceFabricBindFromParent(struct ncclComm* child, struct ncclComm* parent);
void ncclCommRegistryPublish(struct ncclComm* comm);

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
