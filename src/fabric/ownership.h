/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *************************************************************************/
#ifndef NCCL_FABRIC_OWNERSHIP_H_
#define NCCL_FABRIC_OWNERSHIP_H_

#include "nccl.h"
struct ncclComm;
struct ncclSharedResources;
struct ncclPeerInfo;

void ncclFabricOfferReclaim(struct ncclPeerInfo* info);
ncclResult_t ncclFabricInitLedger(struct ncclComm* comm);
void ncclFabricDeleteLedger(struct ncclSharedResources* shared);
void ncclFabricUse(struct ncclComm* comm, int channel, int peer, bool send, int index);
void ncclFabricSubmitted(struct ncclComm* comm);
void ncclFabricForget(struct ncclComm* comm);
ncclResult_t ncclFabricFinalizeEdges(struct ncclComm* comm, bool drained);
#endif
