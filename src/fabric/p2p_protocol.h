// SPDX-License-Identifier: Apache-2.0
#ifndef NCCL_FABRIC_P2P_PROTOCOL_H_
#define NCCL_FABRIC_P2P_PROTOCOL_H_

#include "comm.h"

// Accumulate after tuning, including when the algorithm was already connected.
// A group containing both LL and SIMPLE must prepare the union before launch.
// This is per-algorithm scheduling state. Each physical connector independently
// remembers whether its FIFO is present, including across communicator reuse.
static inline void ncclP2pRequireProtocol(ncclComm* comm, int algo, int proto, bool* connect, bool* need) {
  if (!comm->p2pSimpleDefer || (algo != NCCL_ALGO_RING && algo != NCCL_ALGO_TREE)) return;
  if (proto == NCCL_PROTO_LL || proto == NCCL_PROTO_LL128) return;
  const unsigned bit = 1u << algo;
  comm->p2pNeedSimple |= bit;
  if (comm->p2pDeferredAlgos & bit) {
    connect[algo] = true;
    *need = true;
  }
}

#ifdef NCCL_P2P_CREDITS
// Batched AllGatherV uses Ring connectors without bounded credits. Request
// their ordinary FIFOs once. A *first* connection must still negotiate Ring
// capabilities across all ranks, including ranks without any alias.
static inline void ncclP2pRequirePrivateRing(ncclComm* comm, const bool* connect) {
  if (!comm->p2pHasAlias || comm->p2pRingPrivate) return;
  comm->p2pRingPrivate = true;
  if (comm->initAlgoChannels[NCCL_ALGO_RING] && !connect[NCCL_ALGO_RING])
    comm->p2pDeferredAlgos |= 1u << NCCL_ALGO_RING;
}
#endif

#endif
