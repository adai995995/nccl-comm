// SPDX-License-Identifier: Apache-2.0
#ifndef NCCL_FABRIC_P2P_PROTOCOL_H_
#define NCCL_FABRIC_P2P_PROTOCOL_H_

#include "comm.h"

// Aggregate actual protocols across a group after tuning. A caller that
// lowers into tasks *after* preconnect must conservatively request all.
static inline void ncclP2pRequireProtocol(ncclComm* comm, int algo, int proto, bool* connect, bool* need) {
  if (!comm->p2pMayDefer || (algo != NCCL_ALGO_RING && algo != NCCL_ALGO_TREE)) return;
  const unsigned mask = unsigned(proto) < NCCL_NUM_PROTOCOLS ? 1u << proto : (1u << NCCL_NUM_PROTOCOLS) - 1;
  comm->p2pRequired[algo] |= mask;
  if (mask & comm->p2pMissing[algo]) {
    connect[algo] = true;
    *need = true;
  }
}

#endif
