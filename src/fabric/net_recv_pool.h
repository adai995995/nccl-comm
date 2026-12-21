// SPDX-License-Identifier: Apache-2.0
#ifndef NCCL_FABRIC_NET_RECV_POOL_H_
#define NCCL_FABRIC_NET_RECV_POOL_H_

#include "buffer_lease.h"

// Each NET FIFO has a separate queue, including separate send and receive queues.
// Owned by one proxy progress thread. Enqueue when accepting the work,
// including work still behind nextPeer. Active-list order is NOT issue order.
struct ncclNetRecvQueue;
struct ncclNetRecvWaiter {
  ncclNetRecvQueue* queue;
  ncclNetRecvWaiter* prev;
  ncclNetRecvWaiter* next;
  ncclBufferTicket ticket;
};

struct ncclNetRecvQueue {
  ncclNetRecvWaiter* first;
  ncclNetRecvWaiter* last;
  uint64_t epoch;
  uint64_t serial;
  ncclBufferLeaseSlot slot;
  uintptr_t activeStream; // Local progress owner only. Valid while the ticket is live.
  bool poisoned;

  void append(ncclNetRecvWaiter* w) {
    w->queue = this;
    w->prev = last;
    w->next = nullptr;
    w->ticket = {};
    if (last) last->next = w;
    else first = w;
    last = w;
  }

  bool acquire(ncclNetRecvWaiter* w) {
    if (poisoned || !w || first != w || slot.generation) return false;
    if (++serial == 0) ++serial;
    w->ticket = slot.issue(epoch, 0, serial);
    return true;
  }

  // A null plugin request grants no DMA rights. Keep the caller's position.
  bool cancelPost(ncclNetRecvWaiter* w) {
    if (!w || w != first || !slot.retire(epoch, w->ticket)) return false;
    w->ticket = {};
    return true;
  }

  // RX waits for the GPU acknowledgement and the final irecvConsumed.
  // TX waits for the final send completion before returning its credits.
  bool complete(ncclNetRecvWaiter* w) {
    if (!cancelPost(w)) return false;
    remove(w);
    return true;
  }

  // Abort can unlink an arbitrary waiter. Once a post may be in flight,
  // fail closed until the page and all its network registrations are gone.
  void remove(ncclNetRecvWaiter* w) {
    if (!w || w->queue != this) return;
    if (w->ticket.generation) poisoned = true;
    if (w->prev) w->prev->next = w->next;
    else first = w->next;
    if (w->next) w->next->prev = w->prev;
    else last = w->prev;
    *w = {};
  }
};

#endif
