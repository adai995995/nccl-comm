// SPDX-License-Identifier: Apache-2.0
#include "buffer_manager.h"
#include "buffer_prepare.h"
#include <cassert>

// Opaque transport-owned nodes. This host test only publishes their addresses.
struct p2pCuMemProxyInfo {};
struct ncclNetFifoPage {};

static void contextPages() {
  // Distinct CUDA contexts may use the same device ordinal.
  auto* a = ncclBufferManagerCreate(0, false);
  auto* b = ncclBufferManagerCreate(0, true);
  auto* x = ncclBufferPages(a);
  auto* y = ncclBufferPages(b);
  assert(x && y && x != y && !ncclBufferPages(nullptr));
  assert(!x->p2pHeaders && !x->netPages && !y->p2pHeaders && !y->netPages);

  // Disabling accounting must not disable the page directory.
  char storage[256] = {};
  assert(!ncclBufferRegister(a, storage, sizeof(storage), ncclBufferP2pHeader, 0, 1, 0, -1));
  auto* tracked = ncclBufferRegister(b, storage, sizeof(storage), ncclBufferP2pHeader, 0, 1, 0, -1);
  assert(tracked && ncclBufferSummary(b).residentBytes == sizeof(storage));
  assert(!ncclBufferSummary(a).registered && !ncclBufferSummary(a).errors);
  p2pCuMemProxyInfo header;
  ncclNetFifoPage fifo; // A disconnected, deregistered physical page.
  {
    std::lock_guard<std::mutex> guard(x->mutex);
    x->p2pHeaders = &header;
    x->netPages = &fifo;
  }
  assert(!y->p2pHeaders && !y->netPages);
  ncclBufferUnregister(tracked);
  ncclBufferManagerDestroy(b);
  assert(!b && !ncclBufferPages(b));

  // A subsequent proxy in context A sees the original directory and entries.
  auto* survivor = ncclBufferPages(a);
  assert(survivor == x);
  {
    std::lock_guard<std::mutex> guard(survivor->mutex);
    assert(survivor->p2pHeaders == &header && survivor->netPages == &fifo);
    survivor->p2pHeaders = nullptr;
    survivor->netPages = nullptr;
  }
  ncclBufferManagerDestroy(a);
  assert(!a);
}

int main() {
  contextPages();
  ncclBufferPreparation prep(8192);
  ncclPreparedPage tx = {}, rx = {};
  ncclBufferReservation send(prep, {ncclPrepareNetSend, 4096, 1, 0, 0, 1});
  ncclBufferReservation recv(prep, {ncclPrepareNet, 4096, 1, 0, 0, 1});
  send.attach(tx);
  recv.attach(rx);
  tx.publish();
  rx.publish();
  auto snapshot = prep.snapshot();
  assert(snapshot.resident == 8192 && snapshot.byKind[ncclPrepareNetSend] == 4096);
  // A live FIFO cannot provide capacity for an unrelated connection.
  ncclBufferReservation conflict(prep, {ncclPrepareNetSend, 4096, 1, 0, 0, 1});
  assert(!conflict.grow && conflict.uncovered == 1 && !prep.snapshot().ordered);
  tx.retire();
  assert(prep.snapshot().resident == 4096 && prep.snapshot().byKind[ncclPrepareNet] == 4096);
  rx.retire();
  assert(!prep.snapshot().resident);
}
