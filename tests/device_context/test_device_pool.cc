// SPDX-License-Identifier: Apache-2.0
#include "device_pool.h"
#include "buffer_prepare.h"
#include "net_recv_pool.h"
#include <cassert>
#include <set>

int main() {
  struct Peer { unsigned devicePoolMask; };
  Peer peers[] = {{1}, {2}, {4}};
  assert(ncclDevicePoolUnion(peers, 3) == 7);
  peers[1].devicePoolMask = 0;
  assert(ncclDevicePoolUnion(peers, 3) == 0);

  ncclDevicePoolViews views;
  const int old = views.get(51, 2, 5, 7);
  const int native = views.get(51, 1, 3, 0);
  assert(native != old && views.get(51, 0, 2, 0) == native);
  std::set<int> unique = {old, native};
  for (int r = 0; r < 1024; ++r) {
    if (r != 5) assert(unique.insert(views.get(51, 2, r, 7)).second);
    assert(unique.insert(views.get(51, 3, r, 7)).second);
    assert(unique.insert(views.get(51, 2, r, 4)).second);
    assert(unique.insert(views.get(33, 2, r, 7)).second);
  }
  assert(views.get(51, 2, 5, 7) == old);

  // Same endpoint / rank / channel. Two groups must see different control
  // objects; an explicit child keeps its parent's identity, even on remap.
  for (unsigned protocols : {0u, 7u}) {
    int a = views.get(51, 2, 5, protocols, 1);
    int b = views.get(51, 2, 5, protocols, 2);
    assert(a != b && a != old && a != native);
    assert(views.get(51, 2, 5, protocols, 1) == a);
    if (!protocols) assert(views.get(51, 0, 1, protocols, 1) == a);
  }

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
  ncclBufferReservation reuse(prep, {ncclPrepareNetSend, 4096, 1, 0, 1, 1});
  assert(!reuse.grow && !reuse.uncovered);
  ncclBufferReservation conflict(prep, {ncclPrepareNetSend, 4096, 1, 0, 0, 1});
  assert(!conflict.grow && conflict.uncovered == 1);
  ncclNetRecvQueue tq = {}, rq = {};
  tq.epoch = tx.id;
  rq.epoch = rx.id;
  ncclNetRecvWaiter first = {}, later = {}, reverse = {};
  tq.append(&first);
  tq.append(&later);
  rq.append(&reverse);
  assert(tq.acquire(&first) && rq.acquire(&reverse));
  assert(rq.complete(&reverse) && !tq.acquire(&later));
  assert(tq.complete(&first) && tq.acquire(&later));
  assert(tq.complete(&later));
  tx.retire();
  rx.retire();
  assert(!prep.snapshot().resident);
}
