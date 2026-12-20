// SPDX-License-Identifier: Apache-2.0
// CPU-only: exercise the same intrusive progress queue as NET receives.
#include "net_recv_pool.h"
#include <cassert>

int main() {
  ncclNetRecvQueue q = {}, other = {};
  q.epoch = 42;
  other.epoch = 43;
  ncclNetRecvWaiter a = {}, b = {}, c = {}, d = {};
  // A2 is not active yet. B1 must not jump ahead when A1 leaves.
  q.append(&a);
  q.append(&b);
  q.append(&c);
  other.append(&d);
  assert(q.acquire(&a) && other.acquire(&d));
  assert(!q.acquire(&c) && !q.complete(&c));
  auto stale = a.ticket;
  assert(!other.slot.retire(other.epoch, stale));
  assert(q.cancelPost(&a));
  assert(!q.acquire(&b) && q.acquire(&a));
  assert(!q.slot.retire(q.epoch, stale));
  assert(q.complete(&a) && !q.complete(&a));
  assert(!q.acquire(&c) && q.acquire(&b));
  assert(q.complete(&b) && q.acquire(&c) && q.complete(&c));
  assert(other.complete(&d));
  for (int i = 0; i < 10000; ++i) {
    q.append(&a);
    q.append(&b);
    q.append(&c);
    q.remove(&b);
    q.remove(&a);
    assert(!q.poisoned && q.acquire(&c) && q.complete(&c));
    assert(!q.first && !q.last && !q.slot.generation);
  }
  q.append(&a);
  q.append(&b);
  assert(q.acquire(&a));
  q.remove(&a);
  assert(q.poisoned && !q.acquire(&b));
  q.remove(&b);
  assert(!q.first && !q.last);
}
