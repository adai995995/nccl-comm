// SPDX-License-Identifier: Apache-2.0
#include "elastic_plan.h"
#include <cassert>

struct ncclProxyConnection {
  unsigned calls, target;
};

int main() {
  ncclElasticPlan demand;
  ncclElasticPlan::Entry scratch[16];
  unsigned used = 0;
  auto allocate = [&] {
    assert(used < 16);
    return &scratch[used++];
  };
  auto request = [](ncclProxyConnection* conn, unsigned width) {
    assert(width > 1 && width > conn->target);
    ++conn->calls;
    conn->target = width;
  };
  int tx, rx, distinctChannel, stream1, stream2;
  ncclProxyConnection a{}, b{}, c{}, d{}, x{}, y{}, z{};
  demand.observe(nullptr, nullptr, &a, allocate);
  demand.observe(&tx, nullptr, nullptr, allocate);
  assert(!used);

  // Same launch stream (including the default) or same connector: queue.
  for (int i = 0; i < 1024; ++i) {
    demand.observe(&tx, nullptr, &a, allocate);
    demand.observe(&tx, nullptr, &b, allocate);
    demand.observe(&rx, nullptr, &x, allocate);
    demand.observe(&rx, &stream1, &x, allocate);
    demand.observe(&distinctChannel, &stream1, &z, allocate);
    demand.prepare(request);
  }
  assert(used == 5 && !a.calls && !b.calls && !x.calls && !z.calls);

  // A later clique can contribute another independent stream and new
  // connections. Only the shared page can benefit from growing.
  demand.observe(&tx, &stream1, &c, allocate);
  demand.prepare(request);
  assert(a.target == 2 && b.target == 2 && c.target == 2 && !x.calls && !z.calls);
  demand.observe(&tx, &stream1, &d, allocate);
  demand.prepare(request);
  assert(a.calls == 1 && b.calls == 1 && c.calls == 1 && d.target == 2);

  demand.observe(&tx, &stream2, &d, allocate);
  demand.observe(&rx, &stream1, &y, allocate);
  demand.prepare(request);
  assert(a.target == 3 && b.target == 3 && c.target == 3 && d.target == 3);
  assert(x.target == 2 && y.target == 2 && !z.calls);
  demand.prepare(request);
  assert(a.calls == 2 && b.calls == 2 && c.calls == 2 && d.calls == 2 && used == 9);

  // Subsequent groups cannot inherit old parallelism from this batch.
  ncclElasticPlan next;
  next.observe(&tx, &stream2, &a, allocate);
  next.prepare(request);
  assert(a.calls == 2);
}
