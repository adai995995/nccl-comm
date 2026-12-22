// SPDX-License-Identifier: Apache-2.0
// c++ -std=c++14 -pthread -Isrc/fabric tests/device_context/test_buffer_pool.cc
#define NCCL_POOL_HOST_TEST
#include "buffer_pool.h"
#include "virtual_buffer.h"
#include "plan_bindings.h"
#include <cassert>
#include <thread>
#include <vector>

struct ncclBufferArena {};
struct FixedView {
  char* base;
  size_t bytes;
  void retain() { assert(false); }
};

static void growth() {
  // Activation and graph replay may observe very different demand.
  for (unsigned work = 1; work <= 65; ++work) {
    assert(ncclPoolBatch(0, work, 0, work) == work);
    assert(!ncclPoolBatch(work, work, 0, 20 * work));
    for (unsigned n = work; n < 4 * work; ++n) {
      for (unsigned backlog = 1; backlog <= 2 * work; ++backlog) {
        unsigned live = n + backlog;
        unsigned b = ncclPoolBatch(n, work, backlog, live);
        assert(b && n + b <= live && b <= work - n % work);
        assert(ncclPoolBatch(n, work, backlog, n) == 1); // lost page
      }
    }
  }
}

static void capacity() {
  ncclPoolDemand d = {};
  // Two directions of one work. A later work is sequential, and its
  // larger, isolated FIFO must not change the first work's packing.
  assert(d.add(0, 4) && d.add(0, 4) && d.add(0, 4));
  assert(d.peak == 12 && d.largest == 4);
  assert(d.add(9, 7) && d.peak == 12 && d.largest == 4);
  assert(d.add(9, 5) && d.peak == 12 && d.largest == 7);
  assert(d.add(10, 1) && !d.add(10, SIZE_MAX) && !d.add(10, 0));
  assert(d.current == 1 && d.peak == 12);
  assert(d.add(11, 16) && d.peak == 16 && d.largest == 16);
}

int main() {
  growth();
  capacity();
  ncclBufferArena pool;
  char base[32];
  ncclVirtualBuffer<FixedView> v = {};
  FixedView f = {base, sizeof(base)};
  assert(!v.bindArena(nullptr, base, 16));
  assert(v.bindArena(&pool, base, 16));
  assert(v.matches(base, 16) && !v.matches(base, 8));
  assert(!v.tryBind(&f, 0, 16) && !v.bindArena(&pool, base, 16));
  ncclBufferBinding b = {};
  b.type = ncclBufferBinding::Pooled;
  b.arena = v.arena;
  ncclBufferBindings plan = {};
  plan.count(b);
  assert(plan.pooled == 1 && !plan.ranges && !plan.unknown && !b.pageId);
  assert(!v.detach() && !v.resolve());

  ncclPoolSlot slot;
  ncclPoolLease a{&slot, slot.claim()};
  assert(a.generation && !slot.claim());
  auto late = a;
  assert(a.retire() && !a.retire());
  ncclPoolLease replay{&slot, slot.claim()};
  assert(replay.generation != late.generation && !late.retire());
  assert(!slot.claim() && replay.retire());

  // Simulate independent progress owners. A plain counter is safe only
  // if claim and release give mutually exclusive, ordered access.
  unsigned writes = 0;
  std::vector<std::thread> workers;
  for (int i = 0; i < 8; ++i) {
    workers.emplace_back([&] {
      for (int j = 0; j < 10000; ++j) {
        uint64_t ticket;
        while (!(ticket = slot.claim())) std::this_thread::yield();
        ++writes;
        assert(slot.release(ticket));
      }
    });
  }
  for (auto& worker : workers) worker.join();
  assert(writes == 80000);
}
