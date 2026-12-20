// SPDX-License-Identifier: Apache-2.0
#include "comm_registry.h"
#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstdint>
#include <thread>

static void lifecycle() {
  ncclCommRegistry ctx, other;
  ncclCommRegistryEntry a = {}, b = {}, c = {}, failed = {}, separate = {};
  ncclCommSnapshot rows[3] = {};
  uint64_t shared = 0, independent = 0, replacement = 0;
  assert(ctx.snapshot(nullptr, 0) == 0);
  ctx.begin(&a, 77, 2, 8);
  assert(ctx.snapshot(rows, 1) == 1 && rows[0].localId == 1);
  assert(rows[0].state == 1 && !rows[0].resourceId);
  ctx.publish(&a, &shared, 4, 2, 1);
  ctx.begin(&failed, 78, 0, 2);
  ctx.begin(&b, 77, 2, 8);
  ctx.remove(&failed); // Roll back an initializer in the middle of the list.
  ctx.remove(&failed);
  ctx.publish(&b, &shared, 4, 2, 1);
  ctx.begin(&c, 77, 2, 8);
  ctx.publish(&c, &independent, 4, 2, 0);
  assert(shared && independent && shared != independent);

  // A count from an earlier snapshot can be stale. Never return partial data.
  assert(ctx.snapshot(nullptr, 0) == 3);
  rows[0].localId = 0;
  assert(ctx.snapshot(rows, 2) == 3 && !rows[0].localId && !rows[1].localId);
  assert(ctx.snapshot(rows, 3) == 3);
  std::sort(rows, rows + 3, [](const auto& x, const auto& y) { return x.localId < y.localId; });
  assert(rows[0].localId == 1 && rows[1].localId > 1 && rows[2].localId > rows[1].localId);
  for (int i = 0; i < 3; ++i) {
    const auto& r = rows[i];
    assert(r.state == 2 && r.commHash == 77 && r.rank == 2 && r.nRanks == 8);
    assert(r.localRanks == 4 && r.nNodes == 2);
    assert(r.resourceId == (i < 2 ? shared : independent) && r.fabricSlot == (i < 2 ? 1 : 0));
  }
  const uint64_t bId = rows[1].localId;
  ctx.retire(&a);
  ctx.publish(&a, &shared, 4, 2, 1); // A late publish must not revive it.
  ctx.remove(&c);
  assert(ctx.snapshot(rows, 2) == 2);
  const auto& retiring = rows[rows[0].localId == 1 ? 0 : 1];
  assert(retiring.localId == 1 && retiring.state == 3);
  ctx.remove(&a);
  assert(ctx.snapshot(rows, 1) == 1 && rows[0].localId == bId && rows[0].resourceId == shared);
  ctx.unbind(&b);
  assert(ctx.snapshot(rows, 1) == 1 && rows[0].localId == bId);
  assert(!rows[0].resourceId && !rows[0].fabricSlot);
  ctx.publish(&b, &replacement, 4, 2, 1);
  assert(replacement && replacement != shared && ctx.snapshot(rows, 1) == 1);
  assert(rows[0].localId == bId && rows[0].resourceId == replacement && rows[0].state == 2);
  other.begin(&separate, 77, 2, 8);
  assert(other.snapshot(rows, 1) == 1 && rows[0].localId == 1);
  ctx.remove(&b);
  assert(!ctx.snapshot(nullptr, 0) && other.snapshot(nullptr, 0) == 1);
  other.remove(&separate);
}

static void concurrentPublish() {
  ncclCommRegistry ctx;
  ncclCommRegistryEntry entries[2] = {};
  uint64_t shared = 0;
  std::atomic<int> ready{0};
  auto worker = [&](int i) {
    ctx.begin(entries + i, 99, i, 2);
    ++ready;
    while (ready.load() < 2) std::this_thread::yield();
    ctx.publish(entries + i, &shared, 2, 1, 1);
  };
  std::thread a(worker, 0), b(worker, 1);
  a.join();
  b.join();
  ncclCommSnapshot rows[2] = {};
  assert(ctx.snapshot(rows, 2) == 2 && rows[0].localId != rows[1].localId);
  assert(shared && rows[0].resourceId == shared && rows[1].resourceId == shared);
  for (auto& e : entries) ctx.remove(&e);
}

static void concurrentSnapshot() {
  ncclCommRegistry ctx;
  std::atomic<bool> published{false}, observed{false}, done{false};
  std::thread writer([&] {
    ncclCommRegistryEntry entry = {};
    uint64_t shared = 0;
    for (int i = 1; i <= 2000; ++i) {
      entry = {}; // Reuse exactly the same storage for a different communicator.
      ctx.begin(&entry, i, i % 8, 8);
      ctx.publish(&entry, &shared, 4, 2, 1);
      if (i == 1) {
        published = true;
        while (!observed.load()) std::this_thread::yield();
      }
      ctx.retire(&entry);
      ctx.remove(&entry);
    }
    done = true;
  });
  ncclCommSnapshot last = {};
  while (!published.load()) std::this_thread::yield();
  assert(ctx.snapshot(&last, 1) == 1 && last.state == 2 && last.localId == 1);
  observed = true;
  while (!done.load()) {
    ncclCommSnapshot r = {};
    if (!ctx.snapshot(&r, 1)) continue;
    assert(r.localId && r.localId >= last.localId && r.nRanks == 8);
    assert(r.rank == int(r.commHash % 8) && r.state >= 1 && r.state <= 3);
    if (r.localId == last.localId) assert(r.commHash == last.commHash && r.state >= last.state);
    if (r.state == 2) {
      assert(r.resourceId && r.localRanks == 4 && r.nNodes == 2 && r.fabricSlot == 1);
    }
    last = r;
  }
  writer.join();
  assert(!ctx.snapshot(nullptr, 0));
}

int main() {
  lifecycle();
  concurrentPublish();
  concurrentSnapshot();
}
