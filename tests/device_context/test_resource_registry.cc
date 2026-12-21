// SPDX-License-Identifier: Apache-2.0
#include "comm_registry.h"
#include "resource_registry.h"
#include <atomic>
#include <cassert>
#include <thread>

struct ncclConnector {};
using Registry = ncclResourceRegistry;
static constexpr Registry::Edge recv = {1, 3, false, 0, 7};

static void sharedPage() {
  ncclCommRegistry comms;
  Registry registry;
  ncclCommRegistryEntry a{}, b{};
  ncclConnector x, y;
  uint64_t shared = 0, replacement = 0;
  ncclResourceRow rows[4]{};
  comms.begin(&a, 42, 0, 4);
  comms.begin(&b, 42, 0, 4);
  const auto first = a.row.localId, second = b.row.localId;
  assert(registry.use(first, &x, recv));
  assert(!registry.use(first, &x, recv));
  assert(registry.snapshot(comms, nullptr, 0) == 0); // Eager setup before publication.
  comms.publish(&a, &shared, 2, 2);
  assert(registry.snapshot(comms, rows, 4) == 1);
  const auto old = rows[0].connectionId;
  assert(old && !rows[0].pageId && rows[0].kind == Registry::Unknown);
  assert(rows[0].peer == recv.physicalPeer && rows[0].channel == recv.channel);

  registry.addPage(1, Registry::NetPool, 128);
  registry.bind(&x, 1, 2, 0, 128);
  registry.bind(&y, 1, 2, 0, 128);
  assert(registry.use(second, &x, recv));
  assert(registry.use(second, &y, {2, 3, false, 0, 8}));
  comms.publish(&b, &shared, 2, 2);
  rows[0].pageId = 999;
  assert(registry.snapshot(comms, rows, 3) == 4 && rows[0].pageId == 999);
  assert(registry.snapshot(comms, rows, 4) == 4);
  size_t capacity = 0;
  int oldUsers = 0;
  for (const auto& row : rows) {
    assert(row.pageId == 1 && row.kind == Registry::NetPool);
    capacity += row.requested;
    if (!row.connectionId) continue;
    assert(row.resourceId == shared && row.bytes == 128 && !row.requested);
    assert((row.connectionId == old) == (row.peer == 7));
    oldUsers += row.connectionId == old;
  }
  assert(capacity == 128 && oldUsers == 2);
  comms.retire(&a);
  assert(registry.take(first).at(&x).peer == recv.peer);
  comms.remove(&a);
  assert(registry.snapshot(comms, rows, 4) == 3);
  for (int i = 0; i < 3; ++i) assert(!rows[i].connectionId || rows[i].localId == second);

  comms.remove(&b);
  assert(registry.snapshot(comms, rows, 4) == 1 && rows[0].requested == 128);
  assert(registry.take(second).size() == 2);
  registry.disconnect(&x);
  registry.disconnect(&y);
  assert(!registry.empty()); // No users, but the pool still owns the page.
  registry.release(1);
  assert(registry.empty());
  comms.begin(&b, 43, 0, 4);
  const auto third = b.row.localId;
  assert(third != second);
  assert(registry.use(third, &x, recv)); // Same connector address, new incarnation.
  comms.publish(&b, &replacement, 2, 2);
  assert(registry.snapshot(comms, rows, 4) == 1 && rows[0].localId == third);
  assert(rows[0].connectionId != old && rows[0].resourceId != shared && !rows[0].pageId);
  registry.take(third);
  registry.disconnect(&x);
  comms.remove(&b);
  assert(registry.empty());
}

// Ordinary communicators share physical capacity, not connector identities.
static void independentSlices() {
  ncclCommRegistry comms;
  Registry registry;
  ncclCommRegistryEntry a{}, b{};
  ncclConnector x, y;
  ncclResourceRow rows[3]{};
  uint64_t left = 0, right = 0;
  comms.begin(&a, 1, 0, 2);
  comms.begin(&b, 2, 0, 2);
  comms.publish(&a, &left, 2, 1);
  comms.publish(&b, &right, 2, 1);
  assert(left && right && left != right);
  registry.addPage(1, Registry::NetPool, 256);
  registry.use(a.row.localId, &x, recv);
  registry.use(b.row.localId, &y, recv);
  registry.bind(&x, 1, 2, 0, 128);
  registry.bind(&y, 1, 2, 128, 128);
  assert(registry.snapshot(comms, rows, 3) == 3);
  uint64_t first = 0, second = 0;
  for (const auto& row : rows) {
    assert(row.pageId == 1);
    if (!row.connectionId) {
      assert(row.requested == 256);
    } else if (row.localId == a.row.localId) {
      assert(row.resourceId == left && row.offset == 0 && row.bytes == 128);
      first = row.connectionId;
    } else {
      assert(row.localId == b.row.localId && row.resourceId == right && row.offset == 128 && row.bytes == 128);
      second = row.connectionId;
    }
  }
  assert(first && second && first != second);
  registry.take(a.row.localId);
  registry.disconnect(&x);
  comms.remove(&a);
  assert(registry.snapshot(comms, rows, 3) == 2);
  const auto& survivor = rows[rows[0].connectionId ? 0 : 1];
  assert(survivor.connectionId == second && survivor.pageId == 1 && survivor.offset == 128);
  registry.take(b.row.localId);
  registry.disconnect(&y);
  comms.remove(&b);
  registry.release(1);
  assert(registry.empty());
}

static void netBanks() {
  ncclCommRegistry comms;
  Registry registry;
  ncclCommRegistryEntry a{};
  ncclConnector x, y;
  ncclResourceRow rows[5]{};
  uint64_t independent = 0;
  comms.begin(&a, 3, 0, 2);
  comms.publish(&a, &independent, 1, 2);
  registry.use(a.row.localId, &x, {1, 3, true, 1, 7});
  registry.use(a.row.localId, &y, recv);
  const auto tx = registry.addNetBank(true, 160, 256);
  const auto rx = registry.addNetBank(false, 128, 0);
  assert(tx && rx && tx != rx && tx != 1);
  registry.bind(&x, tx, 0, 0, 32);
  registry.bind(&x, tx, 2, 32, 128);
  registry.bind(&x, tx, 2, 64, 128); // Padding is not usable capacity.
  registry.bind(&y, rx, 2, 0, 128);
  assert(registry.snapshot(comms, rows, 5) == 5);
  size_t requested = 0, mapped = 0;
  int protocols = 0;
  for (const auto& row : rows) {
    requested += row.requested;
    mapped += row.mapped;
    if (row.pageId == rx) assert(row.kind == Registry::NetRecv && !row.mapped);
    if (!row.connectionId || !row.send) continue;
    assert(row.pageId == tx && row.kind == Registry::NetSend && row.index == 1);
    assert(row.offset == (row.protocol == 0 ? 0u : 32u));
    protocols |= 1 << row.protocol;
  }
  assert(requested == 288 && mapped == 256 && protocols == 5);
  registry.release(tx);
  assert(registry.snapshot(comms, rows, 5) == 3);
  for (int i = 0; i < 3; ++i) assert(rows[i].pageId != tx);
  registry.take(a.row.localId);
  registry.disconnect(&x);
  registry.disconnect(&y);
  comms.remove(&a);
  registry.release(rx);
  assert(registry.empty());
}

static void concurrentSnapshots() {
  ncclCommRegistry comms;
  Registry registry;
  std::atomic<bool> published{false}, observed{false}, done{false};
  std::thread writer([&] {
    ncclCommRegistryEntry entry{};
    ncclConnector x;
    uint64_t shared = 0;
    for (uint64_t i = 1; i <= 1000; ++i) {
      comms.begin(&entry, i, 0, 2);
      registry.addPage(i, Registry::P2p, 128);
      registry.use(entry.row.localId, &x, recv);
      registry.bind(&x, i, 2, 0, 128);
      comms.publish(&entry, &shared, 2, 1);
      if (i == 1) {
        published = true;
        while (!observed) std::this_thread::yield();
      }
      registry.take(entry.row.localId);
      registry.disconnect(&x);
      comms.remove(&entry);
      registry.release(i);
    }
    done = true;
  });
  while (!published) std::this_thread::yield();
  do {
    ncclResourceRow rows[2]{};
    const auto n = registry.snapshot(comms, rows, 2);
    assert(n <= 2);
    if (n == 2) {
      const auto& dep = rows[rows[0].connectionId ? 0 : 1];
      const auto& owner = rows[rows[0].connectionId ? 1 : 0];
      assert(owner.requested == 128 && dep.localId == owner.pageId && dep.pageId == owner.pageId);
      observed = true;
    }
  } while (!done);
  writer.join();
  assert(registry.empty());
}

int main() {
  sharedPage();
  independentSlices();
  netBanks();
  concurrentSnapshots();
}
