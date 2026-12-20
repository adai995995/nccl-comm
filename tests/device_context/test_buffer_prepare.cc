// SPDX-License-Identifier: Apache-2.0
#include "buffer_prepare.h"
#include "p2p_pool.h"
#include <atomic>
#include <cassert>
#include <thread>

static void coverage() {
  ncclBufferPreparation device;
  // Only one of four resident slices is mapped to this peer. Independent
  // layouts can grow to fill the gap. A capped layout must report it.
  ncclPreparedPage page = {};
  {
    ncclBufferReservation r(device, {ncclPrepareP2p, 16, 4, 1, 0, 3});
    assert(r.grow == 3 && !r.uncovered && device.snapshot().pending == 48);
    r.attach(page);
  }
  assert(!page.published && device.snapshot().resident == 0);
  page.publish();
  page.publish();
  assert(device.snapshot().resident == 48 && device.snapshot().commits == 1);
  ncclP2pPoolPlan plan = {4, 4};
  ncclBufferReservation capped(device, {ncclPrepareP2p, 16, 4, 1, 0, plan.headroom()});
  assert(!capped.grow && capped.uncovered == 3);
  assert(plan.reserve(0x70, capped.grow) == 0);
  ncclBufferReservation exact(device, {ncclPrepareP2p, 16, 4, 4, 0, 0});
  ncclBufferReservation queued(device, {ncclPrepareNet, 16, 1, 0, 1, 1});
  assert(!exact.grow && !exact.uncovered && !queued.grow && !queued.uncovered);
  ncclPreparedPage alias = {};
  ncclBufferReservation mixed(device, {ncclPrepareAlias, 16, 3, 0, 2, 3});
  assert(mixed.grow == 1 && !mixed.uncovered);
  mixed.attach(alias);
  alias.publish();
  auto s = device.snapshot();
  assert(s.resident == 64 && s.peak == 64 && s.bound == 6 && s.ordered == 3);
  assert(s.byKind[ncclPrepareP2p] == 48 && s.byKind[ncclPrepareAlias] == 16);
  page.retire();
  page.retire();
  alias.retire();
  assert(device.snapshot().resident == 0 && device.snapshot().releases == 2);
}

static void rollback() {
  ncclBufferPreparation device(64), other(64);
  const ncclBufferDemand remote = {ncclPrepareNet, 64, 1, 0, 0, 1};
  {
    ncclBufferReservation aborted(device, remote);
    assert(device.snapshot().pending == 64);
  }
  ncclPreparedPage rejected = {};
  {
    ncclBufferReservation offer(device, {ncclPrepareP2p, 32, 2, 0, 0, 2});
    offer.attach(rejected);
    ncclBufferReservation blocked(device, remote), independent(other, remote);
    assert(blocked.uncovered == 1 && independent.grow == 1);
  }
  rejected.retire(); // No ACK. The capacity is again available to NET.
  assert(device.snapshot().pending == 0 && device.snapshot().cancels == 2);
  ncclPreparedPage accepted = {};
  ncclBufferReservation retry(device, remote);
  assert(retry.grow == 1);
  retry.attach(accepted);
  accepted.publish();
  ncclBufferReservation hit(device, {ncclPrepareNet, 64, 1, 0, 1, 1});
  assert(hit.uncovered == 0 && !hit.grow);
  ncclBufferReservation blocked(device, {ncclPrepareP2p, 32, 2, 0, 0, 2});
  assert(!blocked.grow && blocked.uncovered == 2);
  assert(device.snapshot().byKind[ncclPrepareNet] == 64);
  accepted.retire();
  assert(!device.snapshot().resident && !device.snapshot().pending);
}

static void race() {
  ncclBufferPreparation device(64);
  std::atomic<unsigned> entered{0}, winners{0};
  auto prepare = [&](ncclPrepareKind kind) {
    ncclBufferReservation r(device, {kind, 64, 1, 0, 0, 1});
    if (r.grow) ++winners;
    ++entered;
    while (entered.load() != 2) std::this_thread::yield();
  };
  std::thread a(prepare, ncclPrepareP2p), b(prepare, ncclPrepareNet);
  a.join();
  b.join();
  auto s = device.snapshot();
  assert(winners == 1 && s.requests == 2 && s.uncovered == 1 && s.cancels == 1 && !s.pending);
}

int main() {
  coverage();
  rollback();
  race();
  ncclBufferPreparation device;
  ncclBufferReservation huge(device, {ncclPrepareAlias, SIZE_MAX, 2, 0, 0, 2});
  ncclBufferReservation invalid(device, {ncclPrepareP2p, 64, 1, 0, 1, 0});
  ncclBufferReservation empty(device, {ncclPrepareNet, 0, 1, 0, 0, 1});
  assert(huge.uncovered == 2 && invalid.uncovered == 1 && empty.uncovered == 1);
  assert(!device.snapshot().pending);
}
