// SPDX-License-Identifier: Apache-2.0
// c++ -std=c++17 -O2 -pthread -Isrc/fabric tests/device_context/test_physical_buffer.cc
#define NCCL_POOL_HOST_TEST
#include "buffer_pool.h"
#include <cassert>
#include <thread>
#include <vector>

constexpr size_t q = ncclPhysicalBuffer::quantum;

int main() {
  ncclPhysicalBuffer b;
  assert(!b.init(1, q) && !b.init(0, q + 1));
  assert(b.init(q * 7, q * 192));
  assert(b.reusable(32*q) == b.bytes && !b.reusable(0));
  b.pinned = 131*q;
  assert(b.reusable(32*q) == 32*q);
  b.pinned = 0;
  ncclPoolLease x = {}, y = {}, z = {};
  assert(!b.tryRange(0, q, &x) && !b.tryRange(193*q, q, &x));
  assert(b.tryRange(96*q, q, &x) && x.slot->offset == 7*q);
  auto stale = x;
  assert(b.tryRange(64*q, 16*q, &y) && y.slot->offset == 103*q);
  assert(!b.tryRange(33*q, q, &z));
  assert(x.retire() && !x.retire());
  assert(b.tryAt(stale.slot, 8*q, &z) && !stale.retire());
  assert(b.tryRange(88*q, q, &x) && x.slot->offset == 15*q);
  assert(!b.tryAt(x.slot, 97*q, &stale));
  assert(b.outstanding() == 3);
  assert(y.retire() && x.retire() && z.retire());
  assert(b.tryRange(192*q, q, &y) && y.retire() && !b.outstanding());

  ncclPoolPin pin = {};
  assert(b.tryRange(b.bytes, 16*q, &pin.lease));
  b.pinned.fetch_add(pin.lease.bytes);
  auto oldPin = pin;
  assert(!b.reusable(q) && !b.tryRange(1, q, &x));
  assert(pin.release() && !pin.release() && !b.pinned);
  assert(b.tryRange(q, q, &x) && !oldPin.release() && !b.pinned);
  assert(x.retire());

  // Concurrent overlapping sizes, partial words and cross-word rollbacks.
  std::atomic<int> owners[192] = {};
  std::vector<std::thread> threads;
  for (unsigned t = 1; t <= 8; ++t) {
    threads.emplace_back([&, t] {
      ncclPoolSlot* preferred = nullptr;
      for (unsigned i = 0; i < 10000; ++i) {
        unsigned n = 1 + ((i + t) * 13) % 129;
        size_t bytes = n * q - (i % q);
        ncclPoolLease l = {};
        if (!b.tryAt(preferred, bytes, &l))
          while (!b.tryRange(bytes, q, &l)) std::this_thread::yield();
        preferred = l.slot;
        size_t off = (preferred->offset - b.offset) / q;
        assert(off + n <= 192);
        for (size_t u = off; u < off + n; ++u) assert(owners[u].exchange(t) == 0);
        for (size_t u = off; u < off + n; ++u) assert(owners[u].exchange(0) == int(t));
        assert(l.retire());
      }
    });
  }
  for (auto& worker : threads) worker.join();
  assert(!b.outstanding() && b.tryRange(b.bytes, q, &x) && x.retire());
}
