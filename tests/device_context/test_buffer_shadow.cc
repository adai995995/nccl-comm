// SPDX-License-Identifier: Apache-2.0
#include "buffer_shadow.h"

#include <stdio.h>
#include <stdlib.h>
#include <random>
#include <vector>

using Pool = ncclBufferShadowPool;
using Lease = Pool::Lease;

static void check(bool value, const char* expression, int line) {
  if (!value) {
    fprintf(stderr, "line %d: %s failed\n", line, expression);
    abort();
  }
}
#define CHECK(expr) check((expr), #expr, __LINE__)

static void testOverlap(uint32_t remaining) {
  // A uses three blocks. B needs five while some of A may still be in flight.
  Pool pool(1, 5 + remaining);
  Lease a[3], b[5] = {};
  CHECK(pool.valid() && pool.reserve(3, a));
  for (uint32_t i = remaining; i < 3; ++i) CHECK(pool.retire(a[i]));
  CHECK(pool.active() == remaining && pool.peak() == 3);
  CHECK(pool.reserve(5, b));
  CHECK(pool.active() == pool.capacity() && pool.peak() == 5 + remaining);
  for (uint32_t i = 0; i < remaining; ++i) {
    for (const auto& lease : b) CHECK(lease.block != a[i].block);
    CHECK(pool.retire(a[i]));
  }
  for (const auto& lease : b) CHECK(pool.retire(lease));
  CHECK(pool.active() == 0 && pool.peak() == 5 + remaining);
}

static void testAdmission() {
  Pool empty(2, 0);
  Lease out[3] = {};
  CHECK(empty.valid() && empty.reserve(0, nullptr));
  CHECK(!empty.reserve(1, out) && !empty.retire(out[0]));
  Pool pool(3, 3);
  CHECK(!pool.reserve(1, nullptr));
  CHECK(!pool.reserve(UINT32_MAX, out));
  Lease first;
  CHECK(pool.reserve(1, &first));
  CHECK(!pool.reserve(3, out));
  for (const auto& l : out) CHECK(l.epoch == 0 && l.block == 0 && l.generation == 0);
  CHECK(pool.active() == 1 && pool.peak() == 1);
  CHECK(pool.reserve(2, out));
  CHECK(pool.reserve(0, nullptr));
  CHECK(pool.retire(first) && pool.retire(out[0]) && pool.retire(out[1]));
}

static void testStaleLeases() {
  Pool p(4, 1), other(5, 1);
  Lease old, live, foreign;
  CHECK(p.reserve(1, &old) && other.reserve(1, &foreign));
  CHECK(!p.retire(foreign) && !other.retire(old));
  CHECK(!p.retire(Lease{old.epoch, p.capacity(), old.generation}));
  CHECK(p.retire(old) && !p.retire(old));
  CHECK(!p.retire(Lease{old.epoch, old.block, 0}));
  CHECK(p.reserve(1, &live));
  CHECK(old.block == live.block && old.generation != live.generation);
  CHECK(!p.retire(old) && p.active() == 1);
  CHECK(p.retire(live) && other.retire(foreign));
}

static void testRandom(uint32_t capacity) {
  Pool pool(100 + capacity, capacity);
  CHECK(pool.valid());
  std::mt19937 rng(73 + capacity);
  std::vector<Lease> live, batch(capacity + 1), last(capacity);
  std::vector<bool> busy(capacity, false);
  uint32_t peak = 0;
  for (int iter = 0; iter < 10000; ++iter) {
    if (!live.empty() && rng() % 2) {
      const size_t i = rng() % live.size();
      const Lease lease = live[i];
      CHECK(busy[lease.block] && pool.retire(lease) && !pool.retire(lease));
      busy[lease.block] = false;
      last[lease.block] = lease;
      live[i] = live.back();
      live.pop_back();
    } else {
      const uint32_t n = 1 + rng() % batch.size();
      const bool fits = n <= capacity - live.size();
      CHECK(pool.reserve(n, batch.data()) == fits);
      if (fits) {
        for (uint32_t i = 0; i < n; ++i) {
          const Lease lease = batch[i];
          CHECK(lease.block < capacity && !busy[lease.block]);
          CHECK(lease.epoch == 100 + capacity && lease.generation);
          CHECK(!pool.retire(last[lease.block]));
          busy[lease.block] = true;
          live.push_back(lease);
        }
      }
    }
    if (live.size() > peak) peak = static_cast<uint32_t>(live.size());
    CHECK(pool.active() == live.size() && pool.peak() == peak);
  }
  for (const auto& lease : live) CHECK(pool.retire(lease));
  CHECK(pool.active() == 0 && pool.peak() == peak);
}

int main() {
  for (uint32_t remaining = 0; remaining <= 3; ++remaining) testOverlap(remaining);
  testAdmission();
  testStaleLeases();
  for (uint32_t n : {1u, 3u, 11u, 31u, 97u}) testRandom(n);
  puts("PASS buffer shadow pool");
  return 0;
}
