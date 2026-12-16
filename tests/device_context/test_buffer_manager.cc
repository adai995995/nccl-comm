// SPDX-License-Identifier: Apache-2.0
// CPU-only tests. Each array stands in for a distinct allocation on one device.
#include "buffer_manager.h"

#include <stdio.h>
#include <stdlib.h>
#include <thread>

static void check(bool value, const char* expression, int line) {
  if (!value) {
    fprintf(stderr, "line %d: %s failed\n", line, expression);
    abort();
  }
}
#define CHECK(expr) check((expr), #expr, __LINE__)

// Optional standalone check for C++ heap allocations in the steady-state loop.
#ifdef NCCL_TEST_COUNT_NEW
#include <new>
static thread_local bool inProgress;
void* operator new(size_t n) {
  CHECK(!inProgress);
  void* p = malloc(n ? n : 1);
  if (!p) throw std::bad_alloc();
  return p;
}
void* operator new[](size_t n) { return ::operator new(n); }
void operator delete(void* p) noexcept { free(p); }
void operator delete[](void* p) noexcept { free(p); }
#if defined(__cpp_sized_deallocation)
void operator delete(void* p, size_t) noexcept { free(p); }
void operator delete[](void* p, size_t) noexcept { free(p); }
#endif
#endif

static constexpr int simple = 2;

static ncclBufferRecord* prepare(ncclBufferManager* m, char* data, size_t bytes, int channel) {
  auto* r = ncclBufferRegister(m, data, bytes, ncclBufferNetRecv, channel, 1, 0, 0);
  CHECK(r && ncclBufferRange(r, simple, data, bytes));
  return r;
}

static void testPhysicalOwner() {
  auto* m = ncclBufferManagerCreate(0);
  char page[4096] = {};
  int connection = 0;
  auto* r = ncclBufferRegister(m, page, sizeof(page), ncclBufferP2pRecv, -1, -1, -1, -1, &connection);
  ncclBufferEndpoint(r, 1, 2, 0);
  CHECK(r && ncclBufferRange(r, ncclBufferControl, page, 64));
  CHECK(ncclBufferRange(r, simple, page + 1024, 3072));
  CHECK(!ncclBufferRegister(m, page, sizeof(page), ncclBufferP2pRecv, 2, 3, 0, -1));
  CHECK(!ncclBufferRange(r, 0, page + 32, 64));
  CHECK(!ncclBufferRange(r, 0, page + 512, 513));
  CHECK(!ncclBufferRange(r, 0, page + sizeof(page), 1));
  CHECK(ncclBufferRange(r, 0, page + 64, 960));
  ncclBufferInfo info = {};
  CHECK(ncclBufferDescribe(r, simple, &info));
  CHECK(info.id && ncclBufferConnectionId(m, &connection) == info.id);
  CHECK(info.kind == ncclBufferP2pRecv && info.channel == 1 && info.peer == 2 && info.index == 0);
  CHECK(info.bytes == sizeof(page) && info.offset == 1024 && info.length == 3072 && !info.active);
  auto stats = ncclBufferSummary(m);
  CHECK(stats.registered == 1 && stats.residentBytes == sizeof(page) && stats.errors > 0);
  CHECK(stats.byKind[ncclBufferP2pRecv] == sizeof(page));
  CHECK(stats.ranges[simple] == 3072 && stats.ranges[ncclBufferControl] == 64 && stats.ranges[0] == 960);
  ncclBufferUnregister(r);
  CHECK(!r && !ncclBufferConnectionId(m, &connection));
  stats = ncclBufferSummary(m);
  CHECK(stats.unregistered == 1 && stats.residentBytes == 0 && stats.peakBytes == sizeof(page));
  ncclBufferManagerDestroy(m);
  CHECK(!m);
}

static void testAdmission() {
  auto* m = ncclBufferManagerCreate(0);
  char data[1024] = {}, other[512] = {};
  auto* a = prepare(m, data, sizeof(data), 0);
  auto* b = prepare(m, other, sizeof(other), 1);
  ncclBufferRequest pair[] = {{a, simple}, {b, simple}};
  ncclBufferLease owner = {}, out[2] = {};
  CHECK(ncclBufferTryAcquireBatch(nullptr, 0, 1, 1, nullptr));
  CHECK(ncclBufferTryAcquire(b, simple, 1, 1, &owner));
  // The second connector is busy. The first must remain available.
  CHECK(!ncclBufferTryAcquireBatch(pair, 2, 2, 1, out));
  CHECK(!out[0].record && !out[1].record);
  CHECK(ncclBufferSummary(m).issued == 1 && !ncclBufferSummary(m).errors);
  // Expected contention is separate from a missed observation reported by a transport.
  ncclBufferRecordError(m);
  CHECK(ncclBufferSummary(m).errors == 1);
  ncclBufferInfo info = {};
  CHECK(ncclBufferDescribe(b, simple, &info) && info.active && info.commHash == 1 && info.opCount == 1);
  CHECK(ncclBufferTryAcquire(a, simple, 3, 1, &out[0]));
  auto stats = ncclBufferSummary(m);
  CHECK(stats.active == 2 && stats.activeBytes == sizeof(data) + sizeof(other));
  CHECK(ncclBufferCancel(&out[0]));
  CHECK(ncclBufferRelease(&owner));
  CHECK(ncclBufferTryAcquireBatch(pair, 2, 2, 1, out));
  CHECK(ncclBufferDescribe(b, simple, &info) && info.active && info.commHash == 2 && info.opCount == 1);
  CHECK(ncclBufferRelease(&out[1]));
  stats = ncclBufferSummary(m);
  CHECK(stats.active == 1 && stats.activeBytes == sizeof(data));
  CHECK(ncclBufferRelease(&out[0]));
  stats = ncclBufferSummary(m);
  CHECK(!stats.active && !stats.activeBytes && stats.released == 3 && !stats.abandoned);
  CHECK(stats.issued == 4 && stats.canceled == 1);
  CHECK(stats.peakActiveBytes == sizeof(data) + sizeof(other));
  ncclBufferUnregister(a);
  ncclBufferUnregister(b);
  ncclBufferManagerDestroy(m);
}

static void testReplayAndAbort() {
  auto* m = ncclBufferManagerCreate(0);
  char data[1024] = {};
  auto* r = prepare(m, data, sizeof(data), 0);
  ncclBufferLease live = {};
  CHECK(ncclBufferTryAcquire(r, simple, 7, 3, &live));
  auto stale = live;
  CHECK(ncclBufferRelease(&live));
  CHECK(!ncclBufferRelease(&live));
  // Even an identical communicator and operation ID needs a new generation.
  CHECK(ncclBufferTryAcquire(r, simple, 7, 3, &live));
  CHECK(!ncclBufferCancel(&stale));
  CHECK(ncclBufferSummary(m).active == 1);
  auto abandoned = live;
  ncclBufferUnregister(r);
  auto stats = ncclBufferSummary(m);
  CHECK(stats.abandoned == 1 && stats.released == 1 && !stats.active && !stats.activeBytes);
  CHECK(!ncclBufferRelease(&live));
  r = prepare(m, data, sizeof(data), 0);
  ncclBufferLease next = {};
  CHECK(ncclBufferTryAcquire(r, simple, 7, 3, &next));
  CHECK(!ncclBufferRelease(&abandoned));
  CHECK(ncclBufferRelease(&next));
  ncclBufferUnregister(r);
  stats = ncclBufferSummary(m);
  CHECK(stats.registered == 2 && stats.unregistered == 2 && stats.peakBytes == sizeof(data));
  CHECK(stats.released == 2 && stats.abandoned == 1 && stats.residentBytes == 0);
  CHECK(stats.issued == stats.released + stats.abandoned);
  ncclBufferManagerDestroy(m);
}

static void testSlices() {
  auto* m = ncclBufferManagerCreate(0);
  char page[4096] = {};
  auto* r = ncclBufferRegister(m, page, sizeof(page), ncclBufferP2pRecv, -1, -1, -1, -1);
  CHECK(ncclBufferRange(r, ncclBufferControl, page, 1024));
  CHECK(ncclBufferRange(r, simple, page + 1024, 3072));
  CHECK(!ncclBufferSplitRange(r, ncclBufferControl, 512));
  CHECK(!ncclBufferSplitRange(r, simple, 0));
  CHECK(!ncclBufferSplitRange(r, simple, 2048));
  CHECK(ncclBufferSplitRange(r, simple, 1024));
  ncclBufferInfo first = {}, last = {};
  CHECK(ncclBufferDescribe(r, simple, &first));
  CHECK(ncclBufferDescribeSlice(r, simple, 2, &last));
  CHECK(first.id == last.id && first.bytes == sizeof(page) && last.bytes == sizeof(page));
  CHECK(first.offset == 1024 && first.length == 1024 && last.offset == 3072 && last.length == 1024);
  CHECK(!ncclBufferDescribeSlice(r, simple, 3, &last));

  ncclBufferLease zero = {}, leases[2] = {};
  ncclBufferRequest pair[] = {{r, simple, 2}, {r, simple, 0}};
#ifdef NCCL_TEST_COUNT_NEW
  inProgress = true;
#endif
  CHECK(ncclBufferTryAcquire(r, simple, 5, 1, &zero));
  // The alias of slice zero is busy. Roll back slice two without disturbing zero.
  CHECK(!ncclBufferTryAcquireBatch(pair, 2, 7, 2, leases));
  CHECK(!leases[0].record && !leases[1].record);
  pair[1].sliceIndex = 1;
  CHECK(ncclBufferTryAcquireBatch(pair, 2, 7, 2, leases));
  CHECK(ncclBufferDescribe(r, simple, &first) && first.active && first.commHash == 5);
  CHECK(ncclBufferDescribeSlice(r, simple, 2, &last) && last.active && last.commHash == 7);
  auto stale = leases[0];
  CHECK(ncclBufferCancel(&leases[0]));
  CHECK(ncclBufferTryAcquireBatch(pair, 1, 8, 3, leases));
  CHECK(!ncclBufferRelease(&stale));
  CHECK(ncclBufferRelease(&leases[1]));
#ifdef NCCL_TEST_COUNT_NEW
  inProgress = false;
#endif
  auto stats = ncclBufferSummary(m);
  CHECK(stats.registered == 1 && stats.residentBytes == sizeof(page) && stats.ranges[simple] == 3072);
  CHECK(stats.active == 2 && stats.activeBytes == 2048 && stats.peakActiveBytes == 3072);
  CHECK(stats.issued == 4 && stats.released == 1 && stats.canceled == 1);
  ncclBufferUnregister(r);
  stats = ncclBufferSummary(m);
  CHECK(stats.abandoned == 2 && !stats.active && !stats.activeBytes && !stats.residentBytes);
  CHECK(!stats.ranges[simple] && !stats.errors);
  r = prepare(m, page, sizeof(page), 0);
  CHECK(ncclBufferSplitRange(r, simple, 1024));
  pair[0].record = r;
  CHECK(ncclBufferTryAcquireBatch(pair, 1, 8, 3, &leases[1]));
  CHECK(!ncclBufferRelease(&leases[0]) && !ncclBufferCancel(&zero));
  CHECK(ncclBufferRelease(&leases[1]));
  ncclBufferUnregister(r);
  ncclBufferManagerDestroy(m);
}

static void testIndependentProgress() {
  // Each progress thread owns its records. All threads share a single context.
  constexpr int workers = 4, iterations = 4096;
  auto* m = ncclBufferManagerCreate(0);
  char data[workers][2][128] = {};
  std::thread threads[workers];
  for (int i = 0; i < workers; ++i) {
    threads[i] = std::thread([&, i] {
      auto* a = prepare(m, data[i][0], sizeof(data[i][0]), 2 * i);
      auto* b = prepare(m, data[i][1], sizeof(data[i][1]), 2 * i + 1);
      ncclBufferRequest pair[] = {{a, simple}, {b, simple}};
#ifdef NCCL_TEST_COUNT_NEW
      inProgress = true;
#endif
      for (int j = 0; j < iterations; ++j) {
        ncclBufferLease tickets[2] = {};
        CHECK(ncclBufferTryAcquireBatch(pair, 2, j % 3 + 1, j, tickets));
        CHECK(ncclBufferRelease(&tickets[1]));
        if (j % 4 == 0) CHECK(ncclBufferCancel(&tickets[0]));
        else CHECK(ncclBufferRelease(&tickets[0]));
      }
#ifdef NCCL_TEST_COUNT_NEW
      inProgress = false;
#endif
      ncclBufferUnregister(b);
      ncclBufferUnregister(a);
    });
  }
  for (auto& t : threads) t.join();
  auto stats = ncclBufferSummary(m);
  CHECK(stats.registered == 2 * workers && stats.unregistered == stats.registered);
  CHECK(!stats.errors && !stats.active && !stats.activeBytes && !stats.abandoned && !stats.residentBytes);
  CHECK(stats.canceled == workers * iterations / 4);
  CHECK(stats.issued == 2 * workers * iterations && stats.released + stats.canceled == stats.issued);
  ncclBufferManagerDestroy(m);
}

int main() {
  testPhysicalOwner();
  testAdmission();
  testReplayAndAbort();
  testSlices();
  testIndependentProgress();
  puts("PASS buffer manager");
  return 0;
}
