// SPDX-License-Identifier: Apache-2.0
#include "nccl.h"
#include "fabric/comm_registry.h"
#include "fabric/resource_registry.h"
#include <cuda_runtime.h>
#include <set>
#include <vector>
#include <cstdio>
#include <cstdlib>

extern "C" size_t ncclTestCommSnapshot(ncclComm_t, ncclCommSnapshot*, size_t);
extern "C" size_t ncclTestResourceSnapshot(ncclComm_t, ncclResourceRow*, size_t);

#define REQUIRE(expr) do { if (!(expr)) { \
  fprintf(stderr, "Line %d: %s failed\n", __LINE__, #expr); \
  std::exit(1); \
} } while (0)

static std::set<uint64_t> users(ncclComm_t comm) {
  std::vector<ncclResourceRow> rows(ncclTestResourceSnapshot(comm, nullptr, 0));
  REQUIRE(ncclTestResourceSnapshot(comm, rows.data(), rows.size()) == rows.size());
  std::set<uint64_t> ids;
  for (const auto& r : rows) {
    if (r.connectionId) ids.insert(r.localId);
  }
  return ids;
}

// Two contexts in one process. Both domains have identical membership.
// The test expects Fabric disabled or a single compatible Fabric slot.
int main() {
  const char* env = std::getenv("NCCL_FABRIC_SHARE");
  REQUIRE(env && (env[0] == '0' || env[0] == '1') && !env[1]);
  const bool share = env[0] == '1';
  constexpr int n = 2;
  ncclComm_t a[n], b[n];
  ncclCommSnapshot first[n];
  REQUIRE(ncclCommInitAll(a, n, nullptr) == ncclSuccess);
  for (int i = 0; i < n; ++i) {
    REQUIRE(ncclTestCommSnapshot(a[i], &first[i], 1) == 1);
    REQUIRE(first[i].rank == i && first[i].state == ncclCommSnapshot::Ready && first[i].resourceId);
    REQUIRE(first[i].fabricSlot == int(share));
  }
  REQUIRE(ncclCommInitAll(b, n, nullptr) == ncclSuccess);
  float* buffers[n];
  for (int i = 0; i < n; ++i) {
    REQUIRE(cudaSetDevice(i) == cudaSuccess);
    REQUIRE(cudaMalloc(&buffers[i], 4096) == cudaSuccess);
    REQUIRE(cudaMemset(buffers[i], 0, 4096) == cudaSuccess);
  }
  for (auto group : {a, b}) {
    REQUIRE(ncclGroupStart() == ncclSuccess);
    for (int i = 0; i < n; ++i) {
      REQUIRE(cudaSetDevice(i) == cudaSuccess);
      REQUIRE(ncclAllReduce(buffers[i], buffers[i], 1024, ncclFloat, ncclSum, group[i], nullptr) == ncclSuccess);
    }
    REQUIRE(ncclGroupEnd() == ncclSuccess);
    for (int i = 0; i < n; ++i) {
      REQUIRE(cudaSetDevice(i) == cudaSuccess);
      REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
      REQUIRE(users(a[i]).size() == (group == a ? 1u : 2u));
    }
  }
  // Finalize the newer communicator first. It stays visible until destroyed.
  REQUIRE(ncclGroupStart() == ncclSuccess);
  for (auto comm : b) REQUIRE(ncclCommFinalize(comm) == ncclSuccess);
  REQUIRE(ncclGroupEnd() == ncclSuccess);
  for (int i = 0; i < n; ++i) {
    ncclCommSnapshot rows[2];
    REQUIRE(ncclTestCommSnapshot(a[i], rows, 2) == 2);
    int j = rows[0].localId == first[i].localId ? 0 : 1;
    const auto& older = rows[j];
    const auto& newer = rows[1-j];
    REQUIRE(older.localId == first[i].localId && older.resourceId == first[i].resourceId);
    REQUIRE(older.state == ncclCommSnapshot::Ready && newer.state == ncclCommSnapshot::Retiring);
    REQUIRE(users(a[i]) == std::set<uint64_t>{older.localId});
    REQUIRE(cudaSetDevice(i) == cudaSuccess);
    REQUIRE(cudaFree(buffers[i]) == cudaSuccess);
    REQUIRE(newer.rank == i && newer.localId != older.localId && newer.resourceId);
    REQUIRE(newer.fabricSlot == int(share) && (newer.resourceId == older.resourceId) == share);
  }
  for (auto comm : b) REQUIRE(ncclCommDestroy(comm) == ncclSuccess);
  for (int i = 0; i < n; ++i) {
    ncclCommSnapshot left;
    REQUIRE(ncclTestCommSnapshot(a[i], &left, 1) == 1);
    REQUIRE(left.localId == first[i].localId && left.resourceId == first[i].resourceId);
  }
  for (auto comm : a) REQUIRE(ncclCommDestroy(comm) == ncclSuccess);
  printf("PASS context isolation, finalize and reverse destroy (Fabric=%d)\n", int(share));
}
