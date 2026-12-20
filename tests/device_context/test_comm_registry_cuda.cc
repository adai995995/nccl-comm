// SPDX-License-Identifier: Apache-2.0
#include "nccl.h"
#include "fabric/comm_registry.h"
#include <cstdio>
#include <cstdlib>

extern "C" size_t ncclTestCommSnapshot(ncclComm_t, ncclCommSnapshot*, size_t);

#define REQUIRE(expr) do { if (!(expr)) { \
  fprintf(stderr, "Line %d: %s failed\n", __LINE__, #expr); \
  std::exit(1); \
} } while (0)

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
