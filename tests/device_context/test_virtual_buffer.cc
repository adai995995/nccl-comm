// SPDX-License-Identifier: Apache-2.0
#include "virtual_buffer.h"
#include "p2p_pool.h"
#include <cassert>
#include <type_traits>

struct TestView {
  void* base;
  size_t bytes;
  int refs;
  void retain() { ++refs; }
};

using Buffer = ncclVirtualBuffer<TestView>;
static_assert(std::is_trivial<Buffer>::value, "transport storage uses calloc");

static void release(Buffer& binding) {
  TestView* view = binding.detach();
  if (view) {
    assert(view->refs > 0);
    --view->refs;
  }
}

int main() {
  char home[64], remote[64];
  TestView owner{home, sizeof(home), 1}, importer{remote, sizeof(remote), 1};
  Buffer recv = {}, send = {}, other = {};
  assert(!recv.resolve());
  assert(!recv.tryBind(nullptr, 0, 16));
  assert(!recv.tryBind(&owner, 0, 0));
  assert(!recv.tryBind(&owner, 3, 16));
  assert(!recv.tryBind(&owner, 64, 16));
  assert(!recv.tryBind(&owner, 0, 128));
  assert(!recv.tryBind(&owner, SIZE_MAX - 15, 16));
  assert(!recv.view && owner.refs == 1);

  // Two views of the same sparse channel layout use different local bases.
  const uint64_t mask = (uint64_t(1) << 63) | 0x25;
  const size_t offset = 16 * ncclP2pPoolPlan::ordinal(mask, 63);
  assert(recv.tryBind(&owner, offset, 16));
  assert(send.tryBind(&importer, offset, 16));
  assert(other.tryBind(&owner, 0, 16));
  assert(recv.resolve() == home + 48 && send.resolve() == remote + 48);
  assert(!recv.tryBind(&importer, 0, 16));
  assert(recv.resolve() == home + 48 && recv.bytes == 16);
  assert(owner.refs == 3 && importer.refs == 2);

  // Fabric teardown can drop pool references before the connectors.
  --owner.refs;
  --importer.refs;
  release(other);
  assert(owner.refs == 1 && recv.resolve() == home + 48);
  release(recv);
  release(recv);
  release(send);
  assert(!recv.resolve() && !recv.offset && !recv.bytes);
  assert(owner.refs == 0 && importer.refs == 0);

  // Deferred imports have no persistent slot reference.
  assert(send.tryBind(&importer, 0, 16));
  assert(importer.refs == 1 && send.resolve() == remote);
  release(send);
  assert(importer.refs == 0);
}
