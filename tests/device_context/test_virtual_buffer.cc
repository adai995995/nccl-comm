// SPDX-License-Identifier: Apache-2.0
#include "virtual_buffer.h"
#include "buffer_plan.h"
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
  static_assert(std::is_trivial<ncclBufferPlan>::value, "plans use a zeroed memory pool");
  ncclBufferPlan plan = {};
  const uint64_t last = uint64_t(1) << 63;
  // Local NVLS can have no proxy endpoints. Registration and a fallback
  // FIFO can coexist, and a channel may use distinct send/recv protocols.
  plan.work(63, 2, 2, true);
  assert(plan.nativeChannels == last && plan.registeredChannels == last && plan.edges == 0);
  plan.work(0, 0, 1, false);
  plan.edge(0, false, true);
  plan.work(0, 1, 4, false);
  plan.edge(0, true, false);
  plan.edge(63, true, true);
  assert(plan.protocols == 7 && plan.registration == 7 && plan.registeredChannels == (last | 1));
  assert(plan.fixedChannels[0] == 1 && plan.fixedChannels[1] == last && plan.nativeChannels == (last | 1));
  assert(plan.edges == 3 && plan.fixed == 2);
  // Repeated work is streamed through the binder, with no trace-cap limit.
  for (int i = 0; i < 300000; ++i) plan.edge(1, true, true);
  assert(plan.fixed == 300002 && plan.fixedChannels[1] == (last | 2));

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
  char* dst = nullptr;
  assert(!recv.publish(dst, 32) && !dst);
  assert(recv.publish(dst, 16) && dst == home + 48);
  assert(recv.matches(dst, 16) && !recv.matches(dst, 8));
  assert(!send.publish(dst, 16) && dst == home + 48);
  assert(!other.publish(dst, 16) && !other.matches(dst, 16));
  assert(recv.publish(dst, 16) && owner.refs == 3);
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
  assert(!recv.matches(dst, 16) && !recv.publish(dst, 16));
  assert(owner.refs == 0 && importer.refs == 0);

  // Deferred imports have no persistent slot reference.
  assert(send.tryBind(&importer, 0, 16));
  assert(importer.refs == 1 && send.resolve() == remote);
  release(send);
  assert(importer.refs == 0);
}
