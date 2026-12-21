// SPDX-License-Identifier: Apache-2.0
#include "buffer_plan.h"
#include "resource_registry.h"
#include <cassert>
#include <type_traits>

struct ncclConnector {};
using Binding = ncclBufferBinding;
using Registry = ncclResourceRegistry;

static Binding accessEdge(ncclConnector& c, int peer, int protocol) {
  Binding b{};
  b.connector = &c;
  b.peer = peer;
  b.protocol = protocol;
  b.channel = 1;
  b.kind = Registry::Unknown;
  return b;
}

static void independentConnectors() {
  Registry registry;
  ncclConnector x, y;
  registry.addPage(1, Registry::P2p, 256);
  registry.bind(&x, 1, 2, 0, 128);
  registry.bind(&y, 1, 2, 128, 128);
  assert(registry.use(11, &x, {3, 1, false, 0, 15}));
  assert(registry.use(12, &y, {3, 1, false, 0, 15}));

  ncclBufferBindings plan{};
  ncclBufferBindingBlock first{}, second{};
  plan.append(&first);
  plan.append(&second);
  auto& a = first.entries;
  a[0] = accessEdge(x, 3, 2);
  a[1] = accessEdge(y, 3, 2); // Same rank and channel, different communicator.
  a[2] = accessEdge(x, 3, 1); // No covered range for protocol 1.
  a[3] = accessEdge(x, 5, 2); // Wrong peer.
  first.used = 4;
  auto& b = second.entries;
  b[0] = accessEdge(x, 3, 2);
  b[0].type = Binding::User;
  b[1] = accessEdge(x, 3, 2);
  b[1].type = Binding::Native;
  second.used = 2;
  registry.resolveBindings(11, plan.first);
  for (auto* p = plan.first; p; p = p->next) {
    for (unsigned i = 0; i < p->used; ++i) {
      assert(!p->entries[i].connector);
      plan.count(p->entries[i]);
    }
  }
  assert(plan.ranges == 1 && plan.unknown == 3);
  assert(plan.user == 1 && plan.native == 1);
  assert(!b[0].pageId && !b[1].pageId);
  assert(a[0].connectionId && !a[1].connectionId && !a[2].pageId && !a[3].connectionId);
  assert(a[0].pageId == 1 && a[0].offset == 0 && a[0].bytes == 128);
  const auto captured = a[0];
  registry.take(11);
  registry.disconnect(&x);

  first.used = 1;
  first.next = nullptr;
  a[0] = accessEdge(y, 3, 2);
  registry.resolveBindings(12, &first);
  assert(a[0].connectionId != captured.connectionId);
  assert(a[0].pageId == 1 && a[0].offset == 128 && a[0].type == Binding::Range);
  registry.release(1);
  a[0] = accessEdge(y, 3, 2);
  registry.resolveBindings(12, &first);
  assert(!a[0].pageId && a[0].type == Binding::Unknown);
  assert(captured.pageId && !captured.connector); // No link into planning scratch.
}

static void pooledFifo() {
  Registry registry;
  ncclConnector x, y;
  registry.addPage(1, Registry::NetPool, 128);
  assert(registry.use(1, &x, {3, 1, false, 0, 15}));
  assert(registry.use(1, &y, {4, 1, false, 0, 16}));
  registry.bind(&x, 1, 2, 0, 128);
  registry.bind(&y, 1, 2, 0, 128);
  ncclBufferBindingBlock block{};
  auto& b = block.entries;
  b[0] = accessEdge(x, 3, 2);
  b[1] = accessEdge(y, 4, 2);
  block.used = 2;
  registry.resolveBindings(1, &block);
  assert(b[0].pageId && b[0].pageId == b[1].pageId);
  assert(b[0].connectionId != b[1].connectionId);
  ncclBufferFifoCheck check{};
  assert(check.accept(b[0]));
  auto other = b[1];
  other.pageId = 2;
  assert(check.accept(other)); // Distinct lane in the same Tree work.
  assert(!check.accept(b[1])); // Same work, competing receivers separated by another lane.
  b[1].work++;
  assert(check.accept(b[1])); // Different work, serialized by proxy.
}

int main() {
  static_assert(std::is_trivial<ncclBufferPlan>::value, "zeroed plans");
  independentConnectors();
  pooledFifo();
}
