// SPDX-License-Identifier: Apache-2.0
#include "../../src/transport/p2p_recv_layout.h"
#include <cassert>
#include <type_traits>

using Layout = ncclP2pRecvLayout<3>;
static_assert(std::is_trivial<Layout>::value, "transport storage uses calloc");

static void checkEndpoints(size_t prefix, int omitted) {
  char imported[8192], local[8192];
  const int sizes[] = {256, 2048, 1024};
  Layout sender = {}, receiver = {};
  assert(sender.prepare(sizes, omitted, prefix));
  assert(receiver.prepare(sizes, omitted, prefix));
  assert(!sender.bind(imported, sender.used - 1));
  assert(sender.bind(imported, sizeof(imported)));
  assert(receiver.bind(local, sizeof(local)));
  // Publishing the same logical layout never aliases the two process VAs.
  size_t offset = prefix;
  for (int p = 0; p < 3; ++p) {
    if (p == omitted) {
      assert(!sender.address(p) && !receiver.address(p));
      continue;
    }
    assert(sender.address(p) == imported + offset);
    assert(receiver.address(p) == local + offset);
    offset += sizes[p];
  }
  assert(receiver.used == offset && sender.used == offset);
  // Existing views cannot be changed underneath in-flight work or a graph.
  assert(!sender.bind(local, sizeof(local)));
  assert(!sender.prepare(sizes, -1, 0));
}

int main() {
  checkEndpoints(4096, -1);  // Dedicated receive header.
  checkEndpoints(4096, 2);   // SIMPLE on the sender.
  checkEndpoints(0, -1);     // Packed control header, private data.
  checkEndpoints(0, 2);      // Packed header and separately prepared SIMPLE.
  Layout invalid = {};
  const int sizes[] = {2, 4, 8};
  assert(!invalid.prepare(sizes, -1, SIZE_MAX - 1));
  assert(!invalid.prepare(sizes, 3, 0));
  assert(!invalid.prepare(nullptr, -1, 0));
}
