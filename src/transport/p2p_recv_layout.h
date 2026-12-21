// SPDX-License-Identifier: Apache-2.0
#ifndef NCCL_P2P_RECV_LAYOUT_H_
#define NCCL_P2P_RECV_LAYOUT_H_

#include <stddef.h>
#include <stdint.h>

// A fixed, connector-private view of the protocol data allocation. Both
// endpoints derive the same offsets, but may map the page at different VAs.
// The control header may live in another mapping. SIMPLE may be a separate
// view or reside on the sender, in which case it takes no space here.
template<int Protocols>
struct ncclP2pRecvLayout {
  struct Range {
    size_t offset;
    size_t bytes;
  } ranges[Protocols];
  size_t used;
  char* base;

  bool prepare(const int* sizes, int omitted, size_t prefix) {
    if (base || !sizes || omitted < -1 || omitted >= Protocols) return false;
    used = prefix;
    for (int p = 0; p < Protocols; ++p) {
      if (p != omitted && sizes[p] < 0) return false;
      const size_t bytes = p == omitted ? 0 : static_cast<size_t>(sizes[p]);
      if (bytes > SIZE_MAX - used) return false;
      ranges[p] = {used, bytes};
      used += bytes;
    }
    return true;
  }

  bool bind(void* ptr, size_t extent) {
    if (!ptr || base || used > extent) return false;
    base = static_cast<char*>(ptr);
    return true;
  }

  char* address(int protocol) const {
    return base && ranges[protocol].bytes ? base + ranges[protocol].offset : nullptr;
  }
};

#endif // NCCL_P2P_RECV_LAYOUT_H_
