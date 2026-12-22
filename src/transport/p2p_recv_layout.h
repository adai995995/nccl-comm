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
    return prepareMask(sizes, omitted == -1 ? 0u : (1u << omitted), prefix);
  }

  bool prepareMask(const int* sizes, unsigned omitted, size_t prefix) {
    if (base || !sizes || (omitted >> Protocols)) return false;
    used = prefix;
    for (int p = 0; p < Protocols; ++p) {
      const bool skip = (omitted & (1u << p)) != 0;
      if (!skip && sizes[p] < 0) return false;
      const size_t bytes = skip ? 0 : static_cast<size_t>(sizes[p]);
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

// A single page per endpoint and upgrade. All channels of a protocol
// are consecutive. Each endpoint derives the same layout independently.
template<int Protocols>
struct ncclP2pPageLayout {
  size_t offset[Protocols], bytes;

  bool prepare(const int* sizes, const uint8_t* counts, unsigned limit) {
    bytes = 0;
    for (int p = 0; p < Protocols; ++p) {
      offset[p] = bytes;
      if (!counts[p]) continue;
      if (counts[p] > limit || sizes[p] <= 0 || size_t(sizes[p]) > (SIZE_MAX - bytes) / counts[p]) return false;
      bytes += size_t(sizes[p]) * counts[p];
    }
    return bytes != 0;
  }
};

#endif // NCCL_P2P_RECV_LAYOUT_H_
