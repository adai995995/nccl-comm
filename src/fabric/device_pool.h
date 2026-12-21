// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <map>
#include <stdint.h>
#include <tuple>

// Stable channel-peer views. Caller owns the page-directory mutex. A
// physical endpoint can appear at a different position in a later group.
// Reusing its old lane there could alias two simultaneous neighbors of one
// Tree. Include both positions so the two endpoints agree on reuse, even
// after reordering a group or replaying an older graph.
class ncclDevicePoolViews {
  using Key = std::tuple<uint64_t, int, int, int, unsigned>;
  std::map<Key, int> ids;
public:
  // Control state belongs to the execution group, even for local peers
  // without a protocol restriction. Only ordered users share group zero.
  int get(int endpoint, int local, int remote, unsigned protocols, uint64_t group = 0) {
    if (!protocols) local = remote = -1;
    const Key key(group, endpoint, local, remote, protocols);
    return ids.emplace(key, static_cast<int>(ids.size())).first->second;
  }
};

// Take the union across every participating rank. A missing capability
// disables pooled views on both sides of every connection in this group.
template<class Peer>
inline unsigned ncclDevicePoolUnion(const Peer* peers, int count) {
  unsigned mask = 0;
  for (int r = 0; r < count; ++r) {
    if (!peers[r].devicePoolMask) return 0;
    mask |= peers[r].devicePoolMask;
  }
  return mask;
}
