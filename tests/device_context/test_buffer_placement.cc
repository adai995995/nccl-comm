// SPDX-License-Identifier: Apache-2.0
#include "buffer_plan.h"
#include <cassert>
#include <climits>
#include <cstring>

struct Page {
  uint64_t ringRecvPage;
  unsigned ringRecvSlots;
};

int main() {
  ncclBufferPlan plan = {};
  Page channels[64] = {};
  uint8_t slots[64];
  memset(slots, 255, sizeof(slots));
  plan.placeRing(channels, 0, slots);
  assert(slots[0] == 255);
  channels[3] = channels[7] = {1, 2};
  channels[5] = {2, 1};
  plan.dynamicRecv = (1ull << 3) | (1ull << 5) | (1ull << 7);
  plan.placeRing(channels, 0, slots);
  assert(slots[3] == 0 && slots[5] == 0 && slots[7] == 1);
  uint8_t capture[64];
  memcpy(capture, slots, sizeof(slots));
  plan.placeRing(channels, UINT_MAX, slots);
  assert(slots[3] == 1 && slots[7] == 0 && capture[7] == 1);
  plan.dynamicRecv = 1ull << 7;
  plan.placeRing(channels, 0, slots);
  assert(slots[7] == 0);
  for (unsigned n = 1; n <= 64; n++) {
    for (unsigned c = 0; c < n; c++) channels[c] = {3, n};
    plan.dynamicRecv = UINT64_MAX >> (64 - n);
    for (unsigned phase = 0; phase <= n; ++phase) {
      plan.placeRing(channels, phase, slots);
      uint64_t taken = 0;
      for (unsigned c = 0; c < n; c++) {
        assert(slots[c] < n && !(taken & (1ull << slots[c])));
        taken |= 1ull << slots[c];
      }
      assert(taken == plan.dynamicRecv);
    }
  }
}
