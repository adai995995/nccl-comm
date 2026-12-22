// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <stddef.h>
#include <stdint.h>

// A packed page is zeroed once. A retired slice is never offered again
// while any other binding survives on the page (LL embeds flags in data).
struct ncclLlLayout {
  size_t stride;
  unsigned capacity, next, live;

  bool init(size_t size, size_t alignment, size_t page) {
    if (!size || !alignment || size > page / 2 || size > SIZE_MAX - (alignment - 1)) return false;
    stride = ((size + alignment - 1) / alignment) * alignment;
    if (stride > page / 2 || page / stride > UINT32_MAX) return false;
    capacity = unsigned(page / stride);
    live = next = 0;
    return true;
  }
  bool take(size_t* offset) {
    if (next == capacity) return false;
    *offset = stride * next++;
    ++live;
    return true;
  }
  bool drop() { return live && --live == 0; }
};
