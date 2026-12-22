// SPDX-License-Identifier: Apache-2.0
#include "net_protocol.h"
#include <cassert>

int main() {
  ncclLlLayout l = {};
  constexpr size_t page = 2u << 20;
  const size_t fifo = 512u << 10;
  size_t off = 17;
  assert(!l.init(0, 4096, page));
  assert(!l.init(page, 4096, page));
  assert(!l.init(fifo, 0, page));
  assert(!l.init(SIZE_MAX, 4096, page));
  assert(l.init(fifo, 4096, page));
  assert(l.capacity == 4);
  assert(l.take(&off) && off == 0);
  assert(l.take(&off) && off == fifo);
  assert(!l.drop());
  assert(l.take(&off) && off == 2 * fifo);
  assert(l.take(&off) && off == 3 * fifo);
  assert(!l.take(&off));
  assert(!l.drop() && !l.drop() && l.drop());
  assert(!l.drop());
  assert(l.init(fifo - 1, 4096, page) && l.stride == fifo);
  assert(l.init(fifo + 1, 4096, page) && l.capacity == 3);
  for (unsigned i = 0; i < l.capacity; ++i) {
    assert(l.take(&off));
    assert(off == i * l.stride && off + fifo + 1 <= page && off % 4096 == 0);
  }
}
