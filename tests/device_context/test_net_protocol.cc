// SPDX-License-Identifier: Apache-2.0
#include "net_protocol.h"
#include <cassert>
#include <cstdint>
#include <initializer_list>

int main() {
  constexpr unsigned depth = 8;
  for (uint64_t start : {uint64_t(0), uint64_t(5), uint64_t(253), uint64_t(UINT32_MAX) - 3}) {
    for (unsigned n = 0; n <= 4 * depth; ++n) {
      unsigned slots = ncclLlHandoff::slots(start, start + n, depth);
      assert(slots == (n < depth ? n : depth));
      bool invalidated[depth] = {};
      for (unsigned i = 0; i < slots; i++) {
        const unsigned s = ncclLlHandoff::invalidFlag(start + i, depth);
        assert(s < depth && !invalidated[s]);
        invalidated[s] = true;
      }
      for (uint64_t step = start; step < start + n; ++step) {
        const unsigned s = step % depth;
        assert(invalidated[s]);
        assert(s != step + 1 && s != uint32_t(step + 1) && s != uint8_t(step + 1));
      }
    }
  }
}
