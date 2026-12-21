// SPDX-License-Identifier: Apache-2.0
#ifndef NCCL_FABRIC_VIRTUAL_BUFFER_H_
#define NCCL_FABRIC_VIRTUAL_BUFFER_H_

#include <stddef.h>

// Host-only, zero-initialized with the transport resources. A connector pins
// one range until teardown, independent of the pool's own reference. View
// supplies a process-local base, an extent in bytes and a retain operation.
// The transport chooses the range and coordinates ownership with the peer.
template <class View>
struct ncclVirtualBuffer {
  View* view;
  struct ncclBufferArena* arena; // Context-owned. Proxy supplies the offset at execution.
  char* arenaBase;
  size_t offset;
  size_t bytes;

  bool tryBind(View* candidate, size_t start, size_t length) {
    if (view || arena || !candidate || !candidate->base || !length || start % length ||
        length > candidate->bytes || start > candidate->bytes - length)
      return false;
    candidate->retain();
    view = candidate;
    offset = start;
    bytes = length;
    return true;
  }

  bool bindArena(ncclBufferArena* pool, char* base, size_t length) {
    if (view || arena || !pool || !base || !length) return false;
    arena = pool;
    arenaBase = base;
    bytes = length;
    return true;
  }

  // Resolve only when publishing conn.buffs. No device-side indirection.
  char* resolve() const {
    return view ? static_cast<char*>(view->base) + offset : arenaBase;
  }

  // A descriptor can be published once during setup. A plan only checks
  // the binding. In particular it never mutates a captured descriptor.
  bool valid(size_t length) const {
    if (arena) return arenaBase && length && bytes == length;
    return view && view->base && length && bytes == length && bytes <= view->bytes &&
           offset <= view->bytes - bytes && offset % bytes == 0;
  }

  bool publish(char*& slot, size_t length) const {
    if (!valid(length) || (slot && slot != resolve())) return false;
    slot = resolve();
    return true;
  }

  bool matches(const char* slot, size_t length) const {
    return valid(length) && slot == resolve();
  }

  // Transfer the held reference to the transport's release routine.
  View* detach() {
    View* previous = view;
    view = nullptr;
    arena = nullptr;
    arenaBase = nullptr;
    offset = bytes = 0;
    return previous;
  }
};

#endif // NCCL_FABRIC_VIRTUAL_BUFFER_H_
