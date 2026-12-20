// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <stddef.h>
#include <stdint.h>

struct ncclConnector;

// One scheduled access, not a new allocation or a grant. A local page ID
// identifies a backing store only within this CUDA context. Imported
// pointers without a local owner must never acquire a made-up local ID.
struct ncclBufferBinding {
  enum Type : uint8_t { Unknown, Range, Candidate, User, Native };
  ncclConnector* connector; // Planning scratch only, erased by resolveBindings.
  const ncclBufferBinding* sameWork; // Scratch chain, never persisted.
  uint64_t work, connectionId, pageId;
  size_t offset, bytes;
  int peer, kind;
  uint8_t channel, index, protocol;
  bool send, alias;
  Type type;

  // Narrow an acknowledged page to the actual slot baked into kernel
  // arguments. The device still needs a grant on every execution/replay.
  bool select(unsigned slot, size_t size) {
    if (type != Candidate || !size || bytes % size || slot >= bytes / size || offset > SIZE_MAX - bytes)
      return false;
    offset += slot * size;
    bytes = size;
    return true;
  }
};

struct ncclBufferBindingBlock {
  static constexpr unsigned capacity = 16;
  ncclBufferBindingBlock* next;
  unsigned used;
  ncclBufferBinding entries[capacity];
};

struct ncclBufferBindings {
  uint64_t local, resource, seq;
  ncclBufferBindingBlock *first, *last;
  unsigned ranges, candidates, user, unknown, native, tx, rx;
  unsigned work, nvls, collnet, p2p; // Scheduled channel-work items, not allocations.
  bool retained; // Only promoted blocks belong to the graph descriptor pool.

  void append(ncclBufferBindingBlock* b) {
    if (last) last->next = b;
    else first = b;
    last = b;
  }

  void count(const ncclBufferBinding& b) {
    switch (b.type) {
    case ncclBufferBinding::Range: ++ranges; break;
    case ncclBufferBinding::Candidate: ++candidates; break;
    case ncclBufferBinding::User: ++user; break;
    case ncclBufferBinding::Native: ++native; break;
    case ncclBufferBinding::Unknown: ++unknown; break;
    }
  }
};

// The plan walk emits edges in work order per channel. Separate works
// can queue on one page, simultaneous edges in one work cannot. Only
// applies to pooled NET FIFOs. Different lanes can be interleaved
// (e.g. Tree children), so compare all lanes for this work. P2P CTA
// placement has its own validation.
struct ncclBufferFifoCheck {
  const ncclBufferBinding* previous[2][64];

  bool accept(ncclBufferBinding& b) {
    if (b.channel >= 64 || !b.pageId || !b.connectionId) return false;
    auto& prev = previous[b.send][b.channel];
    b.sameWork = prev && prev->work == b.work ? prev : nullptr;
    for (auto* p = b.sameWork; p; p = p->sameWork) {
      if (p->pageId == b.pageId && p->connectionId != b.connectionId) return false;
    }
    prev = &b;
    return true;
  }
};
