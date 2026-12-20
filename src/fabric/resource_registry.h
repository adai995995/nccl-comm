// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "plan_bindings.h"
#include <stddef.h>
#include <stdint.h>
#include <mutex>
#include <unordered_map>
#include <vector>

struct ncclConnector;
class ncclCommRegistry;

// One owner row per physical allocation (connectionId == 0). Other rows
// describe dependencies, never additional bytes of capacity. A connection
// without a covered range has pageId == 0, not a claim that it uses no memory.
struct ncclResourceRow {
  uint64_t localId, resourceId, connectionId, pageId;
  size_t requested, mapped, offset, bytes;
  int kind, channel, peer, send, index, protocol, candidate;
};

class ncclResourceRegistry {
public:
  enum Kind { Unknown = -1, P2p, Alias, NetPool, NetSend, NetRecv, NetSendPool };
  struct Edge {
    int peer, channel; // Communicator rank is needed for negotiated teardown.
    bool send;
    int index, physicalPeer; // Physical peer is scoped to this resource instance.
  };
  using Dependencies = std::unordered_map<ncclConnector*, Edge>;

  // One dependency set, also consumed by the optional Fabric reclaim path.
  bool use(uint64_t localId, ncclConnector* connector, Edge edge);
  Dependencies take(uint64_t localId);
  void disconnect(const void* connector);

  void addPage(uint64_t id, Kind kind, size_t requested);
  uint64_t addNetBank(bool send, size_t requested, size_t mapped);
  void release(uint64_t id);
  // A scoped binding belongs to the specified domain only, even when other
  // domains share the connector. A candidate is not an active device lease.
  void bind(const void* connector, uint64_t id, int protocol, size_t offset, size_t bytes,
            uint64_t localId = 0, bool candidate = false);

  // Resolve the complete schedule under a single lock. The caller holds
  // this comm alive. No registry iterators or connector pointers survive.
  void resolveBindings(uint64_t localId, ncclBufferBindingBlock* block) const {
    if (!block) return;
    std::lock_guard<std::mutex> guard(mutex);
    auto domain = domains.find(localId);
    for (; block; block = block->next) {
      for (unsigned i = 0; i < block->used; ++i) {
        auto& b = block->entries[i];
        auto* c = b.connector;
        b.connector = nullptr;
        if (domain == domains.end()) continue;
        auto edge = domain->second.edges.find(c);
        if (edge == domain->second.edges.end()) continue;
        const Edge& e = edge->second;
        if (b.peer != e.peer || b.channel != e.channel || b.send != e.send || b.index != e.index) continue;
        auto pos = connections.find(c);
        if (pos == connections.end()) continue;
        b.connectionId = pos->second.id;
        if (b.type != ncclBufferBinding::Unknown) continue;
        const Range* match = nullptr;
        if (b.alias) {
          // Never substitute a connector's regular FIFO for a missing
          // domain-specific alias, or another domain's offer.
          auto alias = domain->second.aliases.find(c);
          if (alias != domain->second.aliases.end() && alias->second.protocol == b.protocol)
            match = &alias->second;
        } else {
          for (const auto& r : pos->second.ranges)
            if (r.protocol == b.protocol) { match = &r; break; }
        }
        if (!match) continue;
        auto page = pages.find(match->page);
        if (page == pages.end()) continue;
        b.pageId = match->page;
        b.kind = page->second.kind;
        b.offset = match->offset;
        b.bytes = match->bytes;
        b.type = match->candidate ? ncclBufferBinding::Candidate : ncclBufferBinding::Range;
      }
    }
  }

  // Keep the context alive. Count first, then retry if the capacity changed.
  size_t snapshot(const ncclCommRegistry& comms, ncclResourceRow* rows, size_t capacity) const;
  bool empty() const;

private:
  struct Page {
    Kind kind;
    size_t requested, mapped; // Zero mapped means the backing size is unknown.
  };
  struct Range {
    uint64_t page;
    int protocol;
    size_t offset, bytes;
    bool candidate;
  };
  struct Connection {
    uint64_t id = 0;
    std::vector<Range> ranges;
  };
  struct Domain {
    Dependencies edges;
    std::unordered_map<const void*, Range> aliases;
  };
  mutable std::mutex mutex;
  // Prepared page IDs use the reservation sequence. NET banks have their
  // own namespace and never reuse a released ID within this context.
  uint64_t nextBank = (uint64_t(1) << 63), nextConnection = 1;
  std::unordered_map<uint64_t, Page> pages;
  std::unordered_map<const void*, Connection> connections;
  std::unordered_map<uint64_t, Domain> domains;
};
