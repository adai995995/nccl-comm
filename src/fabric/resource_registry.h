// SPDX-License-Identifier: Apache-2.0
#pragma once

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
  enum Kind { Unknown = -1, P2p, Alias, NetPool, NetSend, NetRecv };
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
