// SPDX-License-Identifier: Apache-2.0
#include "resource_registry.h"
#include "comm_registry.h"
#include <utility>

bool ncclResourceRegistry::use(uint64_t localId, ncclConnector* connector, Edge edge) {
  if (!localId || !connector) return false;
  std::lock_guard<std::mutex> guard(mutex);
  auto& c = connections[connector];
  if (!c.id) c.id = nextConnection++;
  return domains[localId].edges.emplace(connector, edge).second;
}

ncclResourceRegistry::Dependencies ncclResourceRegistry::take(uint64_t localId) {
  std::lock_guard<std::mutex> guard(mutex);
  auto it = domains.find(localId);
  if (it == domains.end()) return {};
  auto edges = std::move(it->second.edges);
  domains.erase(it);
  return edges;
}

void ncclResourceRegistry::disconnect(const void* connector) {
  std::lock_guard<std::mutex> guard(mutex);
  connections.erase(connector);
}

void ncclResourceRegistry::addPage(uint64_t id, Kind kind, size_t requested) {
  if (!id || !requested) return;
  std::lock_guard<std::mutex> guard(mutex);
  pages.emplace(id, Page{kind, requested, 0});
}

uint64_t ncclResourceRegistry::addNetBank(bool send, size_t requested, size_t mapped) {
  if (!requested) return 0;
  std::lock_guard<std::mutex> guard(mutex);
  const uint64_t id = nextBank++;
  pages.emplace(id, Page{send ? NetSend : NetRecv, requested, mapped});
  return id;
}

void ncclResourceRegistry::release(uint64_t id) {
  // Invalidate every range at once, including bindings whose connector
  // outlives the allocation. No reverse scan on free.
  std::lock_guard<std::mutex> guard(mutex);
  pages.erase(id);
}

void ncclResourceRegistry::bind(const void* connector, uint64_t id, int protocol, size_t offset,
                                size_t bytes, uint64_t localId, bool candidate) {
  if (!connector || !bytes) return;
  std::lock_guard<std::mutex> guard(mutex);
  auto p = pages.find(id);
  if (p == pages.end() || offset > p->second.requested || bytes > p->second.requested - offset) return;
  Range value{id, protocol, offset, bytes, candidate};
  if (localId) {
    // An alias offer may be accepted before the connection is requested.
    domains[localId].aliases[connector] = value;
    return;
  }
  auto& ranges = connections[connector].ranges;
  for (auto& r : ranges) {
    if (r.protocol == protocol) {
      r = value;
      return;
    }
  }
  ranges.push_back(value);
}

bool ncclResourceRegistry::empty() const {
  std::lock_guard<std::mutex> guard(mutex);
  return pages.empty() && connections.empty() && domains.empty();
}

size_t ncclResourceRegistry::snapshot(const ncclCommRegistry& comms, ncclResourceRow* rows, size_t capacity) const {
  // Only the reader takes both locks. Join by local ID at query time so
  // eager setup can record edges before the final sharedRes is published.
  std::lock_guard<std::mutex> membership(comms.mutex);
  std::lock_guard<std::mutex> guard(mutex);
  auto visit = [&](ncclResourceRow* out) {
    size_t n = 0;
    auto emit = [&](const ncclResourceRow& r) {
      if (out) out[n] = r;
      ++n;
    };
    for (const auto& item : pages) {
      const Page& p = item.second;
      emit({0, 0, 0, item.first, p.requested, p.mapped, 0, 0, p.kind, -1, -1, -1, -1, -1, 0});
    }
    for (auto* entry = comms.head; entry; entry = entry->next) {
      const auto& comm = entry->row;
      if (!comm.resourceId) continue;
      auto it = domains.find(comm.localId);
      if (it == domains.end()) continue;
      const Domain& d = it->second;
      for (const auto& item : d.edges) {
        auto pos = connections.find(item.first);
        if (pos == connections.end()) continue;
        const Connection& conn = pos->second;
        const Edge& e = item.second;
        ncclResourceRow row{comm.localId, comm.resourceId, conn.id, 0, 0, 0, 0, 0, Unknown,
                            e.channel, e.physicalPeer, int(e.send), e.index, -1, 0};
        auto range = [&](const Range& r) {
          auto p = pages.find(r.page);
          if (p == pages.end()) return;
          row.pageId = r.page;
          row.kind = p->second.kind;
          row.offset = r.offset;
          row.bytes = r.bytes;
          row.protocol = r.protocol;
          row.candidate = r.candidate;
          emit(row);
        };
        for (const auto& r : conn.ranges) range(r);
        auto alias = d.aliases.find(item.first);
        if (alias != d.aliases.end()) range(alias->second);
        if (!row.pageId) emit(row);
      }
    }
    return n;
  };
  const size_t required = visit(nullptr);
  if (rows && capacity >= required) visit(rows);
  return required;
}
