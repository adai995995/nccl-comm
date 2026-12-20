// SPDX-License-Identifier: Apache-2.0
// Included in the diagnostic executable only. All queries run between phases.
#include <cinttypes>
#include <cstring>
#include <dlfcn.h>
#include <map>

struct ncclResourceRow {
  uint64_t localId, resourceId, connectionId, pageId;
  size_t requested, mapped, offset, bytes;
  int kind, channel, peer, send, index, protocol, candidate;
};
struct ncclCommSnapshot {
  uint64_t localId, commHash, resourceId;
  int rank, nRanks, localRanks, nNodes, fabricSlot, state;
};

template<class T> using ReadFn = size_t (*)(ncclComm_t, T*, size_t);

template<class T>
static std::vector<T> readSnapshot(ncclComm_t comm, ReadFn<T> fn) {
  if (!fn) fail("missing snapshot symbol, check PROBE_BUILD", __LINE__);
  size_t n=fn(comm,nullptr,0);
  for (int tries=0; tries<5; ++tries) {
    std::vector<T> rows(n);
    // The library must not return a partial list when capacity is stale.
    if (n) {
      std::memset(rows.data(),0xa5,n*sizeof(T));
      size_t want=fn(comm,rows.data(),n-1);
      if (want>n-1) {
        auto data=reinterpret_cast<const unsigned char*>(rows.data());
        if (!std::all_of(data,data+n*sizeof(T),[](unsigned char x){return x==0xa5;}))
          fail("partial snapshot",__LINE__);
      }
    }
    size_t got=fn(comm,rows.data(),n);
    if (got<=n) { rows.resize(got); return rows; }
    n=got;
  }
  fail("snapshot did not stabilize",__LINE__);
}

struct ResourceProbe {
  ReadFn<ncclCommSnapshot> comms=reinterpret_cast<ReadFn<ncclCommSnapshot>>(
      dlsym(RTLD_DEFAULT,"ncclTestCommSnapshot"));
  ReadFn<ncclResourceRow> resources=reinterpret_cast<ReadFn<ncclResourceRow>>(
      dlsym(RTLD_DEFAULT,"ncclTestResourceSnapshot"));
  std::map<uint64_t,int> groupOf;
  std::map<uint64_t,ncclCommSnapshot> saved;

  // Identify by set difference, including when creation order is reversed.
  void created(int g) {
    auto rows=readSnapshot(groups[g].comm,comms);
    if (rows.size()!=saved.size()+1) fail("incorrect comm count",__LINE__);
    for (const auto& r:rows) if (!saved.count(r.localId)) {
      if (!r.localId || !r.resourceId || r.state!=2 || r.rank!=groups[g].member ||
          r.nRanks!=groups[g].size || r.localRanks!=width || r.nNodes!=2)
        fail("invalid initial binding",__LINE__);
      groupOf.emplace(r.localId,g);
      saved.emplace(r.localId,r);
    }
    if (saved.size()!=rows.size()) fail("comm identity drift",__LINE__);
  }

  void read(const char* stage) {
    size_t count=0;
    ncclComm_t anchor=nullptr;
    for (const auto& g:groups) if (g.comm) { ++count; anchor=g.comm; }
    if (!anchor) fail("missing live anchor",__LINE__);
    auto domains=readSnapshot(anchor,comms);
    if (domains.size()!=count) fail("unexpected number of live comms",__LINE__);
    auto rows=readSnapshot(anchor,resources);
    printf("METRIC {\"kind\":\"resource_snapshot\",\"rank\":%d,\"stage\":\"%s\",\"domains\":[",rank,stage);
    const char* sep="";
    for (const auto& d:domains) {
      auto it=saved.find(d.localId);
      if (it==saved.end() || d.state!=2 || it->second.resourceId!=d.resourceId ||
          it->second.fabricSlot!=d.fabricSlot || !groups[groupOf.at(d.localId)].comm)
        fail("unknown, stale or changed comm",__LINE__);
      printf("%s[%d,%" PRIu64 ",%" PRIu64 ",%d]",sep,groupOf.at(d.localId),d.localId,d.resourceId,d.fabricSlot);
      sep=",";
    }
    printf("],\"rows\":[");
    sep="";
    for (const auto& r:rows) {
      printf("%s[%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%zu,%zu,%zu,%zu,%d,%d,%d,%d,%d,%d,%d]",
             sep,r.localId,r.resourceId,r.connectionId,r.pageId,r.requested,r.mapped,r.offset,r.bytes,
             r.kind,r.channel,r.peer,r.send,r.index,r.protocol,r.candidate);
      sep=",";
    }
    puts("]}");
  }
};
