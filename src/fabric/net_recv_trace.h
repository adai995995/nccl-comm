/*************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 *************************************************************************/
#ifndef NCCL_FABRIC_NET_RECV_TRACE_H_
#define NCCL_FABRIC_NET_RECV_TRACE_H_

#if defined(NCCL_NET_RECV_TRACE) && defined(NCCL_OS_LINUX)
#include "param.h"
#include "debug.h"
#include <new>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <unistd.h>

// One writer and one bounded array per progress thread. No file I/O, heap
// allocation or synchronization in the progress loop. Emit only local IDs.
class ncclNetRecvTrace {
  struct Event {
    uint64_t ns, buf, comm, op, bytes;
    int channel, peer, device, netDev;
    char kind;
  };
  static constexpr size_t capacity = 1u << 18;
  Event* events = nullptr;
  size_t count = 0;
  size_t dropped = 0;
  FILE* output = nullptr;

  static ncclNetRecvTrace*& local() {
    static thread_local ncclNetRecvTrace* t = nullptr;
    return t;
  }

 public:
  ncclNetRecvTrace() {
    const char* dir = ncclGetEnv("NCCL_NET_RECV_TRACE_DIR");
    if (!dir || !dir[0]) return;
    char path[4096];
    int n = snprintf(path, sizeof(path), "%s/recv-XXXXXX", dir);
    if (n < 0 || static_cast<size_t>(n) >= sizeof(path)) return;
    int fd = mkstemp(path);
    if (fd < 0) {
      WARN("Cannot create NET receive trace");
      return;
    }
    output = fdopen(fd, "w");
    if (!output) {
      close(fd);
      WARN("Cannot open NET receive trace");
      return;
    }
    events = new (std::nothrow) Event[capacity];
    if (!events) {
      dropped = 1;
      WARN("Cannot allocate NET receive trace");
      return;
    }
    local() = this;
  }

  ~ncclNetRecvTrace() {
    local() = nullptr;
    if (!output) return;
    fprintf(output, "# events=%zu dropped=%zu\nns,buf,comm,op,channel,peer,device,netdev,bytes,event\n", count, dropped);
    for (size_t i = 0; i < count; ++i) {
      const Event& e = events[i];
      fprintf(output, "%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%d,%d,%d,%d,%" PRIu64 ",%c\n",
              e.ns, e.buf, e.comm, e.op, e.channel, e.peer, e.device, e.netDev, e.bytes, e.kind);
    }
    int failed = ferror(output);
    if (fclose(output) || failed || dropped) WARN("NET receive trace incomplete (dropped %zu)", dropped);
    delete[] events;
  }

  static uint64_t now() {
    if (!local()) return 0;
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return uint64_t(ts.tv_sec) * 1000000000 + ts.tv_nsec;
  }

  static void record(uint64_t ns, char kind, uint64_t id, uint64_t comm, uint64_t op,
                     int channel, int peer, int device, int netDev, uint64_t bytes) {
    auto* t = local();
    if (!t) return;
    if (t->count < capacity) {
      t->events[t->count++] = {ns, id, comm, op, bytes, channel, peer, device, netDev, kind};
    } else {
      ++t->dropped;
    }
  }
};
#endif
#endif
