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
#if defined(NCCL_BUFFER_PLAN_TRACE)
#include "buffer_shadow.h"
#include <algorithm>
#include <fcntl.h>
#include <memory>
#endif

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

#if defined(NCCL_BUFFER_PLAN_TRACE)
  FILE* shadow = nullptr;

  // Reuse the receive trace's random suffix so concurrent proxies can be paired.
  static FILE* openShadow(const char* dir, const char* suffix) {
    char path[4096];
    int n = snprintf(path, sizeof(path), "%s/shadow-%s", dir, suffix);
    if (n < 0 || static_cast<size_t>(n) >= sizeof(path)) return nullptr;
    int fd = open(path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    if (fd < 0) return nullptr;
    FILE* file = fdopen(fd, "w");
    if (!file) close(fd);
    return file;
  }

  struct Item {
    const Event* event;
    uint32_t index;
  };
  struct State {
    const Event* begin;
    ncclBufferShadowPool::Lease lease;
    bool seen;
  };
  static bool sameClass(const Event& a, const Event& b) {
    return a.device == b.device && a.netDev == b.netDev && a.bytes == b.bytes;
  }

  // At proxy shutdown, replay accepted receives through the last GPU ack.
  // A class is a sizing hypothesis. No hardware mappings are changed.
  bool replayShadow(bool rawFailed) {
    fprintf(shadow, "device,netdev,bytes,buffers,intervals,peak_blocks,active,errors,dropped,valid\n");
    auto summary = [&](bool ok) {
      fprintf(shadow, "-1,-1,0,0,0,0,0,%d,%zu,%d\n", !ok, dropped, ok);
      return ok;
    };
    if (rawFailed || dropped || !events) return summary(false);
    if (!count) return summary(true);

    // Trace IDs can be sparse. Assign compact state indices, checking that
    // each physical allocation has one immutable identity in this trace.
    std::unique_ptr<Item[]> items(new (std::nothrow) Item[count]);
    if (!items) return summary(false);
    for (size_t i = 0; i < count; ++i) {
      if (!events[i].bytes || (i && events[i].ns < events[i - 1].ns)) return summary(false);
      items[i] = {events + i, 0};
    }
    std::sort(items.get(), items.get() + count, [](const Item& a, const Item& b) {
      return a.event->buf < b.event->buf;
    });
    uint32_t nstates = 0;
    for (size_t i = 0; i < count; ++i) {
      const Event& e = *items[i].event;
      if (!i || e.buf != items[i - 1].event->buf) {
        ++nstates;
      } else {
        const Event& prev = *items[i - 1].event;
        if (!sameClass(e, prev) || e.peer != prev.peer || e.channel != prev.channel) return summary(false);
      }
      items[i].index = nstates - 1;
    }
    std::unique_ptr<State[]> states(new (std::nothrow) State[nstates]());
    if (!states) return summary(false);

    // Preserve the original event order within each class, even on clock ties.
    std::sort(items.get(), items.get() + count, [](const Item& a, const Item& b) {
      if (a.event->device != b.event->device) return a.event->device < b.event->device;
      if (a.event->netDev != b.event->netDev) return a.event->netDev < b.event->netDev;
      if (a.event->bytes != b.event->bytes) return a.event->bytes < b.event->bytes;
      return a.event < b.event;
    });
    bool valid = true;
    for (size_t first = 0; first < count;) {
      const Event& key = *items[first].event;
      size_t end = first;
      uint32_t buffers = 0;
      while (end < count && sameClass(key, *items[end].event)) {
        State& s = states[items[end++].index];
        if (!s.seen) ++buffers;
        s.seen = true;
      }
      ncclBufferShadowPool pool(first + 1, buffers);
      size_t errors = !pool.valid(), intervals = 0;
      for (size_t i = first; i < end && pool.valid(); ++i) {
        const Event& e = *items[i].event;
        State& s = states[items[i].index];
        if (e.kind == 'B') {
          if (s.begin || !pool.reserve(1, &s.lease)) ++errors;
          else s.begin = &e;
        } else if (e.kind == 'E' && s.begin && e.comm == s.begin->comm && e.op == s.begin->op &&
                   pool.retire(s.lease)) {
          s.begin = nullptr;
          ++intervals;
        } else {
          ++errors;
        }
      }
      errors += pool.active();
      fprintf(shadow, "%d,%d,%" PRIu64 ",%u,%zu,%u,%u,%zu,0,%d\n", key.device, key.netDev, key.bytes, buffers,
              intervals, pool.peak(), pool.active(), errors, errors == 0);
      if (errors) valid = false;
      first = end;
    }
    return valid;
  }
#endif

  static ncclNetRecvTrace*& local() {
    static thread_local ncclNetRecvTrace* t = nullptr;
    return t;
  }

 public:
  ncclNetRecvTrace() {
    const char* dir = ncclGetEnv("NCCL_NET_RECV_TRACE_DIR");
#if defined(NCCL_BUFFER_PLAN_TRACE)
    if (!dir || !dir[0]) dir = ncclGetEnv("NCCL_BUFFER_PLAN_TRACE_DIR");
#endif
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
#if defined(NCCL_BUFFER_PLAN_TRACE)
    shadow = openShadow(dir, path + n - 6);
    if (!shadow) WARN("Cannot create NET buffer shadow summary");
#endif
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
    if (fclose(output)) failed = 1;
    if (failed || dropped) WARN("NET receive trace incomplete (dropped %zu)", dropped);
#if defined(NCCL_BUFFER_PLAN_TRACE)
    if (shadow) {
      bool ok = replayShadow(failed);
      if (ferror(shadow)) ok = false;
      if (fclose(shadow) || !ok) WARN("NET buffer shadow summary incomplete");
    }
#endif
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
