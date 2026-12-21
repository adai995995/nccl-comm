// SPDX-License-Identifier: Apache-2.0
// Dedicated CUPTI build for the two-node AllReduce benchmark.
// Concurrent kernel activity preserves parallel execution. Keep every kernel,
// including generic NCCL kernels whose symbol does not name the collective.
#include <cupti.h>
#include <cupti_activity.h>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <time.h>

#ifndef AUDIT_KERNEL_TYPE
#define AUDIT_KERNEL_TYPE CUpti_ActivityKernel9
#endif

namespace {
constexpr unsigned NBUF = 8, MAX_EVENTS = 65536;
alignas(64) unsigned char raw[NBUF][1 << 20];
std::atomic<bool> busy[NBUF]{};
struct Sample {
  uint64_t start, end;
  uint32_t device, context, stream, correlation;
  char name[192];
};
Sample events[MAX_EVENTS];
std::atomic<unsigned> n{0}, unavailable{0}, invalid{0};
std::atomic<size_t> dropped{0};
std::atomic<int> error{0};
const char* path;
bool enabled;
uint64_t mono0, cupti0;

bool ok(CUptiResult rc) {
  if (rc == CUPTI_SUCCESS) return true;
  int zero = 0;
  error.compare_exchange_strong(zero, int(rc));
  return false;
}
uint64_t mono() {
  timespec ts{};
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return uint64_t(ts.tv_sec)*1000000000 + ts.tv_nsec;
}
void CUPTIAPI request(uint8_t** buf, size_t* bytes, size_t* limit) {
  *limit = 0;
  for (unsigned i=0; i<NBUF; ++i) {
    bool free = false;
    if (!busy[i].compare_exchange_strong(free, true)) continue;
    *buf = raw[i];
    *bytes = sizeof(raw[i]);
    return;
  }
  ++unavailable;
  *buf = nullptr;
  *bytes = 0;
}
void CUPTIAPI complete(CUcontext ctx, uint32_t stream, uint8_t* buf,
                       size_t, size_t valid) {
  CUpti_Activity* a = nullptr;
  while (valid) {
    auto rc = cuptiActivityGetNextRecord(buf, valid, &a);
    if (rc == CUPTI_ERROR_MAX_LIMIT_REACHED || !ok(rc)) break;
    if (a->kind != CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) continue;
    auto k = reinterpret_cast<const AUDIT_KERNEL_TYPE*>(a);
    unsigned i = n.fetch_add(1);
    if (i >= MAX_EVENTS) continue;
    Sample& s = events[i];
    s.start = k->start;
    s.end = k->end;
    s.device = k->deviceId;
    s.context = k->contextId;
    s.stream = k->streamId;
    s.correlation = k->correlationId;
    if (!s.start || s.end <= s.start) ++invalid;
    if (k->name) {
      size_t len = strnlen(k->name, sizeof(s.name)-1);
      memcpy(s.name, k->name, len);
      s.name[len] = 0;
    }
  }
  size_t lost = 0;
  if (ok(cuptiActivityGetNumDroppedRecords(ctx, stream, &lost))) dropped += lost;
  for (unsigned i=0; i<NBUF; ++i) {
    if (buf == raw[i]) { busy[i] = false; return; }
  }
  ++unavailable;
}

__attribute__((constructor)) void init() {
  path = getenv("GPU_AUDIT_FILE");
  if (!path || !*path) return;
  enabled = ok(cuptiActivityRegisterCallbacks(request, complete)) &&
            ok(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
  if (enabled) {
    uint64_t t = mono();
    ok(cuptiGetTimestamp(&cupti0));
    mono0 = t + (mono() - t)/2;
  }
}
__attribute__((destructor)) void finish() {
  if (!path || !*path) return;
  if (enabled) {
    ok(cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED));
    ok(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
  }
  FILE* f = fopen(path, "wx");
  if (!f) { perror("GPU_AUDIT_FILE"); return; }
  const unsigned total = n.load();
  fprintf(f, "# events=%u dropped=%zu overflow=%u unavailable=%u invalid=%u error=%d mono_ns=%llu cupti_ns=%llu\n",
          total, dropped.load(), total > MAX_EVENTS ? total - MAX_EVENTS : 0,
          unavailable.load(), invalid.load(), error.load(),
          (unsigned long long)mono0, (unsigned long long)cupti0);
  fprintf(f, "start_ns\tend_ns\tdevice\tcontext\tstream\tcorrelation\tname\n");
  for (unsigned i=0; i<total && i<MAX_EVENTS; ++i) {
    const auto& s = events[i];
    fprintf(f, "%llu\t%llu\t%u\t%u\t%u\t%u\t%s\n",
            (unsigned long long)s.start, (unsigned long long)s.end, s.device,
            s.context, s.stream, s.correlation, s.name);
  }
  if (fclose(f)) perror("GPU_AUDIT_FILE");
}
} // namespace
