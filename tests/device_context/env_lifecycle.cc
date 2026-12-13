// Internal lifecycle regression test; link against this checkout's static NCCL.
#include "device_env.h"
#include "enqueue.h"
#include "strongstream.h"
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); abort(); } } while (0)
static std::atomic<bool> failEvent{false};
extern "C" cudaError_t __real_cudaEventCreateWithFlags(cudaEvent_t*, unsigned int);
extern "C" cudaError_t __wrap_cudaEventCreateWithFlags(cudaEvent_t* event, unsigned int flags) {
  if (failEvent.exchange(false)) return cudaErrorMemoryAllocation;
  return __real_cudaEventCreateWithFlags(event, flags);
}

static std::atomic<int> queries{0}, configurations{0};
static std::atomic<void*> lastQuery{nullptr};
static std::atomic<bool> failQuery{false};
extern "C" cudaError_t __real_cudaFuncGetAttributes(cudaFuncAttributes*, const void*);
extern "C" cudaError_t __wrap_cudaFuncGetAttributes(cudaFuncAttributes* attr, const void* fn) {
  ++queries;
  lastQuery = const_cast<void*>(fn);
  if (failQuery.exchange(false)) return cudaErrorInvalidDeviceFunction;
  return __real_cudaFuncGetAttributes(attr, fn);
}

// This attribute is queried by probeDeviceFacts before NVML discovery.
static std::atomic<int> probes{0};
static std::atomic<bool> failProbe{false};
extern "C" cudaError_t __real_cudaDeviceGetAttribute(int*, cudaDeviceAttr, int);
extern "C" cudaError_t __wrap_cudaDeviceGetAttribute(int* value, cudaDeviceAttr attr, int dev) {
  if (attr == cudaDevAttrMaxSharedMemoryPerBlockOptin) {
    CHECK(queries > 0);
    ++probes;
    if (failProbe.exchange(false)) return cudaErrorInvalidDevice;
  }
  return __real_cudaDeviceGetAttribute(value, attr, dev);
}

extern "C" cudaError_t __real_cudaFuncSetAttribute(const void*, cudaFuncAttribute, int);
extern "C" cudaError_t __wrap_cudaFuncSetAttribute(const void* fn, cudaFuncAttribute key, int value) {
  cudaError_t err = __real_cudaFuncSetAttribute(fn, key, value);
  if (err == cudaSuccess && key == cudaFuncAttributeMaxDynamicSharedMemorySize) ++configurations;
  return err;
}

int main() {
  CHECK(cudaSetDevice(0) == cudaSuccess);
  CHECK(cudaFree(nullptr) == cudaSuccess);
  // Failure before facts are published must release the registry entry.
  ncclCudaContext* failed = nullptr;
  failProbe = true;
  CHECK(ncclCudaContextTrack(&failed, 0, 1, 0) != ncclSuccess);
  CHECK(failed == nullptr && !failProbe && queries == 1 && probes == 1);

  // A cold concurrent acquire must publish a single fully initialized object.
  queries = 0;
  constexpr int n = 8;
  std::atomic<int> arrived{0};
  std::atomic<bool> release{false};
  ncclCudaContext* contexts[n] = {};
  uint64_t timings[n] = {};
  std::vector<std::thread> threads;
  for (int i = 0; i < n; ++i) threads.emplace_back([&, i] {
    CHECK(cudaSetDevice(0) == cudaSuccess);
    CHECK(cudaFree(nullptr) == cudaSuccess);
    CHECK(ncclCudaContextTrack(&contexts[i], 0, i + 2, 0, &timings[i]) == ncclSuccess);
    arrived.fetch_add(1);
    while (!release.load()) std::this_thread::yield();
    ncclCudaContextDrop(contexts[i]);
  });
  while (arrived.load() != n) std::this_thread::yield();
  CHECK(probes == 2);
  const ncclDeviceFacts* facts;
  CHECK(ncclDeviceFactsGet(0, &facts) == ncclSuccess && probes == 2);
  int owners = 0;
  for (int i = 0; i < n; ++i) {
    if (timings[i]) ++owners;
    CHECK(contexts[i]->facts == facts);
    CHECK(contexts[i] == contexts[0]);
    CHECK(contexts[i]->initState == ncclCudaContext::Ready);
    CHECK(contexts[i]->kernels.symMaxThreads != nullptr);
  }
  CHECK(contexts[0]->refCount == n && owners == 1);

  // All eight callers share one warmup. The warmed function still needs
  // configuration on first use, and the second caller must hit the cache.
  void* fn = lastQuery.load();
  CHECK(fn && queries == 1 && configurations == 0);
  CHECK(contexts[0]->kernels.configuredFnCount == 0);
  CHECK(ncclEnsureKernelConfigured(contexts[0], fn) == ncclSuccess);
  CHECK(queries == 2 && configurations == 1 && contexts[0]->kernels.configuredFnCount == 1);
  CHECK(ncclEnsureKernelConfigured(contexts[1], fn) == ncclSuccess);
  CHECK(queries == 2 && configurations == 1);

  // Another device/context has independent kernel result storage.
  int deviceCount;
  CHECK(cudaGetDeviceCount(&deviceCount) == cudaSuccess && deviceCount >= 2);
  CHECK(cudaSetDevice(1) == cudaSuccess);
  CHECK(cudaFree(nullptr) == cudaSuccess);
  ncclCudaContext* other;
  CHECK(ncclCudaContextTrack(&other, 0, 20, 1) == ncclSuccess);
  CHECK(other->facts && other->facts != facts && other->facts->cudaDev == 1 && probes == 3);
  CHECK(other != contexts[0]);
  CHECK(other->kernels.symMaxThreads != contexts[0]->kernels.symMaxThreads);
  CHECK(queries == 3 && other->kernels.configuredFnCount == 0);
  ncclCudaContextDrop(other);
  release = true;
  for (auto& t : threads) t.join();

  // Last-reference teardown permits a fresh ContextEnv with the same facts.
  CHECK(cudaSetDevice(0) == cudaSuccess);
  ncclCudaContext* recreated;
  failQuery = true; // A failed warmup must leave first use free to retry.
  CHECK(ncclCudaContextTrack(&recreated, 0, 21, 0) == ncclSuccess);
  CHECK(recreated->initState == ncclCudaContext::Ready && recreated->refCount == 1);
  CHECK(recreated->facts == facts);
  CHECK(!failQuery && queries == 4 && recreated->kernels.configuredFnCount == 0);
  CHECK(ncclEnsureKernelConfigured(recreated, fn) == ncclSuccess);
  CHECK(queries == 5 && configurations == 2);
  ncclCudaContextDrop(recreated);
  // Failure after stream creation must also allow another acquire.
  failEvent = true;
  CHECK(ncclCudaContextTrack(&failed, 0, 22, 0) != ncclSuccess);
  CHECK(failed == nullptr && !failEvent);
  CHECK(ncclCudaContextTrack(&recreated, 0, 23, 0) == ncclSuccess);
  CHECK(recreated->facts == facts && probes == 3 && queries == 7);
  ncclCudaContextDrop(recreated);
  puts("PASS: warmup before discovery, failure cleanup, concurrent warmup, first use, cache reuse, context isolation, release/recreate");
}
