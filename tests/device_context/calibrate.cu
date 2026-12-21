// SPDX-License-Identifier: Apache-2.0
// Bracket GPU %globaltimer with the host's CLOCK_MONOTONIC on the same node.
// This is a separate kernel outside the workload, never inside a capture.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <string>

static __global__ void stamp(unsigned long long* sample) {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  *sample = t;
}
static long long nowNs() {
  timespec ts;
  if (clock_gettime(CLOCK_MONOTONIC, &ts)) std::abort();
  return ts.tv_sec * 1000000000LL + ts.tv_nsec;
}
static void checkClock(cudaError_t status) {
  if (status != cudaSuccess) {
    fprintf(stderr, "Timer calibration failed: %s\n", cudaGetErrorString(status));
    std::exit(2);
  }
}
extern "C" void calibrate(int rank, const char* dir, int pass) {
  unsigned long long* value;
  checkClock(cudaMallocHost(&value, sizeof(*value)));
  long long best = 1000000000LL, left = 0, right = 0;
  unsigned long long sample = 0;
  for (int i=0; i<64; ++i) {
    const long long begin = nowNs();
    stamp<<<1,1>>>(value);
    checkClock(cudaDeviceSynchronize());
    const long long end = nowNs();
    if (end - begin < best) {
      left = begin;
      right = end;
      best = right - left;
      sample = *value;
    }
  }
  checkClock(cudaFreeHost(value));
  auto file = std::string(dir) + "/clock" + std::to_string(rank) + ".csv";
  auto* f = fopen(file.c_str(), pass ? "a" : "wx");
  if (!f || !sample || fprintf(f, "%d,%lld,%llu,%lld\n", pass, left, sample, right) < 0 || fclose(f))
    std::exit(2);
}
