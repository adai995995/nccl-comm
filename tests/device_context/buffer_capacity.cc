// Standalone public NCCL API probe. Launch one process per local device.
// ./buffer_capacity rank nranks fresh_dir [warmup] [samples] [comma_sizes_bytes] [batch_iters] [batches]
// AllReduce, fp32, out of place. App allocations stay live through the destroy measurement.
#include <nccl.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#include <unistd.h>

using Clock = std::chrono::steady_clock;
static int rank = -1, nRanks;
static std::string dir;
static double us(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::micro>(b - a).count();
}
[[noreturn]] static void fail(int line, const char* message) {
  std::fprintf(stderr, "ERROR rank %d line %d %s\n", rank, line, message);
  _exit(2);
}
#define CUDA(x) \
  do { \
    auto rc_ = (x); \
    if (rc_ != cudaSuccess) fail(__LINE__, cudaGetErrorString(rc_)); \
  } while (0)
#define NCCL(x) \
  do { \
    auto rc_ = (x); \
    if (rc_ != ncclSuccess) fail(__LINE__, ncclGetErrorString(rc_)); \
  } while (0)

static void publish(const std::string& name, const void* data, size_t size) {
  auto dest = dir + "/" + name;
  auto tmp = dest + ".tmp";
  std::ofstream out(tmp, std::ios::binary);
  out.write(static_cast<const char*>(data), size);
  out.close();
  if (!out || std::rename(tmp.c_str(), dest.c_str())) fail(__LINE__, "publish");
}
static void waitFor(const std::string& name, void* data, size_t size) {
  auto end = Clock::now() + std::chrono::seconds(120);
  auto src = dir + "/" + name;
  while (Clock::now() < end) {
    std::ifstream in(src, std::ios::binary);
    if (in.read(static_cast<char*>(data), size)) return;
    std::this_thread::sleep_for(std::chrono::microseconds(200));
  }
  fail(__LINE__, ("timeout waiting for " + name).c_str());
}
static void barrier(const std::string& tag) {
  std::string base = tag + "-";
  char v = 1;
  publish(base + std::to_string(rank), &v, 1);
  for (int r = 0; r < nRanks; ++r) waitFor(base + std::to_string(r), &v, 1);
}
static long long memory() {
  CUDA(cudaDeviceSynchronize());
  size_t freeBytes, total;
  CUDA(cudaMemGetInfo(&freeBytes, &total));
  return static_cast<long long>(total - freeBytes);
}
struct Row {
  size_t bytes;
  const char* kind;
  int iter;
  double duration, submit;
  long long used;
};
int main(int argc, char** argv) {
  if (argc < 4)
    fail(__LINE__, "usage: buffer_capacity rank nranks fresh_dir [warmup samples sizes batch_iters batches]");
  rank = std::stoi(argv[1]);
  nRanks = std::stoi(argv[2]);
  dir = argv[3];
  int warm = argc > 4 ? std::stoi(argv[4]) : 400;
  int samples = argc > 5 ? std::stoi(argv[5]) : 2048;
  std::stringstream sizesArg(argc > 6 ? argv[6] : "4096,1048576,16777216,268435456");
  int batch = argc > 7 ? std::stoi(argv[7]) : 64;
  int batches = argc > 8 ? std::stoi(argv[8]) : 9;
  std::vector<size_t> sizes;
  for (std::string item; std::getline(sizesArg, item, ',');) {
    size_t size = std::stoull(item);
    if (!size || size % sizeof(float)) fail(__LINE__, "invalid size");
    sizes.push_back(size);
  }
  if (rank < 0 || rank >= nRanks || sizes.empty() || warm < 0 || samples < 1 || batch < 1 || batches < 1)
    fail(__LINE__, "invalid arguments");
  size_t maxBytes = *std::max_element(sizes.begin(), sizes.end());
  // Pre-touch result storage to keep first-write page faults out of the timed loops.
  std::vector<Row> rows(3 + sizes.size() * (samples + batches + 3));
  size_t k = 0;
  int devices;
  CUDA(cudaGetDeviceCount(&devices));
  if (nRanks > devices) fail(__LINE__, "one local device required per rank");
  CUDA(cudaSetDevice(rank));
  cudaStream_t stream;
  cudaEvent_t start, stop;
  CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  CUDA(cudaEventCreate(&start));
  CUDA(cudaEventCreate(&stop));
  float *send, *recv;
  CUDA(cudaMalloc(reinterpret_cast<void**>(&send), maxBytes));
  CUDA(cudaMalloc(reinterpret_cast<void**>(&recv), maxBytes));
  // Bound the host working set. Values and reductions are exact small fp32 integers.
  std::vector<float> host(std::min(maxBytes / sizeof(float), size_t(1) << 18));
  auto prepare = [&](size_t count, int seed) {
    for (size_t j = 0; j < host.size(); ++j) host[j] = float(rank + 1 + seed + (j % 127));
    for (size_t i = 0; i < count; i += host.size()) {
      size_t len = std::min(host.size(), count - i);
      CUDA(cudaMemcpyAsync(send + i, host.data(), len * sizeof(float), cudaMemcpyHostToDevice, stream));
    }
    CUDA(cudaMemsetAsync(recv, 0xff, count * sizeof(float), stream));
    CUDA(cudaStreamSynchronize(stream));
  };
  auto verify = [&](size_t count, int seed, const char* phase) {
    for (size_t i = 0; i < count; i += host.size()) {
      size_t len = std::min(host.size(), count - i);
      CUDA(cudaMemcpy(host.data(), recv + i, len * sizeof(float), cudaMemcpyDeviceToHost));
      for (size_t j = 0; j < len; ++j) {
        float expected = float(nRanks * (nRanks + 1) / 2 + nRanks * (seed + int(j % 127)));
        if (host[j] != expected) {
          std::fprintf(stderr, "ERROR rank=%d phase=%s at=%zu got=%g expected=%g\n", rank, phase, i + j, host[j],
                       expected);
          _exit(4);
        }
      }
    }
  };
  prepare(maxBytes / sizeof(float), 0);
  CUDA(cudaEventRecord(start, stream));
  CUDA(cudaEventRecord(stop, stream));
  rows[k++] = {0, "base", 0, 0, 0, memory()};
  ncclUniqueId id;
  if (rank == 0) {
    NCCL(ncclGetUniqueId(&id));
    publish("id", &id, sizeof(id));
  }
  waitFor("id", &id, sizeof(id));
  barrier("init");
  ncclComm_t comm;
  auto t = Clock::now();
  NCCL(ncclCommInitRank(&comm, nRanks, id, rank));
  double initUs = us(t, Clock::now());
  rows[k++] = {0, "init", 0, initUs, 0, memory()};
  for (size_t s = 0; s < sizes.size(); ++s) {
    const size_t bytes = sizes[s], count = bytes / sizeof(float);
    auto launch = [&]() { NCCL(ncclAllReduce(send, recv, count, ncclFloat, ncclSum, comm, stream)); };
    auto one = [&](const char* name, int i) {
      auto a = Clock::now();
      launch();
      auto b = Clock::now();
      CUDA(cudaStreamSynchronize(stream));
      auto c = Clock::now();
      rows[k++] = {bytes, name, i, us(a, c), us(a, b), -1};
    };
    int seed = int(s) * 3 + 1;
    prepare(count, seed);
    barrier("first" + std::to_string(s));
    one("first", 0);
    rows[k - 1].used = memory();
    verify(count, seed, "first");
    prepare(count, seed + 1);
    barrier("warm" + std::to_string(s));
    t = Clock::now();
    for (int i = 0; i < warm; ++i) {
      launch();
      CUDA(cudaStreamSynchronize(stream));
    }
    double warmUs = us(t, Clock::now());
    rows[k++] = {bytes, "warm", warm, warm ? warmUs / warm : 0.0, 0, -1};
    for (int i = 0; i < samples; ++i) one("lat", i);
    long long live = memory();
    verify(count, seed + 1, "lat");
    prepare(count, seed + 2);
    barrier("bw" + std::to_string(s));
    // Align streams after checking the full output. Events enclose only each batch.
    for (int i = 0; i < 8; ++i) launch();
    CUDA(cudaStreamSynchronize(stream));
    for (int i = 0; i < batches; ++i) {
      CUDA(cudaEventRecord(start, stream));
      for (int j = 0; j < batch; ++j) launch();
      CUDA(cudaEventRecord(stop, stream));
      CUDA(cudaEventSynchronize(stop));
      float ms;
      CUDA(cudaEventElapsedTime(&ms, start, stop));
      rows[k++] = {bytes, "bw", i, double(ms) * 1000 / batch, 0, -1};
    }
    rows[k++] = {bytes, "steady", 0, 0, 0, live};
    verify(count, seed + 2, "bw");
  }
  barrier("destroy");
  t = Clock::now();
  NCCL(ncclCommDestroy(comm));
  double destroyUs = us(t, Clock::now());
  rows[k++] = {0, "destroy", 0, destroyUs, 0, memory()};
  if (k != rows.size()) fail(__LINE__, "wrong sample count");
  CUDA(cudaFree(send));
  CUDA(cudaFree(recv));
  CUDA(cudaEventDestroy(start));
  CUDA(cudaEventDestroy(stop));
  CUDA(cudaStreamDestroy(stream));
  std::ofstream out(dir + "/rank" + std::to_string(rank) + ".csv");
  out << "rank,bytes,kind,iter,us,submit_us,used_bytes\n" << std::fixed << std::setprecision(6);
  for (const auto& r : rows)
    out << rank << ',' << r.bytes << ',' << r.kind << ',' << r.iter << ',' << r.duration << ',' << r.submit << ','
        << r.used << '\n';
  out.close();
  if (!out) fail(__LINE__, "write results");
  std::printf("PASS rank %d sizes=%zu samples=%d warmup=%d batch_iters=%d batches=%d\n", rank, sizes.size(), samples,
              warm, batch, batches);
}
