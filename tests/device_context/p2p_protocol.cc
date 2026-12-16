// SPDX-License-Identifier: Apache-2.0
// One rank per GPU, contiguous ranks per host, a new shared directory per run.
// g++ -O2 -std=c++17 -Ibuild/include -I/usr/local/cuda/include tests/device_context/p2p_protocol.cc
//     -Lbuild/lib -L/usr/local/cuda/lib64 -lnccl -lcudart -pthread -o p2p_protocol
// p2p_protocol DIR GLOBAL_RANK NRANKS LOCAL_SIZE local|global NCOMMS WARMUP ITERS [BIG_MiB=16] [--check-roots]
// All groups have independent IDs. "local" runs an independent set on each host.
// Leave NCCL_ALGO/PROTO unset for automatic selection. Sizes do not force a protocol.
// Use 0 0 for WARMUP ITERS to limit diagnostics to cold and lifecycle checks.
// Save each rank's output in rankN.log. Run summarize_p2p_protocol.py DIR after exit.

#include <cuda_runtime.h>
#include <nccl.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <thread>
#include <vector>
#include <sys/stat.h>
#include <unistd.h>

using Clock = std::chrono::steady_clock;
using Micros = std::chrono::microseconds;
static std::string dir;
static int rank = -1, nranks, groupRank, groupSize;
static cudaStream_t stream;

[[noreturn]] static void fail(const std::string& msg, int line) {
  fprintf(stderr, "FAIL rank=%d line=%d %s\n", rank, line, msg.c_str());
  _exit(2);
}
static void check(cudaError_t e, int line) {
  if (e != cudaSuccess) fail(cudaGetErrorString(e), line);
}
static void check(ncclResult_t e, int line) {
  if (e != ncclSuccess) fail(ncclGetErrorString(e), line);
}
#define CHECK(expr) check((expr), __LINE__)

static int number(const char* text) {
  char* end;
  long n = strtol(text, &end, 10);
  if (end == text || *end || n < 0 || n > 65535) fail("invalid numeric argument", __LINE__);
  return static_cast<int>(n);
}

static double elapsed(Clock::time_point start) {
  return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
}
static long long nowUs() {
  return std::chrono::duration_cast<Micros>(std::chrono::system_clock::now().time_since_epoch()).count();
}

template <class T> static void publish(const std::string& path, const T& data) {
  std::string tmp = path + ".tmp";
  std::ofstream out(tmp, std::ios::binary);
  out.write(reinterpret_cast<const char*>(&data), sizeof(T));
  out.close();
  if (!out || std::rename(tmp.c_str(), path.c_str()) != 0) fail("cannot publish " + path, __LINE__);
}
template <class T> static void receive(const std::string& path, T& data) {
  auto deadline = Clock::now() + std::chrono::seconds(120);
  while (access(path.c_str(), F_OK) != 0) {
    if (Clock::now() > deadline) fail("timeout on " + path, __LINE__);
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  std::ifstream in(path, std::ios::binary);
  if (!in.read(reinterpret_cast<char*>(&data), sizeof(T))) fail("short read " + path, __LINE__);
}

// Avoid creating a control communicator or charging filesystem polling to a
// measured collective. Use synchronized host clocks for the release deadline
// only. All elapsed intervals use a local monotonic clock or local GPU events.
static long long alignRanks() {
  alarm(240);
  static int phase;
  std::string prefix = dir + "/stage" + std::to_string(phase++) + ".";
  long long target;
  if (rank == 0) {
    for (int r = 1; r < nranks; ++r) {
      int ready;
      receive(prefix + std::to_string(r), ready);
    }
    target = nowUs() + 30000;
    publish(prefix + "go", target);
  } else {
    publish(prefix + std::to_string(rank), rank);
    receive(prefix + "go", target);
  }
  long long wait = target - nowUs();
  if (wait > 1000000) fail("check host clock synchronization", __LINE__);
  if (wait > 1000) std::this_thread::sleep_for(Micros(wait - 1000));
  while (nowUs() < target) {}
  return nowUs() - target;
}

static void snapshot(const char* stage, int group, size_t bytes, double wall = 0, double submit = 0,
                     long long late = 0) {
  CHECK(cudaDeviceSynchronize());
  size_t avail, total;
  CHECK(cudaMemGetInfo(&avail, &total));
  long long used = static_cast<long long>(total - avail);
  static const long long base = used;
  printf("METRIC {\"kind\":\"snapshot\",\"rank\":%d,\"stage\":\"%s\",\"comm\":%d,\"bytes\":%zu,"
         "\"wall_us\":%.3f,\"submit_us\":%.3f,\"late_us\":%lld,\"gpu_since_app_bytes\":%lld}\n",
         rank, stage, group, bytes, wall, submit, late, used - base);
}

static std::vector<float> host;
struct Group {
  ncclComm_t comm = nullptr;
  float *send = nullptr, *recv = nullptr;
  int index;
  void init(int id, const char* stage) {
    std::string path = dir + "/id-" + std::to_string(rank - groupRank) + "-" + std::to_string(id);
    ncclUniqueId uid;
    if (!groupRank) {
      CHECK(ncclGetUniqueId(&uid));
      publish(path, uid);
    } else {
      receive(path, uid);
    }
    auto late = alignRanks();
    auto start = Clock::now();
    CHECK(ncclCommInitRank(&comm, groupSize, uid, groupRank));
    CHECK(cudaDeviceSynchronize());
    snapshot(stage, index, 0, elapsed(start), 0, late);
  }
  void reduce(size_t bytes) {
    CHECK(ncclAllReduce(send, recv, bytes / sizeof(float), ncclFloat, ncclSum, comm, stream));
  }
  // Small integer inputs make the FP32 sum exact at the supported group sizes.
  float value(size_t i, int phase) const {
    return float(i % 127 + 13 * phase + 29 * index + 1);
  }
  void prepare(size_t bytes, int phase) {
    for (size_t i = 0; i < bytes / sizeof(float); ++i) host[i] = value(i, phase) + groupRank;
    CHECK(cudaMemcpy(send, host.data(), bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemset(recv, 0, bytes));
  }
  void verify(size_t bytes, int phase) const {
    CHECK(cudaMemcpy(host.data(), recv, bytes, cudaMemcpyDeviceToHost));
    int sumRanks = groupSize * (groupSize - 1) / 2;
    for (size_t i = 0; i < bytes / sizeof(float); ++i) {
      float expected = value(i, phase) * groupSize + sumRanks;
      if (host[i] != expected) {
        fprintf(stderr, "BADDATA rank=%d comm=%d phase=%d i=%zu got=%g expected=%g\n",
                rank, index, phase, i, host[i], expected);
        _exit(3);
      }
    }
  }
  // Each root leaves a different Ring edge idle. Follow with an operation
  // using every edge to catch spurious grants and incorrect step advancement.
  void checkRoots() {
    const size_t count = (1u << 18) + 3;
    const size_t bytes = count * sizeof(float);
    for (int root = 0; root < groupSize; ++root) {
      const int phase = 15 + root % 17;
      prepare(bytes, phase);
      // prepare() uses the default stream. Complete its copies and memset
      // before starting work on the nonblocking test stream.
      CHECK(cudaDeviceSynchronize());
      CHECK(ncclBroadcast(send, recv, count, ncclFloat, root, comm, stream));
      CHECK(cudaStreamSynchronize(stream));
      CHECK(cudaMemcpy(host.data(), recv, bytes, cudaMemcpyDeviceToHost));
      for (size_t i = 0; i < count; ++i)
        if (host[i] != value(i, phase) + root) {
          fprintf(stderr, "BADDATA rank=%d comm=%d root=%d i=%zu got=%g expected=%g\n",
                  rank, index, root, i, host[i], value(i, phase) + root);
          _exit(3);
        }
      CHECK(ncclReduce(send, recv, count, ncclFloat, ncclSum, root, comm, stream));
      CHECK(cudaStreamSynchronize(stream));
      if (root == groupRank) verify(bytes, phase);
      prepare(bytes, phase + 1);
      CHECK(cudaDeviceSynchronize());
      reduce(bytes);
      CHECK(cudaStreamSynchronize(stream));
      verify(bytes, phase + 1);
    }

    // AllGather and ReduceScatter advance by ranks-1 chunks, including a
    // partial final chunk. Keep the whole tensor inside the test allocation.
    const size_t n = std::min(count, host.size() / groupSize);
    const size_t total = n * groupSize * sizeof(float);
    prepare(total, 40);
    CHECK(cudaDeviceSynchronize());
    CHECK(ncclAllGather(send, recv, n, ncclFloat, comm, stream));
    CHECK(cudaStreamSynchronize(stream));
    CHECK(cudaMemcpy(host.data(), recv, total, cudaMemcpyDeviceToHost));
    for (int r = 0; r < groupSize; ++r) {
      for (size_t i = 0; i < n; ++i) {
        if (host[r * n + i] != value(i, 40) + r) {
          fprintf(stderr, "BADDATA AllGather rank=%d comm=%d src=%d i=%zu\n", rank, index, r, i);
          _exit(3);
        }
      }
    }
    prepare(total, 41);
    CHECK(cudaDeviceSynchronize());
    CHECK(ncclReduceScatter(send, recv, n, ncclFloat, ncclSum, comm, stream));
    CHECK(cudaStreamSynchronize(stream));
    CHECK(cudaMemcpy(host.data(), recv, n * sizeof(float), cudaMemcpyDeviceToHost));
    const int sumRanks = groupSize * (groupSize - 1) / 2;
    for (size_t i = 0; i < n; ++i) {
      float expected = value(groupRank * n + i, 41) * groupSize + sumRanks;
      if (host[i] != expected) {
        fprintf(stderr, "BADDATA ReduceScatter rank=%d comm=%d i=%zu got=%g expected=%g\n",
                rank, index, i, host[i], expected);
        _exit(3);
      }
    }
  }
  void first(const char* stage, size_t bytes, int phase) {
    prepare(bytes, phase);
    CHECK(cudaDeviceSynchronize());
    auto late = alignRanks();
    auto start = Clock::now();
    reduce(bytes);
    double submit = elapsed(start);
    CHECK(cudaStreamSynchronize(stream));
    snapshot(stage, index, bytes, elapsed(start), submit, late);
    verify(bytes, phase);
  }
};

struct Sample {
  cudaEvent_t begin, end;
  double submit;
};

static void steady(std::vector<Group>& groups, size_t bytes, int phase, int warm, int iters,
                   std::vector<Sample>& samples) {
  auto setup = [&](int p) {
    for (auto& g : groups) g.prepare(bytes, p);
    CHECK(cudaDeviceSynchronize());
    return alignRanks();
  };
  auto batch = [&](int rounds) {
    for (int i = 0; i < rounds; ++i)
      for (auto& g : groups) g.reduce(bytes);
    CHECK(cudaStreamSynchronize(stream));
  };
  if (warm) {
    setup(phase);
    batch(warm);
    for (auto& g : groups) g.verify(bytes, phase);
  }
  auto late = setup(phase + 1);
  auto start = Clock::now();
  for (int i = 0; i < iters; ++i) {
    for (auto& g : groups) {
      auto& s = samples[i * groups.size() + g.index];
      CHECK(cudaEventRecord(s.begin, stream));
      auto before = Clock::now();
      g.reduce(bytes);
      s.submit = elapsed(before);
      CHECK(cudaEventRecord(s.end, stream));
    }
  }
  CHECK(cudaStreamSynchronize(stream));
  double timed = elapsed(start);
  for (auto& g : groups) g.verify(bytes, phase + 1);

  // A separate run measures bandwidth without per-operation event traffic.
  int bwIters = std::min(iters, 256);
  auto bwLate = setup(phase + 2);
  start = Clock::now();
  batch(bwIters);
  double bw = elapsed(start);
  for (auto& g : groups) g.verify(bytes, phase + 2);
  snapshot("steady", -1, bytes);
  printf("METRIC {\"kind\":\"batch\",\"rank\":%d,\"bytes\":%zu,\"wall_us\":%.3f,"
         "\"bw_iters\":%d,\"bw_us\":%.3f,\"late_us\":%lld,\"bw_late_us\":%lld}\n",
         rank, bytes, timed, bwIters, bw, late, bwLate);
  for (size_t i = 0; i < samples.size(); ++i) {
    auto& s = samples[i];
    float ms;
    CHECK(cudaEventElapsedTime(&ms, s.begin, s.end));
    printf("METRIC {\"kind\":\"sample\",\"rank\":%d,\"bytes\":%zu,\"i\":%zu,"
           "\"gpu_us\":%.3f,\"submit_us\":%.3f}\n", rank, bytes, i, 1000.0 * ms, s.submit);
  }
}

int main(int argc, char** argv) {
  const bool roots = argc > 1 && std::string(argv[argc - 1]) == "--check-roots";
  if (roots) --argc;
  if (argc != 9 && argc != 10)
    fail("usage: p2p_protocol DIR RANK NRANKS LOCAL_SIZE local|global NCOMMS WARMUP ITERS [BIG_MiB] [--check-roots]", __LINE__);
  dir = argv[1];
  rank = number(argv[2]);
  nranks = number(argv[3]);
  int local = number(argv[4]), ncomms = number(argv[6]), warm = number(argv[7]), iters = number(argv[8]);
  int bigMiB = argc == 10 ? number(argv[9]) : 16;
  std::string layout = argv[5];
  if (!local || rank >= nranks || nranks % local || (layout != "local" && layout != "global") ||
      !ncomms || ncomms > 16 || bigMiB < 2 || bigMiB > 1024 || (!iters && warm))
    fail("invalid layout or sizes", __LINE__);
  groupSize = layout == "global" ? nranks : local;
  groupRank = rank % groupSize;
  if (groupSize < 2 || groupSize > 4096) fail("expected group size 2..4096", __LINE__);
  if (mkdir((dir + "/rank-" + std::to_string(rank)).c_str(), 0700)) fail("use a fresh directory", __LINE__);
  alarm(240);
  int devices;
  CHECK(cudaGetDeviceCount(&devices));
  CHECK(cudaSetDevice(devices == 1 ? 0 : rank % local));
  CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  const size_t small = 4096, mid = size_t(1) << 20, big = size_t(bigMiB) << 20;
  host.resize(big / sizeof(float));
  std::vector<Group> groups(ncomms);
  for (int j = 0; j < ncomms; ++j) {
    groups[j].index = j;
    CHECK(cudaMalloc(reinterpret_cast<void**>(&groups[j].send), big));
    CHECK(cudaMalloc(reinterpret_cast<void**>(&groups[j].recv), big));
  }
  std::vector<Sample> samples(size_t(iters) * ncomms);
  for (auto& s : samples) {
    CHECK(cudaEventCreate(&s.begin));
    CHECK(cudaEventCreate(&s.end));
  }
  int version;
  CHECK(ncclGetVersion(&version));
  printf("METRIC {\"kind\":\"config\",\"rank\":%d,\"nranks\":%d,\"layout\":\"%s\",\"version\":%d,"
         "\"group_size\":%d,\"ncomms\":%d,\"warmup\":%d,\"iters\":%d,\"big_bytes\":%zu}\n",
         rank, nranks, layout.c_str(), version, groupSize, ncomms, warm, iters, big);
  snapshot("app_ready", -1, 0);
  for (auto& g : groups) g.init(g.index, "init");
  for (auto& g : groups) g.first("first_small", small, 1);
  for (auto& g : groups) g.first("first_big", big, 2);
  if (iters) {
    steady(groups, small, 3, warm, iters, samples);
    steady(groups, mid, 6, warm, iters, samples);
    steady(groups, big, 9, warm, iters, samples);
  }
  if (roots) for (auto& g : groups) g.checkRoots();
  int last = ncomms - 1;
  auto destroy = [&](int i) {
    alignRanks();
    CHECK(ncclCommDestroy(groups[i].comm));
    groups[i].comm = nullptr;
    snapshot("destroy", i, 0);
  };
  destroy(last);
  if (last) groups[0].first("survivor", big, 12);
  groups[last].init(ncomms, "reinit");
  groups[last].first("recreated_small", small, 13);
  groups[last].first("recreated_big", big, 14);
  for (int i = last; i >= 0; --i) destroy(i);
  snapshot("after_destroy", -1, 0);
  for (auto& s : samples) {
    CHECK(cudaEventDestroy(s.begin));
    CHECK(cudaEventDestroy(s.end));
  }
  for (auto& g : groups) {
    CHECK(cudaFree(g.send));
    CHECK(cudaFree(g.recv));
  }
  CHECK(cudaStreamDestroy(stream));
  printf("PASS rank %d\n", rank);
  return 0;
}
