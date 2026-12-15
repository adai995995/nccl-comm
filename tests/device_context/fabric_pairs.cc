// Two hosts, LOCAL_SIZE GPUs each, one process per GPU, host-major global ranks.
// Build like fabric_order.cc. Use a fresh shared directory per run.
// fabric_pairs DIR GLOBAL_RANK LOCAL_SIZE same|shift|single sync|queued|dual MiB WARMUP ITERS [SHIFT]
// Each round issues one AllReduce per group, always A before B. GPU event windows
// include stream waits and launch gaps. Their intersection is not kernel overlap.
#include <cuda_runtime.h>
#include <nccl.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <cstdlib>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include <sys/stat.h>
#include <unistd.h>

using Clock = std::chrono::steady_clock;
static int rank = -1, local;
static std::string dir;

[[noreturn]] static void fail(const std::string& what, int line) {
  fprintf(stderr, "FAIL rank=%d line=%d %s\n", rank, line, what.c_str());
  _exit(2);
}
static void check(cudaError_t e, int line) {
  if (e != cudaSuccess) fail(cudaGetErrorString(e), line);
}
static void check(ncclResult_t e, int line) {
  if (e != ncclSuccess) fail(ncclGetErrorString(e), line);
}
#define CHECK(call) check((call), __LINE__)

static int number(const char* s) {
  char* end;
  long n = std::strtol(s, &end, 10);
  if (end == s || *end || n < 0 || n > 65535) fail("invalid integer", __LINE__);
  return int(n);
}

// Proxy traces use this same host clock. The last GPU acknowledgement
// may be observed by the proxy slightly after the host finishes draining.
static long long monotonicNs() {
  timespec t;
  if (clock_gettime(CLOCK_MONOTONIC, &t)) fail("clock_gettime", __LINE__);
  return 1000000000LL * t.tv_sec + t.tv_nsec;
}

static double elapsed(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

static void publish(const std::string& path, const void* data, size_t bytes) {
  std::string tmp = path + ".tmp";
  std::ofstream out(tmp, std::ios::binary);
  out.write(static_cast<const char*>(data), bytes);
  out.close();
  if (!out || std::rename(tmp.c_str(), path.c_str())) fail("cannot publish " + path, __LINE__);
}

static void waitFor(const std::string& path) {
  auto deadline = Clock::now() + std::chrono::seconds(120);
  while (access(path.c_str(), F_OK)) {
    if (Clock::now() > deadline) fail("timeout on " + path, __LINE__);
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
}

// No NCCL control group, so the barrier creates no measured NET connections.
static void barrier(const std::string& tag) {
  alarm(240);
  auto path = dir + "/" + tag + ".";
  publish(path + std::to_string(rank), "1", 1);
  if (!rank) {
    for (int i = 1; i < 2 * local; ++i) waitFor(path + std::to_string(i));
    publish(path + "go", "1", 1);
  } else {
    waitFor(path + "go");
  }
}

struct Pair {
  ncclComm_t comm;
  cudaStream_t stream;
  float *send, *recv;
  int partner;

  void init(int group, int shift) {
    // A_i <-> B_(i+shift), with a separate ID for every group and every i.
    int side = rank / local;
    int i = (rank % local + local - side * shift) % local;
    partner = side ? i : local + (i + shift) % local;
    auto path = dir + "/id-" + std::to_string(group) + "-" + std::to_string(i);
    ncclUniqueId id;
    if (!side) {
      CHECK(ncclGetUniqueId(&id));
      publish(path, &id, sizeof(id));
    } else {
      waitFor(path);
      std::ifstream in(path, std::ios::binary);
      if (!in.read(reinterpret_cast<char*>(&id), sizeof(id))) fail("short ID read", __LINE__);
    }
    CHECK(ncclCommInitRank(&comm, 2, id, side));
  }

  void launch(size_t count) {
    CHECK(ncclAllReduce(send, recv, count, ncclFloat, ncclSum, comm, stream));
  }
};

static void memory(const char* stage) {
  CHECK(cudaDeviceSynchronize());
  size_t avail, total;
  CHECK(cudaMemGetInfo(&avail, &total));
  long long used = total - avail;
  static long long base = used;
  printf("METRIC {\"kind\":\"memory\",\"rank\":%d,\"stage\":\"%s\",\"gpu_used_bytes\":%lld,"
         "\"gpu_since_app_bytes\":%lld}\n", rank, stage, used, used - base);
}

struct Sample {
  cudaEvent_t begin, end;
  double submit;
};

int main(int argc, char** argv) {
  if (argc != 9 && argc != 10)
    fail("usage: fabric_pairs DIR RANK LOCAL_SIZE same|shift|single sync|queued|dual MiB WARMUP ITERS [SHIFT]", __LINE__);
  dir = argv[1];
  rank = number(argv[2]);
  local = number(argv[3]);
  std::string layout = argv[4], mode = argv[5];
  char* end;
  double mib = std::strtod(argv[6], &end);
  int warmup = number(argv[7]), iters = number(argv[8]);
  int groups = layout == "single" ? 1 : 2;
  int shift = layout == "shift" ? (argc == 10 ? number(argv[9]) : 1) : 0;
  if (!local || rank >= 2 * local || !iters || !(mib > 0 && mib <= 4096) || *end ||
      (layout != "same" && layout != "single" && layout != "shift") ||
      (layout == "shift" && (!shift || shift >= local)) || (argc == 10 && layout != "shift") ||
      (mode != "sync" && mode != "queued" && mode != "dual"))
    fail("invalid layout, mode or sizes", __LINE__);
  size_t n = size_t(mib * (1 << 20)) / sizeof(float), bytes = n * sizeof(float);
  if (!n) fail("message too small", __LINE__);
  if (mkdir((dir + "/rank-" + std::to_string(rank)).c_str(), 0700))
    fail("use a fresh shared directory", __LINE__);
  alarm(240);
  int devices;
  CHECK(cudaGetDeviceCount(&devices));
  CHECK(cudaSetDevice(devices == 1 ? 0 : rank % local));
  cudaStream_t streams[2];
  int streamCount = groups == 2 && mode == "dual" ? 2 : 1;
  for (int i = 0; i < streamCount; ++i) CHECK(cudaStreamCreateWithFlags(&streams[i], cudaStreamNonBlocking));
  Pair pair[2] = {};
  std::vector<float> host(n);
  for (int j = 0; j < groups; ++j) {
    pair[j].stream = streams[j % streamCount];
    CHECK(cudaMalloc(reinterpret_cast<void**>(&pair[j].send), bytes));
    CHECK(cudaMalloc(reinterpret_cast<void**>(&pair[j].recv), bytes));
  }
  cudaEvent_t origin;
  CHECK(cudaEventCreate(&origin));
  std::vector<Sample> samples(iters * groups);
  std::vector<double> hostRound(iters);
  for (Sample& sample : samples) {
    CHECK(cudaEventCreate(&sample.begin));
    CHECK(cudaEventCreate(&sample.end));
  }

  // Change all values between validation phases. No validation copies in timing.
  auto prepare = [&](int j, int phase) {
    for (size_t k = 0; k < n; ++k) host[k] = float(rank + 1 + 1024 * phase + 257 * j + k % 251);
    CHECK(cudaMemcpy(pair[j].send, host.data(), bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemset(pair[j].recv, 0, bytes));
  };
  auto verify = [&](int j, int phase) {
    CHECK(cudaMemcpy(host.data(), pair[j].recv, bytes, cudaMemcpyDeviceToHost));
    for (size_t k = 0; k < n; ++k) {
      float expected = float(rank + pair[j].partner + 2 + 2 * (1024 * phase + 257 * j + k % 251));
      if (host[k] != expected) {
        fprintf(stderr, "BADDATA rank=%d group=%d phase=%d k=%zu got=%g expected=%g\n",
                rank, j, phase, k, host[k], expected);
        _exit(4);
      }
    }
  };
  auto drain = [&] {
    for (int j = 0; j < streamCount; ++j) CHECK(cudaStreamSynchronize(streams[j]));
  };
  memory("app_ready");
  for (int j = 0; j < groups; ++j) {
    barrier("init-" + std::to_string(j));
    pair[j].init(j, j * shift);
    prepare(j, 1);
    CHECK(cudaDeviceSynchronize());
    pair[j].launch(n);
    drain();
    verify(j, 1);
    memory(j ? "after_b" : "after_a");
  }
  for (int j = 0; j < groups; ++j) prepare(j, 2);
  CHECK(cudaDeviceSynchronize());
  barrier("warm");
  for (int i = 0; i < warmup; ++i) {
    for (int j = 0; j < groups; ++j) {
      pair[j].launch(n);
      if (mode == "sync") drain();
    }
  }
  drain();
  if (warmup) for (int j = 0; j < groups; ++j) verify(j, 2);
  for (int j = 0; j < groups; ++j) prepare(j, 3);
  memory("after_warmup");
  barrier("measure");
  CHECK(cudaEventRecord(origin, streams[0]));
  CHECK(cudaEventSynchronize(origin));
  long long startNs = monotonicNs();
  auto start = Clock::now();
  for (int i = 0; i < iters; ++i) {
    auto round = Clock::now();
    for (int j = 0; j < groups; ++j) {
      auto& p = pair[j];
      auto& s = samples[i * groups + j];
      CHECK(cudaEventRecord(s.begin, p.stream));
      auto before = Clock::now();
      p.launch(n);
      s.submit = elapsed(before);
      CHECK(cudaEventRecord(s.end, p.stream));
      if (mode == "sync") drain();
    }
    hostRound[i] = elapsed(round);
  }
  drain();
  double wall = elapsed(start);
  long long endNs = monotonicNs();
  printf("METRIC {\"kind\":\"window\",\"rank\":%d,\"start_ns\":%lld,\"end_ns\":%lld}\n", rank, startNs, endNs);
  memory("after_timed");
  for (int j = 0; j < groups; ++j) verify(j, 3);
  printf("METRIC {\"kind\":\"timing\",\"rank\":%d,\"layout\":\"%s\",\"mode\":\"%s\",\"bytes\":%zu,"
         "\"peer_a\":%d,\"peer_b\":%d,\"warmup\":%d,\"iters\":%d,\"wall_ms\":%.6f,\"ms_per_round\":%.6f}\n",
         rank, layout.c_str(), mode.c_str(), bytes, pair[0].partner, groups == 2 ? pair[1].partner : -1,
         warmup, iters, wall, wall / iters);
  // host_loop_ms includes completion only in sync mode. Batch wall_ms includes
  // the final drain for all modes. Event timestamps are local to this GPU.
  for (int i = 0; i < iters; ++i) {
    float t0[2] = {}, t1[2] = {}, gpu[2] = {};
    double cpu[2] = {};
    for (int j = 0; j < groups; ++j) {
      auto& s = samples[i * groups + j];
      CHECK(cudaEventElapsedTime(t0 + j, origin, s.begin));
      CHECK(cudaEventElapsedTime(t1 + j, origin, s.end));
      CHECK(cudaEventElapsedTime(gpu + j, s.begin, s.end));
      cpu[j] = s.submit;
    }
    float overlap = std::max(0.f, std::min(t1[0], t1[1]) - std::max(t0[0], t0[1]));
    printf("METRIC {\"kind\":\"round\",\"rank\":%d,\"i\":%d,\"host_loop_ms\":%.6f,"
           "\"submit_a_ms\":%.6f,\"submit_b_ms\":%.6f,\"gpu_a_ms\":%.6f,\"gpu_b_ms\":%.6f,"
           "\"a_start_ms\":%.6f,\"b_start_ms\":%.6f,\"window_overlap_ms\":%.6f}\n",
           rank, i, hostRound[i], cpu[0], cpu[1], gpu[0], gpu[1], t0[0], t0[1], overlap);
  }
  // Validate a new round with both groups alive and again after B leaves.
  for (int j = 0; j < groups; ++j) prepare(j, 4);
  CHECK(cudaDeviceSynchronize());
  for (int j = 0; j < groups; ++j) {
    pair[j].launch(n);
    if (mode == "sync") drain();
  }
  drain();
  for (int j = 0; j < groups; ++j) verify(j, 4);
  for (int j = groups - 1; j >= 0; --j) {
    barrier("destroy-" + std::to_string(j));
    CHECK(ncclCommDestroy(pair[j].comm));
    if (j == 1) {
      prepare(0, 5);
      CHECK(cudaDeviceSynchronize());
      pair[0].launch(n);
      drain();
      verify(0, 5);
      memory("survivor");
    }
  }
  barrier("all-destroyed");
  memory("after_destroy");
  for (auto& s : samples) {
    CHECK(cudaEventDestroy(s.begin));
    CHECK(cudaEventDestroy(s.end));
  }
  CHECK(cudaEventDestroy(origin));
  for (int j = 0; j < groups; ++j) {
    CHECK(cudaFree(pair[j].recv));
    CHECK(cudaFree(pair[j].send));
  }
  for (int i = 0; i < streamCount; ++i) CHECK(cudaStreamDestroy(streams[i]));
  alarm(0);
  printf("PASS rank=%d layout=%s mode=%s\n", rank, layout.c_str(), mode.c_str());
  return 0;
}
