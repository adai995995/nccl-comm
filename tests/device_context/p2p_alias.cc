// SPDX-License-Identifier: Apache-2.0
// Build like p2p_protocol.cc. One process per GPU on one host, fresh shared DIR.
// p2p_alias DIR RANK NRANKS [MiB=8] [ROUNDS=16] [--reverse] [--paired] [--bench|--graph|--streams]
// p2p_alias DIR RANK NRANKS KiB SAMPLES [--paired] --probe
// Use NCCL_ALGO=Ring NCCL_PROTO=Simple NCCL_P2P_READ_ENABLE=0 NCCL_NVLS_ENABLE=0.
// Set NCCL_P2P_SIMPLE_ALIAS=1 on every rank. Verify actual FIFO and alias hits
// from the matching trace build separately. Correct output alone permits fallback.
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
static std::string dir;
static int rank = -1, nranks;
static cudaStream_t stream, secondStream;
static bool replay, paired;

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

static int number(const char* arg) {
  char* end;
  long n = std::strtol(arg, &end, 10);
  if (arg == end || *end || n < 0 || n > 131072) fail("invalid integer", __LINE__);
  return int(n);
}

static void publish(const std::string& file, const void* data, size_t bytes) {
  auto tmp = file + ".tmp";
  std::ofstream out(tmp, std::ios::binary);
  out.write(static_cast<const char*>(data), bytes);
  out.close();
  if (!out || std::rename(tmp.c_str(), file.c_str())) fail("cannot publish " + file, __LINE__);
}
static void waitFor(const std::string& file) {
  auto deadline = Clock::now() + std::chrono::seconds(120);
  while (access(file.c_str(), F_OK)) {
    if (Clock::now() > deadline) fail("timeout on " + file, __LINE__);
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
}
static void barrier() {
  alarm(240);
  static int phase;
  auto prefix = dir + "/stage-" + std::to_string(phase++) + ".";
  publish(prefix + std::to_string(rank), "1", 1);
  if (rank == 0) {
    for (int i = 1; i < nranks; ++i) waitFor(prefix + std::to_string(i));
    publish(prefix + "go", "1", 1);
  } else {
    waitFor(prefix + "go");
  }
}
static void snapshot(const char* stage) {
  CHECK(cudaDeviceSynchronize());
  size_t avail, total;
  CHECK(cudaMemGetInfo(&avail, &total));
  long long used = total - avail;
  static const long long base = used;
  printf("METRIC {\"kind\":\"memory\",\"rank\":%d,\"stage\":\"%s\",\"gpu_since_app_bytes\":%lld}\n",
         rank, stage, used - base);
}

// The two sets of possible senders to rank 0 are disjoint, independently
// of NCCL's choice of ring permutation. Other ranks can run ahead of rank 0.
struct Group {
  ncclComm_t comm = nullptr;
  float *send = nullptr, *recv = nullptr;
  int sign, size = 0, localRank = -1, sumRanks = 0;

  void prepare(int index, size_t bytes) {
    sign = index == 0 ? 1 : -1;
    for (int r = 0; r < nranks; ++r) {
      if (r && (r - 1) % 2 != index) continue;
      if (r == rank) localRank = size;
      sumRanks += r;
      ++size;
    }
    if (localRank < 0) return;
    CHECK(cudaMalloc(reinterpret_cast<void**>(&send), bytes));
    CHECK(cudaMalloc(reinterpret_cast<void**>(&recv), bytes));
  }

  void init(int index) {
    if (localRank < 0) return;
    auto file = dir + "/id-" + std::to_string(index);
    ncclUniqueId id;
    if (rank == 0) {
      CHECK(ncclGetUniqueId(&id));
      publish(file, &id, sizeof(id));
    } else {
      waitFor(file);
      std::ifstream in(file, std::ios::binary);
      if (!in.read(reinterpret_cast<char*>(&id), sizeof(id))) fail("short ID read", __LINE__);
    }
    CHECK(ncclCommInitRank(&comm, size, id, localRank));
    printf("METRIC {\"kind\":\"member\",\"rank\":%d,\"comm\":%d,\"local_rank\":%d,\"size\":%d}\n",
           rank, index, localRank, size);
  }
  void destroy() {
    if (comm) CHECK(ncclCommDestroy(comm));
    comm = nullptr;
  }
};

static int value(size_t i, int round) {
  return int(i % 251) + 1 + round;
}

// Swap the middle two operations in every complete ABAB block. Leave
// an odd trailing round as AB, including the initial warmup burst.
static int schedule(int i, int rounds) {
  return paired && i / 4 < rounds / 2 ? (i & ~3) + (i & 1) * 2 + (i & 2) / 2 : i;
}

// Keep each result until the whole burst finishes. No host waits, events
// or input preparation between the two launches or successive rounds.
static void burst(Group* groups, std::vector<float>& host, int first, int rounds) {
  const size_t count = host.size(), bytes = count * sizeof(float);
  for (int j = 0; j < 2; ++j) {
    Group& g = groups[j];
    if (!g.comm) continue;
    for (int r = 0; r < rounds; ++r) {
      for (size_t i = 0; i < count; ++i) host[i] = float(g.sign * (value(i, first + r) + 17 * rank));
      CHECK(cudaMemcpy(g.send + r * count, host.data(), bytes, cudaMemcpyHostToDevice));
    }
    CHECK(cudaMemset(g.recv, 0, rounds * bytes));
  }
  CHECK(cudaDeviceSynchronize());
  barrier();
  auto start = Clock::now();
  // The first burst warms up all connectors. Subsequent bursts can also
  // exercise captured pointers or two independent application streams.
  bool capture = replay && rounds > 1;
  if (capture) CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  for (int i = 0; i < 2 * rounds; ++i) {
    int op = schedule(i, rounds), j = op % 2, r = op / 2;
    Group& g = groups[j];
    if (g.comm) CHECK(ncclAllReduce(g.send + r * count, g.recv + r * count, count, ncclFloat, ncclSum,
                                  g.comm, j && secondStream ? secondStream : stream));
  }
  if (capture) {
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CHECK(cudaStreamEndCapture(stream, &graph));
    CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    for (int i = 0; i < 4; ++i) CHECK(cudaGraphLaunch(exec, stream));
    CHECK(cudaStreamSynchronize(stream));
    CHECK(cudaGraphExecDestroy(exec));
    CHECK(cudaGraphDestroy(graph));
  }
  CHECK(cudaStreamSynchronize(stream));
  if (secondStream) CHECK(cudaStreamSynchronize(secondStream));
  double us = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
  if (rank == 0)
    printf("METRIC {\"kind\":\"burst\",\"first_round\":%d,\"rounds\":%d,\"bytes\":%zu,\"wall_us\":%.3f}\n",
           first, rounds, bytes, us);
  for (int j = 0; j < 2; ++j) {
    Group& g = groups[j];
    if (!g.comm) continue;
    for (int r = 0; r < rounds; ++r) {
      CHECK(cudaMemcpy(host.data(), g.recv + r * count, bytes, cudaMemcpyDeviceToHost));
      for (size_t i = 0; i < count; ++i) {
        float expected = float(g.sign * (g.size * value(i, first + r) + 17 * g.sumRanks));
        if (host[i] != expected) {
          fprintf(stderr, "BADDATA rank=%d comm=%d round=%d i=%zu got=%g expected=%g\n",
                  rank, j, first + r, i, host[i], expected);
          _exit(3);
        }
      }
    }
  }
}

// Keep diagnostic runs to one size. The initial checked burst is plan 1
// on each communicator. No barriers between warmup and the sampled work.
static void probe(Group* groups, std::vector<float>& host, int samples) {
  const int warm = 400;
  barrier();
  for (int i = 0; i < 2 * (warm + samples); ++i) {
    Group& g = groups[schedule(i, warm + samples) % 2];
    if (g.comm) CHECK(ncclAllReduce(g.send, g.recv, host.size(), ncclFloat, ncclSum, g.comm, stream));
  }
  CHECK(cudaStreamSynchronize(stream));
  for (int j = 0; j < 2; ++j) {
    Group& g = groups[j];
    if (!g.comm) continue;
    CHECK(cudaMemcpy(host.data(), g.recv, host.size() * sizeof(float), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < host.size(); ++i)
      if (host[i] != float(g.sign * (g.size * value(i, 0) + 17 * g.sumRanks))) fail("probe result", __LINE__);
  }
  if (!rank) printf("METRIC {\"kind\":\"probe\",\"first_plan\":%d,\"samples\":%d,\"bytes\":%zu}\n",
                    warm + 2, samples, host.size() * sizeof(float));
}

// Only the common receiver timestamps all operations. Peers do not
// synchronize per call, so consecutive senders can queue far ahead.
static void bench(Group* groups, size_t bytes) {
  const int warm = 400, rounds = 1024;
  std::vector<cudaEvent_t> marks(2 * rounds + 3);
  if (!rank) {
    for (auto& event : marks) CHECK(cudaEventCreate(&event));
  }
  barrier();
  for (int i = 0; i < 2 * (warm + rounds); ++i) {
    Group& g = groups[schedule(i, warm + rounds) % 2];
    if (!g.comm) continue;
    if (!rank && i >= 2 * warm) CHECK(cudaEventRecord(marks[i - 2 * warm], stream));
    CHECK(ncclAllReduce(g.send, g.recv, bytes / sizeof(float), ncclFloat, ncclSum, g.comm, stream));
  }
  if (!rank) CHECK(cudaEventRecord(marks[2 * rounds], stream));
  CHECK(cudaStreamSynchronize(stream));
  // Separate sustained bandwidth pass, with no events inside the loop.
  const int batches = 256;
  if (!rank) CHECK(cudaEventRecord(marks[2 * rounds + 1], stream));
  for (int i = 0; i < 2 * batches; ++i) {
    Group& g = groups[schedule(i, batches) % 2];
    if (g.comm) CHECK(ncclAllReduce(g.send, g.recv, bytes / sizeof(float), ncclFloat, ncclSum, g.comm, stream));
  }
  if (!rank) CHECK(cudaEventRecord(marks.back(), stream));
  CHECK(cudaStreamSynchronize(stream));
  if (!rank) {
    float total;
    CHECK(cudaEventElapsedTime(&total, marks[2 * rounds + 1], marks.back()));
    double bus = 0;
    for (int j = 0; j < 2; ++j) bus += 2.0 * (groups[j].size - 1) / groups[j].size;
    std::vector<float> samples;
    for (size_t i = 1; i <= size_t(2 * rounds); ++i) {
      float ms;
      CHECK(cudaEventElapsedTime(&ms, marks[i - 1], marks[i]));
      samples.push_back(ms * 1000);
    }
    std::sort(samples.begin(), samples.end());
    const size_t n = samples.size();
    printf("METRIC {\"kind\":\"latency\",\"bytes\":%zu,\"calls\":%zu,\"p50_us\":%.3f,"
           "\"p99_us\":%.3f,\"busbw_GBs\":%.3f}\n",
           bytes, n, samples[(n - 1) / 2], samples[(99 * n - 1) / 100], bytes * bus * batches / (total * 1e6));
    for (auto event : marks) CHECK(cudaEventDestroy(event));
  }
}

int main(int argc, char** argv) {
  replay = argc > 1 && std::string(argv[argc - 1]) == "--graph";
  bool streams = argc > 1 && std::string(argv[argc - 1]) == "--streams";
  bool timing = argc > 1 && std::string(argv[argc - 1]) == "--bench";
  bool probing = argc > 1 && std::string(argv[argc - 1]) == "--probe";
  if (timing || replay || streams || probing) --argc;
  paired = argc > 1 && std::string(argv[argc - 1]) == "--paired";
  if (paired) --argc;
  bool reverse = argc > 1 && std::string(argv[argc - 1]) == "--reverse";
  if (reverse) --argc;
  if (argc < 4 || argc > 6) fail("usage: p2p_alias DIR RANK NRANKS [MiB] [ROUNDS] [--reverse] [--paired] [--bench|--graph|--streams]", __LINE__);
  dir = argv[1];
  rank = number(argv[2]);
  nranks = number(argv[3]);
  if (probing && argc != 6) fail("usage: p2p_alias DIR RANK NRANKS KiB SAMPLES [--paired] --probe", __LINE__);
  int units = argc > 4 ? number(argv[4]) : 8;
  int rounds = argc > 5 ? number(argv[5]) : 16;
  // Bound all intermediate integer sums to the exact range of FP32.
  if (rank >= nranks || nranks < 3 || nranks > 512 || !units || units > (probing ? 131072 : 128) ||
      rounds < 2 || rounds > (probing ? 256 : 4096))
    fail("expected 3..512 ranks, 1..128 MiB and 2..4096 rounds (probe: 1..131072 KiB and 2..256 samples)", __LINE__);
  if (mkdir((dir + "/rank-" + std::to_string(rank)).c_str(), 0700)) fail("use a fresh shared directory", __LINE__);
  alarm(240);
  int devices;
  CHECK(cudaGetDeviceCount(&devices));
  CHECK(cudaSetDevice(devices == 1 ? 0 : rank));
  CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  if (streams) CHECK(cudaStreamCreateWithFlags(&secondStream, cudaStreamNonBlocking));
  const size_t bytes = size_t(units) << (probing ? 10 : 20);
  const int slots = probing ? 1 : std::min(rounds, std::max(2, 128 / units));
  std::vector<float> host(bytes / sizeof(float));
  Group groups[2];
  for (int i = 0; i < 2; ++i) groups[i].prepare(i, slots * bytes);
  snapshot("app_ready");
  const int first = reverse ? 1 : 0;
  groups[first].init(first);
  snapshot("first_init");
  groups[1 - first].init(1 - first);
  snapshot("second_init");
  burst(groups, host, 0, 1);
  snapshot("first_use");
  if (probing) {
    probe(groups, host, rounds);
  } else {
    for (int r = 1; r <= rounds; r += slots) burst(groups, host, r, std::min(slots, rounds - r + 1));
  }
  if (timing) {
    for (size_t n : {4096u, 1u << 20, 8u << 20, 128u << 20}) {
      if (n <= bytes) bench(groups, n);
    }
  }
  snapshot("both_active");
  barrier();
  groups[first].destroy();
  snapshot("first_destroy");
  burst(groups, host, rounds + 1, 1);
  snapshot("survivor");
  barrier();
  groups[1 - first].destroy();
  snapshot("after_destroy");
  for (auto& g : groups) {
    if (g.send) CHECK(cudaFree(g.send));
    if (g.recv) CHECK(cudaFree(g.recv));
  }
  if (secondStream) CHECK(cudaStreamDestroy(secondStream));
  CHECK(cudaStreamDestroy(stream));
  printf("PASS rank %d\n", rank);
  return 0;
}
