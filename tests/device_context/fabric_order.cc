// One process per GPU, contiguous ranks per host. Use a NEW shared directory for each run.
// g++ -std=c++17 -Ibuild/include -I/usr/local/cuda/include tests/device_context/fabric_order.cc
//     -Lbuild/lib -L/usr/local/cuda/lib64 -lnccl -lcudart -pthread -o fabric_order
// ./fabric_order DIR GLOBAL_RANK NRANKS LOCAL_SIZE dp-first|tp-first|world-first|recreate [MiB=16] [--p2p]
// --p2p adds bidirectional checks on two hosts. Use NCCL_NET_SHARED_BUFFERS=1 for shared NET.
// Two hosts: 16 8 gives DP2 and TP8. One host: 8 8 simulates two TP4 groups and four DP2 groups.
// DP2/TP2 are repeat groups with fresh IDs and the same members as DP/TP.
// recreate keeps DP resident while three TP groups are created, exercised and destroyed in turn.
// Each group uses its own ncclCommInitRank ID. Timings exclude ID exchange, barriers and validation.
// gpu_delta_bytes is relative to the preceding snapshot on this GPU, gpu_since_app_bytes to app_ready.
#include <cuda_runtime.h>
#include <nccl.h>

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
static int rank = -1, nranks, width;
static std::string directory, order;

[[noreturn]] static void fail(const std::string& message, int line) {
  fprintf(stderr, "FAIL rank=%d line=%d %s\n", rank, line, message.c_str());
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
  if (end == arg || *end || n < 0 || n > 65535) fail("invalid numeric argument", __LINE__);
  return static_cast<int>(n);
}

static void publish(const std::string& path, const void* data, size_t bytes) {
  std::string tmp = path + ".tmp";
  std::ofstream out(tmp, std::ios::binary);
  out.write(static_cast<const char*>(data), bytes);
  out.close();
  if (!out || std::rename(tmp.c_str(), path.c_str()) != 0) fail("cannot publish " + path, __LINE__);
}

static void waitFor(const std::string& path) {
  auto end = Clock::now() + std::chrono::seconds(120);
  while (access(path.c_str(), F_OK) != 0) {
    if (Clock::now() > end) fail("timeout waiting for " + path, __LINE__);
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
}

// The control barrier must not create a world communicator before the test does.
static void barrier(const std::string& stage) {
  alarm(180); // Also bound hangs inside a blocking NCCL/CUDA call.
  std::string path = directory + "/" + stage + ".";
  publish(path + std::to_string(rank), "1", 1);
  if (rank == 0) {
    for (int i = 1; i < nranks; ++i) waitFor(path + std::to_string(i));
    publish(path + "go", "1", 1);
  } else {
    waitFor(path + "go");
  }
}

struct Group {
  std::string name;
  int first, stride, size, index;
  ncclComm_t comm = nullptr;

  explicit Group(const std::string& label) : name(label) {
    // Members are global ranks first, first + stride, ..., first + (size - 1) * stride.
    first = name[0] == 'D' ? rank % width : name[0] == 'T' ? rank / width * width : 0;
    stride = name[0] == 'D' ? width : 1;
    size = name[0] == 'D' ? nranks / width : name[0] == 'T' ? width : nranks;
    index = (rank - first) / stride;
  }

  ncclUniqueId uniqueId() const {
    std::string path = directory + "/id-" + name + "-" + std::to_string(first);
    ncclUniqueId id;
    if (index == 0) {
      CHECK(ncclGetUniqueId(&id));
      publish(path, &id, sizeof(id));
    } else {
      waitFor(path);
      std::ifstream in(path, std::ios::binary);
      if (!in.read(reinterpret_cast<char*>(&id), sizeof(id))) fail("cannot read " + path, __LINE__);
    }
    return id;
  }
};

static double elapsedMs(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

static void metric(const std::string& stage, const Group* g, double ms, size_t bytes = 0) {
  CHECK(cudaDeviceSynchronize());
  size_t avail, total;
  CHECK(cudaMemGetInfo(&avail, &total));
  const long long used = static_cast<long long>(total - avail);
  static const long long baseline = used;
  static long long prev = used;
  printf("METRIC {\"rank\":%d,\"order\":\"%s\",\"comm\":\"%s\",\"group_first\":%d,"
         "\"group_rank\":%d,\"group_size\":%d,\"stage\":\"%s\",\"bytes\":%zu,\"wall_ms\":%.6f,"
         "\"gpu_used_bytes\":%lld,\"gpu_delta_bytes\":%lld,\"gpu_since_app_bytes\":%lld}\n",
         rank, order.c_str(), g ? g->name.c_str() : "-", g ? g->first : 0, g ? g->index : rank,
         g ? g->size : nranks, stage.c_str(), bytes, ms, used, used - prev, used - baseline);
  prev = used;
}

int main(int argc, char** argv) {
  const bool p2p = argc > 1 && std::string(argv[argc - 1]) == "--p2p";
  const int positional = argc - int(p2p);
  if (positional != 6 && positional != 7)
    fail("usage: fabric_order DIR RANK NRANKS LOCAL_SIZE dp-first|tp-first|world-first|recreate [MiB] [--p2p]", __LINE__);
  directory = argv[1];
  rank = number(argv[2]);
  nranks = number(argv[3]);
  int local = number(argv[4]);
  order = argv[5];
  int mib = positional == 7 ? number(argv[6]) : 16;
  // Bound the rank count so every validation sum fits exactly in FP32.
  if (local < 1 || rank >= nranks || nranks > 2048 || nranks % local || (nranks == local && local % 2) || !mib)
    fail("check rank, host layout and message size", __LINE__);
  if (p2p && nranks != 2 * local) fail("--p2p requires exactly two hosts", __LINE__);
  width = nranks == local ? local / 2 : local;
  std::vector<std::string> labels;
  if (order == "dp-first") labels = {"DP", "TP", "DP2", "TP2", "World"};
  else if (order == "tp-first") labels = {"TP", "DP", "TP2", "DP2", "World"};
  else if (order == "world-first") labels = {"World", "DP", "TP", "DP2", "TP2"};
  else if (order == "recreate") labels = {"DP", "TP", "TP2", "TP3"};
  else fail("unknown order", __LINE__);

  setvbuf(stdout, nullptr, _IONBF, 0);
  if (mkdir((directory + "/rank-" + std::to_string(rank)).c_str(), 0700) != 0)
    fail("run directory must exist and be fresh", __LINE__);
  alarm(180);
  int visible = 0;
  CHECK(cudaGetDeviceCount(&visible));
  int device = visible == 1 ? 0 : rank % local;
  CHECK(cudaSetDevice(device));
  cudaStream_t stream;
  CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  constexpr size_t small = 4096;
  size_t large = size_t(mib) << 20;
  std::vector<float> host(large / sizeof(float));
  float *send = nullptr, *recv = nullptr;
  CHECK(cudaMalloc(reinterpret_cast<void**>(&send), large));
  CHECK(cudaMalloc(reinterpret_cast<void**>(&recv), large));
  CHECK(cudaMemcpy(send, host.data(), large, cudaMemcpyHostToDevice));
  CHECK(cudaMemset(recv, 0, large));
  printf("META rank=%d device=%d nranks=%d local_size=%d tp_size=%d order=%s\n",
         rank, device, nranks, local, width, order.c_str());
  metric("app_ready", nullptr, 0);
  barrier("ready");

  int pass = 0, p2pPass = 0;
  auto run = [&](const Group& g, const std::string& stage, size_t bytes, int peer = -1) {
    size_t count = bytes / sizeof(float);
    // Change the input on every call so stale output cannot pass validation.
    int tag = peer < 0 ? ++pass * 257 : (++p2pPass + 1) * 4096;
    for (size_t i = 0; i < count; i++) host[i] = float(rank + 1 + tag + int(i % 251));
    CHECK(cudaMemcpy(send, host.data(), bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemset(recv, 0, bytes));
    CHECK(cudaDeviceSynchronize());
    barrier(g.name + "-" + stage);
    auto start = Clock::now();
    if (peer < 0) {
      CHECK(ncclAllReduce(send, recv, count, ncclFloat, ncclSum, g.comm, stream));
    } else {
      CHECK(ncclGroupStart());
      CHECK(ncclSend(send, count, ncclFloat, peer, g.comm, stream));
      CHECK(ncclRecv(recv, count, ncclFloat, peer, g.comm, stream));
      CHECK(ncclGroupEnd());
    }
    CHECK(cudaStreamSynchronize(stream));
    double ms = elapsedMs(start);
    CHECK(cudaMemcpy(host.data(), recv, bytes, cudaMemcpyDeviceToHost));
    int contributors = peer < 0 ? g.size : 1;
    int sum = 0;
    for (int i = 0; i < contributors; ++i) sum += g.first + (peer < 0 ? i : peer) * g.stride + 1;
    for (size_t i = 0; i < count; ++i) {
      float expected = float(sum + contributors * (tag + int(i % 251)));
      if (host[i] != expected) {
        fprintf(stderr, "BADDATA rank=%d comm=%s stage=%s index=%zu value=%g expected=%g\n",
                rank, g.name.c_str(), stage.c_str(), i, host[i], expected);
        _exit(4);
      }
    }
    metric(stage, &g, ms, bytes);
  };
  auto exchange = [&](const Group& g, const std::string& phase) {
    if (!p2p || g.name[0] == 'T') return;
    // DP and World initially use the same physical peer with different logical ranks.
    if (g.name[0] == 'D') {
      run(g, "p2p_" + phase, large, 1 - g.index);
    } else {
      run(g, "p2p_" + phase, large, (rank + local) % nranks);
      // World also connects a new peer. The opposite host applies the inverse permutation.
      if (local > 1) {
        int shifted = rank < local ? local + (rank + 1) % local : (rank - 1) % local;
        run(g, "p2p_shift_" + phase, large, shifted);
      }
    }
  };
  auto destroy = [&](Group& g) {
    barrier(g.name + "-destroy");
    auto start = Clock::now();
    CHECK(ncclCommDestroy(g.comm));
    g.comm = nullptr;
    metric("destroy", &g, elapsedMs(start));
  };

  std::vector<Group> groups;
  for (const auto& label : labels) groups.emplace_back(label);
  for (auto& g : groups) {
    ncclUniqueId id = g.uniqueId();
    barrier(g.name + "-init");
    auto start = Clock::now();
    CHECK(ncclCommInitRank(&g.comm, g.size, id, g.index));
    metric("init", &g, elapsedMs(start));
    run(g, "first_small", small);
    run(g, "first_large", large);
    exchange(g, "first");
    if (order == "recreate" && g.name[0] == 'T') destroy(g);
  }
  run(groups.front(), "after_growth", large);
  exchange(groups.front(), "after_growth");
  destroy(groups.front());
  for (size_t i = 1; i < groups.size(); ++i) {
    if (!groups[i].comm) continue;
    run(groups[i], "survivor_small", small);
    run(groups[i], "survivor_large", large);
    exchange(groups[i], "survivor");
  }
  for (size_t i = groups.size(); i-- > 1;) {
    if (groups[i].comm) destroy(groups[i]);
  }
  CHECK(cudaFree(recv));
  CHECK(cudaFree(send));
  CHECK(cudaStreamDestroy(stream));
  barrier("done");
  alarm(0);
  if (p2p) printf("PASS rank=%d order=%s checks=%d p2p_checks=%d\n", rank, order.c_str(), pass, p2pPass);
  else printf("PASS rank=%d order=%s checks=%d\n", rank, order.c_str(), pass);
}
