// One process per GPU: fabric_reclaim RANK NRANKS FRESH_SHARED_DIR [LOCAL_SIZE=NRANKS]
// Keep TP resident while two independent users of the same extra Ring edges come and go.
#include <cuda_runtime.h>
#include <nccl.h>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>
#include <sys/stat.h>
#include <unistd.h>

static int rank = -1, nranks, checks;
static std::string dir;
static cudaStream_t stream;
static ncclComm_t resident;
static float *src, *dst;
constexpr size_t count = 1 << 20, bytes = count * sizeof(float);
static std::vector<float> host(count);

[[noreturn]] static void fail(const std::string& why, int line) {
  fprintf(stderr, "FAIL rank=%d line=%d %s\n", rank, line, why.c_str());
  _exit(2);
}
static void check(cudaError_t e, int line) {
  if (e != cudaSuccess) fail(cudaGetErrorString(e), line);
}
static void check(ncclResult_t e, int line) {
  if (e != ncclSuccess) fail(ncclGetErrorString(e), line);
}
#define OK(call) check((call), __LINE__)

static int number(const char* arg) {
  char* end;
  long n = std::strtol(arg, &end, 10);
  // Keep every test sum exactly representable in FP32.
  if (arg == end || *end || n < 0 || n > 1024) fail("invalid rank or size", __LINE__);
  return int(n);
}

static void waitFor(const std::string& path) {
  while (access(path.c_str(), F_OK)) usleep(2000); // alarm also bounds blocking NCCL calls
}

// No extra control communicator: its connections could keep the tested edges alive.
static void barrier(const std::string& stage) {
  std::string path = dir + "/" + stage + "-";
  if (mkdir((path + std::to_string(rank)).c_str(), 0700)) fail("need a fresh shared directory", __LINE__);
  if (rank == 0) {
    for (int r = 1; r < nranks; ++r) waitFor(path + std::to_string(r));
    if (mkdir((path + "go").c_str(), 0700)) fail("cannot release barrier", __LINE__);
  } else {
    waitFor(path + "go");
  }
}

static void sample(const char* stage, int cycle = 0) {
  std::string tag = std::to_string(cycle) + "-" + stage;
  OK(cudaDeviceSynchronize());
  barrier(tag + "-ready");
  size_t avail, total;
  OK(cudaMemGetInfo(&avail, &total));
  long long used = total - avail;
  // The surviving TP reports only its own manager. Use CUDA for the device-wide delta.
  uint64_t tracked = 0;
  if (resident) OK(ncclCommMemStats(resident, ncclStatGpuMemTotal, &tracked));
  static const long long app = used;
  static long long prev = used;
  printf("METRIC {\"rank\":%d,\"cycle\":%d,\"stage\":\"%s\",\"first_destroyed\":\"%s\","
         "\"gpu_used_bytes\":%lld,\"gpu_delta_bytes\":%lld,\"gpu_since_app_bytes\":%lld,\"tracked_bytes\":%llu,\"checks\":%d}\n",
         rank, cycle, stage, cycle == 0 ? "-" : cycle % 2 ? "A" : "B", used, used - prev, used - app,
         (unsigned long long)tracked, checks);
  prev = used;
  barrier(tag + "-sampled"); // no rank may allocate or free until everyone has sampled
}

struct Group {
  std::string label;
  int first, stride, size;
  ncclComm_t comm;
};

static Group create(const std::string& label, int first, int stride, int size) {
  Group g{label, first, stride, size, nullptr};
  std::string path = dir + "/id-" + label + "-" + std::to_string(first);
  ncclUniqueId id;
  if (rank == first) {
    OK(ncclGetUniqueId(&id));
    std::ofstream out(path + ".tmp", std::ios::binary);
    out.write(reinterpret_cast<const char*>(&id), sizeof(id));
    out.close();
    if (!out || std::rename((path + ".tmp").c_str(), path.c_str())) fail("publish " + path, __LINE__);
  } else {
    waitFor(path);
    std::ifstream in(path, std::ios::binary);
    if (!in.read(reinterpret_cast<char*>(&id), sizeof(id))) fail("read " + path, __LINE__);
  }
  OK(ncclCommInitRank(&g.comm, size, id, (rank - first) / stride));
  return g;
}

static void verify(const Group& g) {
  const int seed = (++checks) * 257;
  for (size_t i = 0; i < count; ++i) host[i] = float(rank + seed + int(i % 251));
  OK(cudaMemcpyAsync(src, host.data(), bytes, cudaMemcpyHostToDevice, stream));
  OK(cudaMemsetAsync(dst, 0, bytes, stream));
  OK(ncclAllReduce(src, dst, count, ncclFloat, ncclSum, g.comm, stream));
  OK(cudaMemcpyAsync(host.data(), dst, bytes, cudaMemcpyDeviceToHost, stream));
  OK(cudaStreamSynchronize(stream));
  const int rankSum = g.size * g.first + g.stride * g.size * (g.size - 1) / 2;
  for (size_t i = 0; i < count; ++i) {
    float expected = float(rankSum + g.size * (seed + int(i % 251)));
    if (host[i] != expected) {
      fprintf(stderr, "BADDATA rank=%d group=%s check=%d i=%zu got=%g expected=%g\n",
              rank, g.label.c_str(), checks, i, host[i], expected);
      _exit(4);
    }
  }
}

int main(int argc, char** argv) {
  if (argc != 4 && argc != 5) fail("usage: fabric_reclaim RANK NRANKS FRESH_SHARED_DIR [LOCAL_SIZE]", __LINE__);
  rank = number(argv[1]);
  nranks = number(argv[2]);
  dir = argv[3];
  int local = argc == 5 ? number(argv[4]) : nranks;
  if (rank >= nranks || local < 4 || local % 2 || (nranks != local && nranks != 2 * local))
    fail("need one or two hosts, each with an even number of ranks >= 4", __LINE__);
  alarm(240);
  setvbuf(stdout, nullptr, _IONBF, 0);
  int visible;
  OK(cudaGetDeviceCount(&visible));
  OK(cudaSetDevice(visible == 1 ? 0 : rank % local));
  OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  OK(cudaMalloc(&src, bytes));
  OK(cudaMalloc(&dst, bytes));
  sample("app_ready");

  // TP covers a contiguous half-host. Each transient group takes one rank from
  // every half-host, so none of its non-self connections are owned by TP.
  int width = local / 2;
  Group tp = create("TP", rank / width * width, 1, width);
  resident = tp.comm;
  verify(tp);
  sample("tp_ready");
  for (int cycle = 1; cycle <= 3; ++cycle) {
    std::string tag = std::to_string(cycle);
    Group a = create("A" + tag, rank % width, width, nranks / width);
    verify(a);
    sample("a_live", cycle);
    Group b = create("B" + tag, rank % width, width, nranks / width);
    verify(b);
    verify(tp);
    sample("both_live", cycle);

    Group& first = cycle % 2 ? a : b;
    Group& survivor = cycle % 2 ? b : a;
    OK(ncclCommDestroy(first.comm));
    sample("after_first", cycle);
    verify(survivor);
    verify(tp);
    barrier(tag + "-before-last");
    OK(ncclCommDestroy(survivor.comm));
    sample("after_last", cycle);
    verify(tp);
  }
  barrier("before-tp-destroy");
  resident = nullptr;
  OK(ncclCommDestroy(tp.comm));
  sample("all_destroyed");
  OK(cudaFree(dst));
  OK(cudaFree(src));
  OK(cudaStreamDestroy(stream));
  alarm(0);
  printf("PASS rank %d cycles=3 checks=%d\n", rank, checks);
}
