// Usage: p2p_header_pages rank nranks fresh_directory (one process per GPU).
// Use NCCL_ALGO=Ring NCCL_PROTO=Simple NCCL_P2P_READ_ENABLE=0 NCCL_NVLS_ENABLE=0.
#include <cuda_runtime.h>
#include <nccl.h>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>
#include <sys/stat.h>
#include <unistd.h>

static int rank, nranks, checked;
static std::string dir;
static cudaStream_t stream;
constexpr size_t n = 1 << 20, bytes = n * sizeof(float);
static float *src, *dst;
static std::vector<float> host(n);

[[noreturn]] static void fail(const char* what, int line) {
  fprintf(stderr, "FAIL rank=%d line=%d %s\n", rank, line, what);
  _exit(2);
}
static void check(cudaError_t e, int line) {
  if (e != cudaSuccess) fail(cudaGetErrorString(e), line);
}
static void check(ncclResult_t e, int line) {
  if (e != ncclSuccess) fail(ncclGetErrorString(e), line);
}
#define OK(call) check((call), __LINE__)

static void waitFile(const std::string& path) {
  while (access(path.c_str(), F_OK)) usleep(2000);  // alarm bounds blocking calls as well
}
static void memory(const std::string& stage, ncclComm_t comm = nullptr) {
  OK(cudaDeviceSynchronize());
  std::string prefix = dir + "/ready-" + stage + "-";
  if (mkdir((prefix + std::to_string(rank)).c_str(), 0700)) fail("need fresh directory", __LINE__);
  for (int r = 0; r < nranks; ++r) waitFile(prefix + std::to_string(r));
  size_t freeBytes, total;
  OK(cudaMemGetInfo(&freeBytes, &total));
  long long used = total - freeBytes;
  static const long long app = used;
  uint64_t tracked = 0;
  if (comm) OK(ncclCommMemStats(comm, ncclStatGpuMemTotal, &tracked));
  printf(
      "METRIC {\"rank\":%d,\"stage\":\"%s\",\"gpu_used_bytes\":%lld,\"gpu_since_app_bytes\":%lld,"
      "\"tracked_bytes\":%llu,\"checks\":%d}\n",
      rank, stage.c_str(), used, used - app, (unsigned long long)tracked, checked);
}

static ncclComm_t create(const std::string& name, int size) {
  int local = rank % size;
  std::string path = dir + "/id-" + name + "-" + std::to_string(rank - local);
  ncclUniqueId id;
  if (local == 0) {
    OK(ncclGetUniqueId(&id));
    std::ofstream out(path + ".tmp", std::ios::binary);
    out.write(reinterpret_cast<const char*>(&id), sizeof(id));
    out.close();
    if (!out || std::rename((path + ".tmp").c_str(), path.c_str())) fail("publish ID", __LINE__);
  } else {
    waitFile(path);
    std::ifstream in(path, std::ios::binary);
    if (!in.read(reinterpret_cast<char*>(&id), sizeof(id))) fail("read ID", __LINE__);
  }
  ncclComm_t c;
  OK(ncclCommInitRank(&c, size, id, local));
  return c;
}

// Every check changes both the input and expected sum, including each graph replay.
static void exercise(ncclComm_t c, cudaGraphExec_t graph = nullptr) {
  int r, size;
  OK(ncclCommUserRank(c, &r));
  OK(ncclCommCount(c, &size));
  int first = rank - r, peer = (r + size / 2) % size;
  const int seed = (checked + 1) * 257;
  for (size_t i = 0; i < n; ++i) host[i] = float(seed + rank + i % 251);
  OK(cudaMemcpy(src, host.data(), bytes, cudaMemcpyHostToDevice));
  auto verify = [&](int base, int stride) {
    OK(cudaStreamSynchronize(stream));
    OK(cudaMemcpy(host.data(), dst, bytes, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < n; ++i) {
      float expected = float(base + stride * (seed + int(i % 251)));
      if (host[i] != expected) {
        fprintf(stderr, "BADDATA rank=%d check=%d i=%zu observed=%g expected=%g\n", rank, checked, i, host[i],
                expected);
        _exit(4);
      }
    }
    ++checked;
  };
  OK(ncclGroupStart());
  OK(ncclSend(src, n, ncclFloat, peer, c, stream));
  OK(ncclRecv(dst, n, ncclFloat, peer, c, stream));
  OK(ncclGroupEnd());
  verify(first + peer, 1);
  if (graph) OK(cudaGraphLaunch(graph, stream));
  else OK(ncclAllReduce(src, dst, n, ncclFloat, ncclSum, c, stream));
  verify(size * first + size * (size - 1) / 2, size);
}

int main(int argc, char** argv) {
  if (argc != 4) return 2;
  rank = std::atoi(argv[1]);
  nranks = std::atoi(argv[2]);
  dir = argv[3];
  if (rank < 0 || rank >= nranks || nranks < 4 || nranks % 4) return 2;
  setvbuf(stdout, nullptr, _IONBF, 0);
  alarm(180);
  int visible = 0;
  OK(cudaGetDeviceCount(&visible));
  OK(cudaSetDevice(visible == 1 ? 0 : rank));
  OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  OK(cudaMalloc(&src, bytes));
  OK(cudaMalloc(&dst, bytes));
  memory("app_ready");
  auto sub = create("sub", nranks / 2);
  exercise(sub);
  memory("sub", sub);
  auto a = create("world-a", nranks);
  exercise(a);
  memory("world", a);
  cudaGraph_t g;
  cudaGraphExec_t exec;
  OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  OK(ncclAllReduce(src, dst, n, ncclFloat, ncclSum, a, stream));
  OK(cudaStreamEndCapture(stream, &g));
  OK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
  exercise(a, exec);
  auto b = create("world-b", nranks);
  exercise(b);
  exercise(sub);
  memory("three_live", b);
  OK(ncclCommDestroy(sub));
  exercise(a, exec);
  exercise(a, exec);
  memory("replay_after_sub", a);
  OK(cudaGraphExecDestroy(exec));
  OK(cudaGraphDestroy(g));
  OK(ncclCommDestroy(a));
  exercise(b);
  memory("survivor", b);
  OK(ncclCommDestroy(b));
  memory("all_destroyed");
  for (int j = 0; j < 2; ++j) {
    std::string tag = "repeat" + std::to_string(j);
    auto again = create(tag, nranks);
    exercise(again);
    memory(tag + "_live", again);
    OK(ncclCommDestroy(again));
    memory(tag + "_destroyed");
  }
  OK(cudaFree(src));
  OK(cudaFree(dst));
  OK(cudaStreamDestroy(stream));
  printf("PASS rank %d checks=%d p2p=10 allreduce=10 replays=3\n", rank, checked);
}
