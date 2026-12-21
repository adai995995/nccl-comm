// Concurrent use of two independent communicators over the same GPUs.
// One process per GPU (see run_concurrency.py). Use the same host launch
// order on all ranks, including for different user streams. The test uses
// only the public API so the same binary can run against upstream NCCL.
//
// Phases (64 MiB float AllReduce unless overridden by argv[4] in MiB):
//   solo      : A alone and B alone, to get per-comm time
//   same      : every rank enqueues A on s0 then B on s1, then waits for both
//   opposite  : optional unsupported-order stress probe; enabled only by
//               NCCL_TEST_REVERSE_ORDER=1, outside the compatibility checks
// Exit 0 = pass, 3 = hang (watchdog), 4 = wrong result.
#include <nccl.h>
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

#define CUDA(call) do { cudaError_t cuda_err_ = (call); if (cuda_err_ != cudaSuccess) { \
  fprintf(stderr, "CUDA line %d: %s\n", __LINE__, cudaGetErrorString(cuda_err_)); _exit(1); } } while (0)
#define NCCL(call) do { ncclResult_t nccl_err_ = (call); if (nccl_err_ != ncclSuccess) { \
  fprintf(stderr, "NCCL line %d: %s\n", __LINE__, ncclGetErrorString(nccl_err_)); _exit(1); } } while (0)

static ncclUniqueId getId(const std::string& dir, int rank, int wave) {
  std::string path = dir + "/id-" + std::to_string(wave);
  if (rank == 0) {
    ncclUniqueId id;
    NCCL(ncclGetUniqueId(&id));
    std::ofstream f(path + ".tmp", std::ios::binary);
    f.write(reinterpret_cast<char*>(&id), sizeof(id));
    f.close();
    if (!f || std::rename((path + ".tmp").c_str(), path.c_str()) != 0) _exit(1);
  }
  for (int i = 0; i < 6000; ++i) {
    ncclUniqueId id;
    std::ifstream f(path, std::ios::binary);
    if (f.read(reinterpret_cast<char*>(&id), sizeof(id))) return id;
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  fprintf(stderr, "Timed out waiting for %s\n", path.c_str());
  _exit(1);
}

static double now() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Poll instead of blocking so a cross-comm deadlock is reported, not hung forever.
static void waitOrDie(const char* phase, int rank, std::vector<cudaStream_t> streams, double timeoutSec) {
  double deadline = now() + timeoutSec;
  for (;;) {
    bool done = true;
    for (cudaStream_t s : streams) {
      cudaError_t e = cudaStreamQuery(s);
      if (e == cudaErrorNotReady) { done = false; continue; }
      CUDA(e);
    }
    if (done) return;
    if (now() > deadline) {
      printf("HANG rank %d phase %s: streams not finished after %.0f s\n", rank, phase, timeoutSec);
      fflush(stdout);
      _exit(3);
    }
    std::this_thread::sleep_for(std::chrono::microseconds(200));
  }
}

struct Buf { float* send; float* recv; };

static void check(const char* phase, int rank, const Buf& b, size_t count, float expect) {
  std::vector<float> host(4);
  size_t idx[4] = {0, count / 3, count / 2, count - 1};
  for (int i = 0; i < 4; i++) CUDA(cudaMemcpy(&host[i], b.recv + idx[i], sizeof(float), cudaMemcpyDeviceToHost));
  for (int i = 0; i < 4; i++) if (host[i] != expect) {
    printf("BADDATA rank %d phase %s: recv[%zu]=%f expected %f\n", rank, phase, idx[i], host[i], expect);
    fflush(stdout);
    _exit(4);
  }
}

int main(int argc, char** argv) {
  if (argc < 4) return 2;
  setvbuf(stdout, nullptr, _IONBF, 0);
  int rank = std::atoi(argv[1]), nranks = std::atoi(argv[2]);
  const char* sizeArg = argc > 4 ? argv[4] : "64";
  size_t bytes = 0;
  char* endp = nullptr;
  double val = std::strtod(sizeArg, &endp);
  if (endp && (*endp == 'k' || *endp == 'K')) {
    bytes = static_cast<size_t>(val * 1024.0);
  } else {
    bytes = static_cast<size_t>(val * 1024.0 * 1024.0);
  }
  if (bytes < 4 * sizeof(float)) bytes = 4 * sizeof(float);
  size_t count = bytes / sizeof(float);
  const int iters = 10;
  int devices = 0;
  CUDA(cudaGetDeviceCount(&devices));
  if (rank < 0 || rank >= nranks || nranks < 2 || nranks > devices) {
    fprintf(stderr, "Expected one local GPU per rank (rank=%d ranks=%d visible=%d)\n", rank, nranks, devices);
    return 2;
  }
  CUDA(cudaSetDevice(rank));
  CUDA(cudaFree(nullptr));

  ncclComm_t A, B;
  NCCL(ncclCommInitRank(&A, nranks, getId(argv[3], rank, 0), rank));
  NCCL(ncclCommInitRank(&B, nranks, getId(argv[3], rank, 1), rank));

  cudaStream_t s0, s1;
  CUDA(cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking));
  CUDA(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking));
  Buf a, b;
  for (Buf* x : {&a, &b}) {
    CUDA(cudaMalloc(&x->send, count * sizeof(float)));
    CUDA(cudaMalloc(&x->recv, count * sizeof(float)));
  }
  std::vector<float> ones(count, 1.0f), twos(count, 2.0f);
  CUDA(cudaMemcpy(a.send, ones.data(), count * sizeof(float), cudaMemcpyHostToDevice));
  CUDA(cudaMemcpy(b.send, twos.data(), count * sizeof(float), cudaMemcpyHostToDevice));
  auto runA = [&] { NCCL(ncclAllReduce(a.send, a.recv, count, ncclFloat, ncclSum, A, s0)); };
  auto runB = [&] { NCCL(ncclAllReduce(b.send, b.recv, count, ncclFloat, ncclSum, B, s1)); };

  // Warmup (also establishes runtime connections) one comm at a time.
  runA(); waitOrDie("warmup-A", rank, {s0}, 60);
  runB(); waitOrDie("warmup-B", rank, {s1}, 60);

  double t = now();
  for (int i = 0; i < iters; i++) runA();
  waitOrDie("solo-A", rank, {s0}, 60);
  double tA = (now() - t) / iters;
  t = now();
  for (int i = 0; i < iters; i++) runB();
  waitOrDie("solo-B", rank, {s1}, 60);
  double tB = (now() - t) / iters;

  t = now();
  for (int i = 0; i < iters; i++) { runA(); runB(); }
  waitOrDie("same", rank, {s0, s1}, 60);
  double tSame = (now() - t) / iters;
  check("same-A", rank, a, count, float(nranks));
  check("same-B", rank, b, count, 2.0f * nranks);

  double tOpp = -0.001; // Printed as -1 ms when the optional probe is disabled.
  const char* reverseOrder = std::getenv("NCCL_TEST_REVERSE_ORDER");
  if (reverseOrder != nullptr && std::atoi(reverseOrder) == 1) {
    t = now();
    for (int i = 0; i < iters; i++) {
      if (rank % 2 == 0) { runA(); runB(); } else { runB(); runA(); }
    }
    waitOrDie("opposite", rank, {s0, s1}, 30);
    tOpp = (now() - t) / iters;
    check("opposite-A", rank, a, count, float(nranks));
    check("opposite-B", rank, b, count, 2.0f * nranks);
  }

  // Wall-time estimate only. 1 matches the slower solo time and 0 matches
  // their sum. Contention and noise can move this estimate outside [0, 1].
  double ideal = tA > tB ? tA : tB, serial = tA + tB;
  double overlap = serial > ideal ? (serial - tSame) / (serial - ideal) : 0.0;
  printf("RESULT rank %d bytes %zu soloA_ms %.3f soloB_ms %.3f same_ms %.3f opposite_ms %.3f overlap %.2f\n",
         rank, count * sizeof(float), tA * 1e3, tB * 1e3, tSame * 1e3, tOpp * 1e3, overlap);

  NCCL(ncclCommDestroy(B));
  NCCL(ncclCommDestroy(A));
  for (Buf* x : {&a, &b}) {
    CUDA(cudaFree(x->recv));
    CUDA(cudaFree(x->send));
  }
  CUDA(cudaStreamDestroy(s1));
  CUDA(cudaStreamDestroy(s0));
  printf("PASS rank %d\n", rank);
  return 0;
}
