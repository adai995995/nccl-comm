// SPDX-License-Identifier: Apache-2.0
// One process per GPU. Use a new, private, shared directory for each run.
// footprint DIR RANK NRANKS WORLD_COMMS HALF MODE OP KIB ITERS [LOCAL_RANKS [WIDTH]]
// HALF=1 adds two independent half-world communicators, one per rank.
// MODE=alt|group|graph|graph-alt. OP=allreduce|allgather|broadcast.
// KIB is the output size per rank. AllGather inputs are KIB / group size.
// First use is serial in every run. Use the batch windows for steady peaks.

#include <cuda_runtime.h>
#include <nccl.h>
#if NCCL_VERSION_CODE >= NCCL_VERSION(2, 31, 0)
#include <nccl_device/host.h>
#endif
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <string>
#include <vector>
#include <unistd.h>

// Optional GPU/host clock calibration supplied by the diagnostic build.
extern "C" void calibrate(int rank, const char* dir, int pass) __attribute__((weak));

static int rank = -1, nranks, device;
static std::string dir, mode, op;
static FILE* output;
static std::vector<float> host;

[[noreturn]] static void fail(const char* msg, int line) {
  fprintf(stderr, "FAIL rank=%d line=%d %s\n", rank, line, msg);
  _exit(2);
}
static void check(cudaError_t err, int line) {
  if (err != cudaSuccess) fail(cudaGetErrorString(err), line);
}
static void check(ncclResult_t err, int line) {
  if (err != ncclSuccess) fail(ncclGetErrorString(err), line);
}
#define CHECK(expr) check((expr), __LINE__)

static int number(const char* arg) {
  char* end;
  long n = strtol(arg, &end, 10);
  if (end == arg || *end || n < 0 || n > 262144) fail("invalid argument", __LINE__);
  return static_cast<int>(n);
}
static long long now() {
  timespec ts;
  if (clock_gettime(CLOCK_MONOTONIC, &ts)) fail("clock_gettime", __LINE__);
  return ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

template <class T> static void publish(const std::string& path, const T& data) {
  auto tmp = path + ".tmp";
  std::ofstream f(tmp, std::ios::binary);
  f.write(reinterpret_cast<const char*>(&data), sizeof(data));
  f.close();
  if (!f || rename(tmp.c_str(), path.c_str())) fail("publish", __LINE__);
}

// No extra NCCL group for control traffic. Reuse a monotone phase per rank
// so that even long serial runs do not leave thousands of barrier files.
static void barrier() {
  static int phase = 0;
  auto path = [](int r) { return dir + "/ready." + std::to_string(r); };
  alarm(180);
  publish(path(rank), ++phase);
  for (int r = 0; r < nranks; ++r) {
    if (r == rank) continue;
    int seen;
    while (!std::ifstream(path(r), std::ios::binary).read(reinterpret_cast<char*>(&seen), sizeof(seen)) ||
           seen < phase)
      usleep(1000);
  }
}

struct Domain {
  int id, size, member;
  unsigned long long hash = 0;
  size_t count;
  cudaStream_t stream;
  ncclComm_t comm;
  float *src, *dst;
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;

  void setup(int index, int n) {
    size = n;
    member = rank % n;
    id = index + rank / n;
    count = op == "allgather" ? host.size() / n : host.size();
    CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CHECK(cudaMalloc(reinterpret_cast<void**>(&src), count * sizeof(float)));
    CHECK(cudaMalloc(reinterpret_cast<void**>(&dst), host.size() * sizeof(float)));
  }

  void init() {
    auto path = dir + "/uid." + std::to_string(id);
    ncclUniqueId uid{};
    if (!member) {
      CHECK(ncclGetUniqueId(&uid));
      publish(path, uid);
    }
    barrier();
    if (member && !std::ifstream(path, std::ios::binary).read(reinterpret_cast<char*>(&uid), sizeof(uid)))
      fail("read uid", __LINE__);
    CHECK(ncclCommInitRank(&comm, size, uid, member));
    if (!member && unlink(path.c_str())) fail("remove uid", __LINE__);
#if NCCL_VERSION_CODE >= NCCL_VERSION(2, 31, 0)
    ncclCommProperties_t props = NCCL_COMM_PROPERTIES_INITIALIZER;
    CHECK(ncclCommQueryProperties(comm, &props));
    hash = props.commHash;
#endif
  }

  void launch() {
    if (exec) CHECK(cudaGraphLaunch(exec, stream));
    else if (op == "allreduce") CHECK(ncclAllReduce(src, dst, count, ncclFloat, ncclSum, comm, stream));
    else if (op == "allgather") CHECK(ncclAllGather(src, dst, count, ncclFloat, comm, stream));
    else CHECK(ncclBroadcast(src, dst, count, ncclFloat, 0, comm, stream));
  }
  void capture() {
    CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    launch();
    CHECK(cudaStreamEndCapture(stream, &graph));
    CHECK(cudaGraphInstantiateWithFlags(&exec, graph, 0));
  }

  // Exact FP32 sums, distinct for every communicator, source and iteration.
  int seed(size_t i, int iter) const {
    return 1 + int(i % 251) + 257 * id + 8192 * iter;
  }
  void prepare(int iter) {
    for (size_t i = 0; i < count; ++i) host[i] = float(seed(i, iter) + member);
    CHECK(cudaMemcpy(src, host.data(), count * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemset(dst, 0, host.size() * sizeof(float)));
  }
  void verify(int iter) const {
    CHECK(cudaMemcpy(host.data(), dst, host.size() * sizeof(float), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < host.size(); ++i) {
      int expected = seed(i % count, iter);
      if (op == "allreduce") expected = expected * size + size * (size - 1) / 2;
      if (op == "allgather") expected += int(i / count);
      if (host[i] != float(expected)) {
        fprintf(stderr, "BAD rank=%d comm=%d iter=%d i=%zu got=%g expected=%d\n",
                rank, id, iter, i, host[i], expected);
        _exit(3);
      }
    }
  }
};

static void snapshot(const char* stage, const Domain* d = nullptr, int iter = 0,
                     long long begin = 0, long long end = 0) {
  CHECK(cudaDeviceSynchronize());
  size_t freeBytes, total;
  CHECK(cudaMemGetInfo(&freeBytes, &total));
  long long used = static_cast<long long>(total - freeBytes);
  static const long long baseline = used;
  fprintf(output, "%d,%d,%s,%s,%s,%d,%d,%zu,%zu,%lld,%d,%.3f,%llu,%d,%lld,%lld\n",
          rank, device, mode.c_str(), op.c_str(), stage, d ? d->id : -1, d ? d->size : nranks,
          d ? d->count * sizeof(float) : 0, host.size() * sizeof(float), used - baseline,
          iter, (end - begin) / 1000.0, d ? d->hash : 0ULL, int(getpid()), begin, end);
  if (fflush(output) || ferror(output)) fail("snapshot", __LINE__);
}

int main(int argc, char** argv) {
  if (argc < 10 || argc > 12) fail("DIR RANK NRANKS WORLD_COMMS HALF MODE OP KIB ITERS [LOCAL_RANKS [WIDTH]]", __LINE__);
  dir = argv[1];
  rank = number(argv[2]);
  nranks = number(argv[3]);
  int worlds = number(argv[4]), half = number(argv[5]);
  mode = argv[6];
  op = argv[7];
  int kib = number(argv[8]), iters = number(argv[9]);
  const char* localArg = argc >= 11 ? argv[10] : getenv("LOCAL_RANKS");
  int local = localArg ? number(localArg) : nranks;
  bool graph = mode == "graph" || mode == "graph-alt";
  bool serial = mode == "alt" || mode == "graph-alt";
  int width = argc == 12 ? number(argv[11]) : 0;
  if (width == 0) width = serial ? 1 : worlds + half;
  if (nranks < 2 || nranks > 32 || rank >= nranks || !local || nranks % local ||
      !worlds || worlds > 16 || half > 1 || (half && (nranks < 4 || nranks % 2)) ||
      width > worlds + half || (serial && width != 1) ||
      (!graph && !serial && mode != "group") || (op != "allreduce" && op != "allgather" && op != "broadcast") ||
      !kib || (op == "allgather" && (kib * 256) % nranks) || !iters || iters > 62)
    fail("invalid group, mode, operation, size or iteration count", __LINE__);

  alarm(180);
  output = fopen((dir + "/rank" + std::to_string(rank) + ".csv").c_str(), "wx");
  if (!output) fail("expected a new shared directory", __LINE__);
  fprintf(output, "rank,device,mode,op,stage,comm,nranks,input_bytes,output_bytes,bytes_delta,iteration,"
                  "wall_us,comm_hash,pid,host_begin_ns,host_end_ns\n");
  int devices;
  CHECK(cudaGetDeviceCount(&devices));
  device = devices == 1 ? 0 : rank % local;
  CHECK(cudaSetDevice(device));
  host.resize(size_t(kib) * 1024 / sizeof(float));
  std::vector<Domain> domains(worlds + half);
  for (int i = 0; i < worlds + half; ++i) domains[i].setup(i, i < worlds ? nranks : nranks / 2);
  snapshot("app_ready");
  if (calibrate) calibrate(rank, dir.c_str(), 0);
  for (auto& d : domains) {
    d.init();
    snapshot("init", &d);
  }
  for (auto& d : domains) {
    d.prepare(0);
    CHECK(cudaDeviceSynchronize());
    barrier();
    auto start = now();
    d.launch();
    CHECK(cudaStreamSynchronize(d.stream));
    snapshot("first", &d, 0, start, now());
    d.verify(0);
  }
  if (graph) {
    barrier();
    for (auto& d : domains) d.capture();
    snapshot("capture");
  }
  for (int i = 1; i <= iters; ++i) {
    for (auto& d : domains) d.prepare(i);
    CHECK(cudaDeviceSynchronize());
    barrier();
    auto start = now();
    for (int first = 0; first < worlds + half; first += width) {
      if (first) barrier();
      const int last = first + width < worlds + half ? first + width : worlds + half;
      if (mode == "group") CHECK(ncclGroupStart());
      for (int j = first; j < last; ++j) domains[j].launch();
      if (mode == "group") CHECK(ncclGroupEnd());
      for (int j = first; j < last; ++j) CHECK(cudaStreamSynchronize(domains[j].stream));
    }
    snapshot("batch", nullptr, i, start, now());
    for (auto& d : domains) d.verify(i);
  }
  barrier();
  if (calibrate) calibrate(rank, dir.c_str(), 1);
  if (graph) for (auto& d : domains) {
    CHECK(cudaGraphExecDestroy(d.exec));
    CHECK(cudaGraphDestroy(d.graph));
  }
  for (auto it = domains.rbegin(); it != domains.rend(); ++it) {
    CHECK(ncclCommDestroy(it->comm));
    snapshot("destroy", &*it);
  }
  for (auto& d : domains) {
    CHECK(cudaFree(d.src));
    CHECK(cudaFree(d.dst));
    CHECK(cudaStreamDestroy(d.stream));
  }
  if (fclose(output)) fail("output error", __LINE__);
  printf("PASS rank %d\n", rank);
}
