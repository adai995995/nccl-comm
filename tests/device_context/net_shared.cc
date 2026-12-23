// SPDX-License-Identifier: Apache-2.0
// bench DIR RANK NRANKS LOCAL_RANKS WORLD_COMMS HALF OP KIB WARMUP ITERS MASTER_IPV4 PORT [BURST [WIDTH [GRAPH [RAMP]]]]
// OP is allreduce, pair, allgather, reducescatter or mixed. The directory must be new and private.
// KIB is the total gathered or scattered size. Mixed batches are for correctness only.
// One process per GPU. Use a dedicated TCP control port and identical arguments on all ranks.
#include <cuda_runtime.h>
#include <nccl.h>
#include <arpa/inet.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>
#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <string>
#include <vector>

static int rank = -1, world;
[[noreturn]] static void fail(const char* msg, int line) {
  fprintf(stderr, "FAIL rank=%d line=%d %s\n", rank, line, msg);
  _exit(2);
}
#define ENSURE(expr) do { if (!(expr)) fail(#expr, __LINE__); } while (0)
static void check(ncclResult_t s, int line) { if (s != ncclSuccess) fail(ncclGetErrorString(s), line); }
static void check(cudaError_t s, int line) { if (s != cudaSuccess) fail(cudaGetErrorString(s), line); }
#define CHECK(call) check((call), __LINE__)
static int number(const char* arg) {
  char* end;
  long v = strtol(arg, &end, 10);
  ENSURE(*arg && !*end && v >= 0 && v <= 1000000);
  return int(v);
}
static long long nowNs() {
  timespec t;
  ENSURE(clock_gettime(CLOCK_MONOTONIC, &t) == 0);
  return t.tv_sec * 1000000000LL + t.tv_nsec;
}

// One control connection per non-root process. No control messages within a timed batch.
struct Control {
  std::vector<int> fds;
  void open(const char* addr, int port) {
    sockaddr_in sa{};
    sa.sin_family = AF_INET;
    sa.sin_port = htons(port);
    ENSURE(inet_pton(AF_INET, addr, &sa.sin_addr) == 1);
    auto endpoint = reinterpret_cast<sockaddr*>(&sa);
    int one = 1;
    if (rank == 0) {
      int s = socket(AF_INET, SOCK_STREAM, 0);
      ENSURE(s >= 0 && setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one)) == 0);
      ENSURE(bind(s, endpoint, sizeof(sa)) == 0 && listen(s, world) == 0);
      for (int r = 1; r < world; ++r) {
        int fd = accept(s, nullptr, nullptr);
        ENSURE(fd >= 0);
        fds.push_back(fd);
      }
      close(s);
    } else {
      for (;;) {
        int fd = socket(AF_INET, SOCK_STREAM, 0);
        ENSURE(fd >= 0);
        if (connect(fd, endpoint, sizeof(sa)) == 0) { fds.push_back(fd); break; }
        ENSURE(errno == ECONNREFUSED || errno == EINTR);
        close(fd);
        usleep(20000);
      }
    }
    for (int fd : fds) ENSURE(setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one)) == 0);
  }
  void barrier() {
    alarm(240);
    char b = 1;
    if (rank) ENSURE(send(fds[0], &b, 1, MSG_NOSIGNAL) == 1);
    for (int fd : fds) ENSURE(recv(fd, &b, 1, 0) == 1);
    if (!rank) for (int fd : fds) ENSURE(send(fd, &b, 1, MSG_NOSIGNAL) == 1);
  }
  ~Control() { for (int fd : fds) close(fd); }
};

struct Sample {
  double wall = 0, gpu = 0, submit = 0, span = 0, sum = 0;
};
static size_t count, mixedExtra;
enum class Operation { AllReduce, Pair, AllGather, ReduceScatter, Broadcast, Reduce, AllToAll, Gather, Scatter };
static std::vector<size_t> mixedSizes;
static std::vector<float> host;
struct Domain {
  Operation kind;
  bool grouped = false;
  int id, n, member;
  ncclComm_t comm;
  cudaStream_t stream;
  cudaEvent_t start, end;
  float *src, *dst;
  size_t sendCount, recvCount;
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;

  void setup(int index, int size, Operation operation = Operation::AllReduce) {
    id = index + rank / size;
    n = size;
    member = rank % n;
    kind = operation;
    ENSURE(kind != Operation::Pair || n % 2 == 0);
    bool gatherOp = kind == Operation::AllGather || kind == Operation::Gather;
    bool scatterOp = kind == Operation::ReduceScatter || kind == Operation::Scatter;
    ENSURE(!(gatherOp || scatterOp || kind == Operation::AllToAll) || count % n == 0);
    sendCount = gatherOp ? count / n : count;
    recvCount = scatterOp ? count / n : count + mixedExtra;
    CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&end));
    CHECK(cudaMalloc(reinterpret_cast<void**>(&src), sendCount * sizeof(float)));
    CHECK(cudaMalloc(reinterpret_cast<void**>(&dst), recvCount * sizeof(float)));
  }
  Sample init(Control& ctl, const std::string& dir) {
    auto path = dir + "/uid." + std::to_string(id);
    ncclUniqueId uid{};
    if (!member) {
      CHECK(ncclGetUniqueId(&uid));
      std::ofstream out(path, std::ios::binary);
      out.write(reinterpret_cast<const char*>(&uid), sizeof(uid));
      out.close();
      ENSURE(out.good());
    }
    ctl.barrier();
    if (member) {
      while (!std::ifstream(path, std::ios::binary).read(reinterpret_cast<char*>(&uid), sizeof(uid)))
        usleep(10000);
    }
    ctl.barrier();
    const auto t = nowNs();
    CHECK(ncclCommInitRank(&comm, n, uid, member));
    const auto elapsed = nowNs() - t;
    if (!member) ENSURE(unlink(path.c_str()) == 0);
    return {elapsed / 1000.0, 0, 0};
  }
  int root() const { return (id + 1) % n; }
  int peer() const { return (member + n / 2) % n; }
  void capture() {
    CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    enqueue();
    CHECK(cudaStreamEndCapture(stream, &graph));
    CHECK(cudaGraphInstantiateWithFlags(&exec, graph, 0));
  }
  void enqueue() {
    if (exec) CHECK(cudaGraphLaunch(exec, stream));
    else if (kind == Operation::Pair) {
      CHECK(ncclGroupStart());
      CHECK(ncclSend(src, count, ncclFloat, peer(), comm, stream));
      CHECK(ncclRecv(dst, count, ncclFloat, peer(), comm, stream));
      CHECK(ncclGroupEnd());
    } else if (kind == Operation::AllGather) {
      CHECK(ncclAllGather(src, dst, sendCount, ncclFloat, comm, stream));
    } else if (kind == Operation::ReduceScatter) {
      CHECK(ncclReduceScatter(src, dst, recvCount, ncclFloat, ncclSum, comm, stream));
    } else if (kind == Operation::Broadcast) {
      CHECK(ncclBroadcast(src, dst, count, ncclFloat, root(), comm, stream));
    } else if (kind == Operation::Reduce) {
      CHECK(ncclReduce(src, dst, count, ncclFloat, ncclSum, root(), comm, stream));
    } else if (kind == Operation::AllToAll) {
      CHECK(ncclAlltoAll(src, dst, count / n, ncclFloat, comm, stream));
    } else if (kind == Operation::Gather) {
      CHECK(ncclGather(src, dst, sendCount, ncclFloat, root(), comm, stream));
    } else if (kind == Operation::Scatter) {
      CHECK(ncclScatter(src, dst, recvCount, ncclFloat, root(), comm, stream));
    } else {
      // Keep each shorter result intact for verification after the full-size call.
      if (grouped) CHECK(ncclGroupStart());
      size_t offset = count;
      for (size_t len : mixedSizes) {
        CHECK(ncclAllReduce(src, dst + offset, len, ncclFloat, ncclSum, comm, stream));
        offset += len;
      }
      CHECK(ncclAllReduce(src, dst, count, ncclFloat, ncclSum, comm, stream));
      if (grouped) CHECK(ncclGroupEnd());
    }
  }
  int seed(int phase, size_t i) const { return 1 + phase * 8192 + id * 257 + int(i % 251); }
  void prepare(int phase) {
    for (size_t j = 0; j < sendCount; ++j) host[j] = float(seed(phase, j) + member);
    CHECK(cudaMemcpy(src, host.data(), sendCount * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemset(dst, 0, recvCount * sizeof(float)));
    CHECK(cudaDeviceSynchronize());
  }
  void verify(int phase) {
    if ((kind == Operation::Gather || kind == Operation::Reduce) && member != root()) return;
    CHECK(cudaMemcpy(host.data(), dst, recvCount * sizeof(float), cudaMemcpyDeviceToHost));
    size_t start = 0, end = recvCount - mixedExtra, part = 0;
    for (size_t j = 0; j < recvCount; ++j) {
      if (j == end) {
        start = end;
        end += mixedSizes[part++];
      }
      int v = seed(phase, kind == Operation::ReduceScatter ? member * recvCount + j : j - start);
      if (kind == Operation::AllGather || kind == Operation::Gather) v = seed(phase, j % sendCount) + int(j / sendCount);
      else if (kind == Operation::AllToAll) v = seed(phase, member * (count / n) + j % (count / n)) + int(j / (count / n));
      else if (kind == Operation::Scatter) v = seed(phase, member * recvCount + j) + root();
      else if (kind == Operation::Broadcast) v += root();
      else if (kind == Operation::Pair) v += peer();
      else v = v * n + n * (n - 1) / 2;
      if (host[j] != float(v)) {
        fprintf(stderr,"BAD rank=%d comm=%d phase=%d i=%zu got=%g expected=%d\n", rank, id, phase, j, host[j], v);
        _exit(3);
      }
    }
  }
};

// Submit a whole wave before waiting on any stream. Interleave the submissions
// in a burst so one domain cannot get all of its operations enqueued first.
static Sample measure(std::vector<Domain>& domains, int first, int width, int times = 1) {
  auto at = [&](int i) -> Domain& { return domains[(first + i) % domains.size()]; };
  CHECK(cudaEventRecord(at(0).start, at(0).stream));
  const auto t = nowNs();
  for (int j = 0; j < times; ++j) {
    for (int i = 0; i < width; ++i) {
      auto& d = at(i);
      if (!j && i) CHECK(cudaEventRecord(d.start, d.stream));
      d.enqueue();
      if (j == times - 1 && i != width - 1) CHECK(cudaEventRecord(d.end, d.stream));
    }
  }
  const auto submitted = nowNs();
  CHECK(cudaEventRecord(at(width - 1).end, at(width - 1).stream));
  for (int i = 0; i < width; ++i) CHECK(cudaStreamSynchronize(at(i).stream));
  const auto done = nowNs();
  // CUDA event intervals include dispatch and dependency stalls.
  double earliest = 0, latest = 0, longest = 0, sum = 0;
  for (int i = 0; i < width; ++i) {
    float duration, end;
    CHECK(cudaEventElapsedTime(&duration, at(i).start, at(i).end));
    if (i) CHECK(cudaEventElapsedTime(&end, at(0).start, at(i).end));
    else end = duration;
    earliest = std::min(earliest, double(end) - duration);
    latest = std::max(latest, double(end));
    longest = std::max(longest, double(duration));
    sum += duration;
  }
  return {(done - t) / 1000.0, longest * 1000, (submitted - t) / 1000.0,
          (latest - earliest) * 1000, sum * 1000};
}

static long long memoryDelta() {
  size_t avail, total;
  CHECK(cudaMemGetInfo(&avail, &total));
  static const long long baseline = total - avail;
  return static_cast<long long>(total - avail) - baseline;
}
// --protocol-switch DIR RANK NRANKS LOCAL_RANKS WIDTH MASTER_IPV4 PORT GRAPH SMALL_KIB MID_KIB LARGE_KIB
// The topology and tuning determine which protocols these sizes exercise.
static int protocolSwitch(int argc, char** argv) {
  ENSURE(argc == 12);
  const std::string dir = argv[1];
  rank = number(argv[2]);
  world = number(argv[3]);
  const int local = number(argv[4]), width = number(argv[5]);
  const int port = number(argv[7]), graph = number(argv[8]);
  const int small = number(argv[9]), mid = number(argv[10]), large = number(argv[11]);
  ENSURE(local >= 1 && world >= 2 && world <= 64 && rank < world && world % local == 0);
  ENSURE(width >= 1 && width <= 8 && port >= 1 && port <= 65535 && graph <= 1);
  ENSURE(small && small < mid && mid < large && large <= 262144);
  alarm(240);
  Control ctl;
  ctl.open(argv[6], port);
  CHECK(cudaSetDevice(rank % local));
  std::vector<Domain> domains(width);
  std::vector<cudaGraphExec_t> saved(width, nullptr);
  auto elements = [](int kib) { return size_t(kib) * 1024 / sizeof(float); };
  count = elements(large);
  mixedExtra = elements(small) + elements(mid);
  host.resize(count + mixedExtra);
  for (int i = 0; i < width; ++i) {
    domains[i].setup(i, world);
    domains[i].prepare(0);
  }
  FILE* f = fopen((dir + "/rank" + std::to_string(rank) + ".csv").c_str(), "wx");
  ENSURE(f);
  fprintf(f, "rank,stage,width,wall_us,submit_us,bytes_delta\n");
  auto record = [&](const char* stage, int n, Sample s) {
    ENSURE(fprintf(f, "%d,%s,%d,%.3f,%.3f,%lld\n", rank, stage, n, s.wall, s.submit, memoryDelta()) > 0);
    ENSURE(fflush(f) == 0);
  };
  record("baseline", width, {});
  for (auto& d : domains) d.init(ctl, dir);
  record("init", width, {});

  int phase = 0;
  // Seed inputs differently for every wave, Comm, rank and element. No
  // preparatory copies, verification, logging or TCP barriers in timed waves.
  auto wave = [&](const char* label, int kib, bool replay = false, bool mixed = false, int first = 0) {
    ++phase;
    count = elements(kib);
    mixedSizes.clear();
    mixedExtra = 0;
    if (mixed) {
      ENSURE(kib == large && !replay);
      mixedSizes = {elements(small), elements(mid)};
      mixedExtra = elements(small) + elements(mid);
    }
    for (int i = first; i < width; ++i) {
      auto& d = domains[i];
      d.sendCount = count;
      d.recvCount = count + mixedExtra;
      d.exec = replay ? saved[i] : nullptr;
      ENSURE(!replay || (kib == mid && d.exec));
      d.prepare(phase);
    }
    ctl.barrier();
    auto sample = measure(domains, first, width - first);
    record(label, width - first, sample);
    for (int i = first; i < width; ++i) domains[i].verify(phase);
  };

  wave("large_first", large);
  wave("large_second", large);
  wave("small_first", small);
  wave("small_second", small);
  if (graph) {
    count = elements(mid);
    ctl.barrier();
    auto start = nowNs();
    for (int i = 0; i < width; ++i) {
      domains[i].capture(); // No eager medium-sized call before capture.
      saved[i] = domains[i].exec;
    }
    record("mid_capture_instantiate", width, {(nowNs() - start) / 1000.0});
  }
  wave("mid_first", mid, graph);
  wave("mid_second", mid, graph);
  wave("small_again", small);
  wave("mixed_eager", large, false, true);
  for (auto& d : domains) d.grouped = true;
  wave("mixed_group", large, false, true);
  for (auto& d : domains) d.grouped = false;
  wave("mid_again", mid, graph);
  wave("mid_eager", mid);

  ctl.barrier();
  if (graph) {
    for (int i = 0; i < width; ++i) {
      CHECK(cudaGraphExecDestroy(saved[i]));
      CHECK(cudaGraphDestroy(domains[i].graph));
    }
  }
  CHECK(ncclCommDestroy(domains[0].comm));
  record("destroy_first", width - 1, {});
  if (width > 1) {
    wave("survivor_small", small, false, false, 1);
    wave("survivor_mid", mid, false, false, 1);
    wave("survivor_large", large, false, false, 1);
  }
  ctl.barrier();
  for (int i = 1; i < width; ++i) CHECK(ncclCommDestroy(domains[i].comm));
  record("destroy_all", 0, {});
  for (auto& d : domains) {
    CHECK(cudaEventDestroy(d.start));
    CHECK(cudaEventDestroy(d.end));
    CHECK(cudaStreamDestroy(d.stream));
    CHECK(cudaFree(d.src));
    CHECK(cudaFree(d.dst));
  }
  ENSURE(fclose(f) == 0);
  printf("PASS rank %d\n", rank);
  return 0;
}

// --private-switch DIR RANK NRANKS LOCAL_RANKS MASTER_IPV4 PORT [LL128]
// Force the protocol by collective, so the same Ring connectors start on LL
// and request SIMPLE later regardless of machine-specific tuning thresholds.
static int privateSwitch(int argc, char** argv) {
  ENSURE(argc == 7 || argc == 8);
  rank = number(argv[2]);
  world = number(argv[3]);
  const int local = number(argv[4]), port = number(argv[6]);
  const int ll128 = argc == 8 ? number(argv[7]) : 0;
  ENSURE(world >= 2 && world <= 64 && rank < world && local && world % local == 0);
  ENSURE(port && port <= 65535 && ll128 <= 1);
  ENSURE(setenv("NCCL_ALGO", "Ring", 1) == 0);
  ENSURE(setenv("NCCL_PROTO", ll128 ? "AllReduce:LL;AllGather:Simple;ReduceScatter:LL128"
                                    : "AllReduce:LL;AllGather:Simple", 1) == 0);
  ENSURE(setenv("NCCL_GRAPH_REGISTER", "0", 1) == 0);
  alarm(240);
  Control ctl;
  ctl.open(argv[5], port);
  CHECK(cudaSetDevice(rank % local));
  std::vector<Domain> domains(2);
  const size_t large = size_t(4 * 1024 * 1024 / world) * world;
  host.resize(large);
  count = large;
  for (int i = 0; i < 2; ++i) {
    domains[i].setup(i, world);
    domains[i].init(ctl, argv[1]);
  }

  // Comm 0 replays the old LL graph after its eager SIMPLE upgrade.
  // Comm 1 needs SIMPLE for the first time during graph capture.
  cudaGraphExec_t saved[2] = {};
  int phase = 0;
  auto wave = [&](const char* stage, Operation op, int graphDomain, int first = 0) {
    ++phase;
    count = op == Operation::AllReduce ? 1024 : large;
    for (int i = first; i < 2; ++i) {
      Domain& d = domains[i];
      d.kind = op;
      d.sendCount = op == Operation::AllGather ? count / world : count;
      d.recvCount = op == Operation::ReduceScatter ? count / world : count;
      d.exec = i == graphDomain ? saved[i] : nullptr;
      d.prepare(phase);
    }
    ctl.barrier();
    fprintf(stderr, "PRIVATE stage=%s rank=%d\n", stage, rank);
    if (graphDomain >= 0 && !saved[graphDomain]) {
      domains[graphDomain].capture();
      saved[graphDomain] = domains[graphDomain].exec;
    }
    measure(domains, first, 2 - first);
    for (int i = first; i < 2; ++i) domains[i].verify(phase);
  };
  auto close = [&](int i) {
    ctl.barrier();
    Domain& d = domains[i];
    CHECK(cudaGraphExecDestroy(saved[i]));
    CHECK(cudaGraphDestroy(d.graph));
    CHECK(ncclCommDestroy(d.comm));
    CHECK(cudaEventDestroy(d.start));
    CHECK(cudaEventDestroy(d.end));
    CHECK(cudaStreamDestroy(d.stream));
    CHECK(cudaFree(d.src));
    CHECK(cudaFree(d.dst));
  };
  wave("ll_first", Operation::AllReduce, -1);
  wave("ll_capture", Operation::AllReduce, 0);
  wave("simple_first", Operation::AllGather, 1);
  wave("simple_repeat", Operation::AllGather, 1);
  if (ll128) wave("ll128", Operation::ReduceScatter, -1);
  wave("ll_replay", Operation::AllReduce, 0);
  wave("simple_eager", Operation::AllGather, -1);
  close(0);
  wave("simple_survivor", Operation::AllGather, 1, 1);
  close(1);
  printf("PASS rank %d\n", rank);
  return 0;
}

// --transport-switch DIR RANK NRANKS LOCAL_RANKS MASTER_IPV4 PORT GRAPH KIB [REDUCE_GROUP]
// Select different transports by function using NCCL_ALGO. A stable
// communicator keeps the context alive while the first exporter goes away.
static int transportSwitch(int argc, char** argv) {
  ENSURE(argc == 9 || argc == 10);
  std::string dir = argv[1];
  rank = number(argv[2]);
  world = number(argv[3]);
  const int local = number(argv[4]), port = number(argv[6]), graph = number(argv[7]), kib = number(argv[8]);
  ENSURE(world >= 2 && world <= 64 && local > 0 && world % local == 0 && rank < world);
  ENSURE(port >= 1 && port <= 65535 && graph <= 1 && kib > 0 && kib <= 262144);
  alarm(240);
  Control ctl;
  ctl.open(argv[5], port);
  CHECK(cudaSetDevice(rank % local));
  const int subgroup = argc == 10 ? number(argv[9]) : world;
  ENSURE(subgroup >= 2 && world % subgroup == 0);
  count = size_t(kib) * 1024 / sizeof(float);
  ENSURE(count % world == 0);
  host.resize(count);
  std::vector<Domain> domains(3);
  for (int i = 0; i < 3; ++i) {
    domains[i].setup(i * world, i == 1 ? world : subgroup, i == 1 ? Operation::AllGather : Operation::AllReduce);
    domains[i].prepare(0);
  }
  FILE* f = fopen((dir + "/rank" + std::to_string(rank) + ".csv").c_str(), "wx");
  ENSURE(f);
  fprintf(f, "rank,stage,width,wall_us,submit_us,bytes_delta\n");
  auto record = [&](const char* name, Sample sample) {
    fprintf(f, "%d,%s,1,%.3f,%.3f,%lld\n", rank, name, sample.wall, sample.submit, memoryDelta());
    ENSURE(fflush(f) == 0);
  };
  record("baseline", {});
  for (auto& d : domains) d.init(ctl, dir);
  record("init", {});
  int phase = 0;
  auto wave = [&](int i, const char* name) {
    auto& d = domains[i];
    d.prepare(++phase);
    ctl.barrier();
    if (graph && !d.exec) d.capture();
    auto sample = measure(domains, i, 1);
    d.verify(phase);
    record(name, sample);
  };
  auto close = [&](int i) {
    ctl.barrier();
    auto& d = domains[i];
    if (d.exec) CHECK(cudaGraphExecDestroy(d.exec));
    if (d.graph) CHECK(cudaGraphDestroy(d.graph));
    CHECK(ncclCommDestroy(d.comm));
    ctl.barrier();
  };
  wave(0, "first_reduce");
  close(0);
  wave(1, "gather_after_destroy");
  wave(2, "second_reduce");
  wave(1, "gather_while_pinned");
  wave(2, "reduce_again");
  close(2);
  wave(1, "gather_survivor");
  close(1);
  record("destroy_all", {});
  for (auto& d : domains) {
    CHECK(cudaEventDestroy(d.start));
    CHECK(cudaEventDestroy(d.end));
    CHECK(cudaStreamDestroy(d.stream));
    CHECK(cudaFree(d.src));
    CHECK(cudaFree(d.dst));
  }
  ENSURE(fclose(f) == 0);
  printf("PASS rank %d\n", rank);
  return 0;
}

int main(int argc, char** argv) {
  if (argc > 1 && strcmp(argv[1], "--private-switch") == 0) return privateSwitch(argc - 1, argv + 1);
  if (argc > 1 && strcmp(argv[1], "--transport-switch") == 0) return transportSwitch(argc - 1, argv + 1);
  if (argc > 1 && strcmp(argv[1], "--protocol-switch") == 0) return protocolSwitch(argc - 1, argv + 1);
  ENSURE(argc >= 13 && argc <= 17);
  const std::string dir = argv[1], op = argv[7];
  rank = number(argv[2]);
  world = number(argv[3]);
  const int local = number(argv[4]), full = number(argv[5]), half = number(argv[6]), kib = number(argv[8]);
  const int warm = number(argv[9]), iters = number(argv[10]), port = number(argv[12]);
  const int burst = argc >= 14 ? number(argv[13]) : 64;
  int width = argc >= 15 ? number(argv[14]) : 1;
  const int graph = argc >= 16 ? number(argv[15]) : 0;
  const int ramp = argc >= 17 ? number(argv[16]) : 0;
  ENSURE(ramp <= 1);
  ENSURE(width >= 1 && width <= full + half && graph <= 1);
  ENSURE(world >= 2 && world <= 64 && rank < world && local && world % local == 0 && full && full <= 64);
  ENSURE(half <= 1 && (!half || (world >= 4 && world % 2 == 0)) && iters >= full + half);
  Operation opKind = Operation::AllReduce;
  if (op == "pair") opKind = Operation::Pair;
  else if (op == "allgather") opKind = Operation::AllGather;
  else if (op == "reducescatter") opKind = Operation::ReduceScatter;
  else if (op == "broadcast") opKind = Operation::Broadcast;
  else if (op == "reduce") opKind = Operation::Reduce;
  else if (op == "alltoall") opKind = Operation::AllToAll;
  else if (op == "gather") opKind = Operation::Gather;
  else if (op == "scatter") opKind = Operation::Scatter;
  else ENSURE(op == "allreduce" || op == "mixed");
  ENSURE(kib && kib <= 262144 && port && port <= 65535);
  count = size_t(kib) * 1024 / sizeof(float);
  if (op == "mixed") {
    for (int size : {4, 1024, 128}) {
      if (size >= kib) continue;
      mixedSizes.push_back(size_t(size) * 1024 / sizeof(float));
      mixedExtra += mixedSizes.back();
    }
  }
  const int n = full + half;
  alarm(240);
  Control ctl;
  ctl.open(argv[11], port);
  int devices;
  CHECK(cudaGetDeviceCount(&devices));
  const int dev = devices == 1 ? 0 : rank % local;
  CHECK(cudaSetDevice(dev));
  std::vector<Domain> domains(n);
  host.resize(count + mixedExtra);
  for (int i = 0; i < n; ++i) {
    domains[i].setup(i, i < full ? world : world/2, opKind);
    domains[i].prepare(0);
  }
  FILE* f = fopen((dir + "/rank" + std::to_string(rank) + ".csv").c_str(), "wx");
  ENSURE(f);
  fprintf(f, "rank,device,op,kib,stage,comm,nranks,iteration,wall_us,gpu_us,bytes_delta,submit_us,width,graph,event_span_us,event_sum_us\n");
  auto save = [&](const char* stage, int i, int it, Sample s, long long mem) {
    const bool survivor = std::strcmp(stage, "survivor") == 0;
    ENSURE(fprintf(f, "%d,%d,%s,%d,%s,%d,%d,%d,%.3f,%.3f,%lld,%.3f,%d,%d,%.3f,%.3f\n",rank,dev,op.c_str(),kib,stage,
                   i < 0 ? -1 : domains[i].id,i < 0 ? world : domains[i].n,it,s.wall,s.gpu,mem,s.submit,
                   survivor ? 1 : width, survivor ? 0 : graph, s.span, s.sum) > 0);
  };
  save("ready",-1,0,{},memoryDelta());
  for (int i = 0; i < n; ++i) {
    auto s = domains[i].init(ctl,dir);
    save("init",i,0,s,memoryDelta());
  }
  for (int i = 0; i < n; ++i) {
    ctl.barrier();
    auto s = measure(domains, i, 1);
    save("first",i,0,s,memoryDelta());
    domains[i].verify(0);
  }
  if (graph) {
    ctl.barrier();
    for (auto& d : domains) d.capture();
    save("capture",-1,0,{},memoryDelta());
  }
  auto wave = [&](int i, int times, int phase, const char* stage) {
    for (int j = 0; j < width; ++j) domains[(i + j) % n].prepare(phase);
    ctl.barrier();
    auto s = measure(domains, i, width, times);
    save(stage,i,times,s,memoryDelta());
    for (int j = 0; j < width; ++j) domains[(i + j) % n].verify(phase);
  };
  if (ramp) {
    // Observe growth, then reuse at lower concurrency with all domains live.
    const int limit = width;
    for (int j = 1; j < 2 * limit; ++j) {
      width = j <= limit ? j : 2 * limit - j;
      wave(0, 1, 3, "ramp_first");
      if (burst) wave(0, burst, 2, "ramp_burst");
    }
    width = limit;
  } else if (argc >= 15) {
    for (int i = 0; i < n; i += width) wave(i, 1, 3, "first_batch");
  }
  std::vector<Sample> samples(iters);
  ctl.barrier();
  auto t = nowNs();
  for (int i = 0; i < warm; ++i) measure(domains, i * width % n, width);
  save("warm",-1,warm,{(nowNs()-t)/1000.0,0,0},memoryDelta());
  for (auto& d : domains) d.prepare(1);
  ctl.barrier();
  const bool trace = std::getenv("NCCL_DEVICE_POOL_TRACE") != nullptr;
  if (trace) { fflush(stdout); fprintf(stderr, "POOL_STEADY begin\n"); }
  t = nowNs();
  for (int i = 0; i < iters; ++i) samples[i] = measure(domains, i * width % n, width);
  const double elapsed = (nowNs()-t)/1000.0;
  if (trace) { fflush(stdout); fprintf(stderr, "POOL_STEADY end\n"); }
  long long mem = memoryDelta();
  for (auto& d : domains) d.verify(1);
  for (int i = 0; i < iters; ++i) save("steady",i * width % n,i,samples[i],mem);
  save("total",-1,iters,{elapsed,0,0},mem);
  if (burst) {
    for (int i = 0; i < n; i += width) wave(i, burst, 2, "burst");
  }
  if (graph) {
    for (auto& d : domains) {
      CHECK(cudaGraphExecDestroy(d.exec));
      CHECK(cudaGraphDestroy(d.graph));
      d.exec = nullptr;
    }
  }
  ctl.barrier();
  for (int j = 0; j < n; ++j) {
    const int i = ramp ? j : n - 1 - j;
    auto& d = domains[i];
    const auto t0 = nowNs();
    CHECK(ncclCommDestroy(d.comm));
    const auto dt = nowNs()-t0;
    save("destroy",i,0,{dt/1000.0,0,0},memoryDelta());
    if (ramp && i + 1 < n) {
      // Closing the creator of a global MR must not invalidate a survivor.
      domains[n - 1].prepare(3);
      ctl.barrier();
      auto sample = measure(domains, n - 1, 1);
      domains[n - 1].verify(3);
      save("survivor",n - 1,i,sample,memoryDelta());
    }
  }
  for (auto& d : domains) {
    CHECK(cudaEventDestroy(d.start));
    CHECK(cudaEventDestroy(d.end));
    CHECK(cudaStreamDestroy(d.stream));
    CHECK(cudaFree(d.src));
    CHECK(cudaFree(d.dst));
  }
  ENSURE(fclose(f) == 0);
  printf("PASS rank %d\n", rank);
}
