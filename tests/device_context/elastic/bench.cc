// SPDX-License-Identifier: Apache-2.0
// Permuted two-node AllReduce. See README.md for timing and overlap semantics.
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
#include <unistd.h>

using Clock = std::chrono::steady_clock;
using Micros = std::chrono::microseconds;
static std::string dir;
static int rank = -1, nranks;
static int width;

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
  if (end == text || *end || n < 0 || n > 262144) fail("invalid numeric argument", __LINE__);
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
  auto deadline = Clock::now() + std::chrono::seconds(210);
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
    target = nowUs() + 35000;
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

static int local, groups, shift;
static size_t capacity;
static std::vector<float> host;
static FILE* output;
static long long baseline;

static long long monoNs() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
}
static long long memory() {
  CHECK(cudaDeviceSynchronize());
  size_t avail, total;
  CHECK(cudaMemGetInfo(&avail, &total));
  return static_cast<long long>(total - avail) - baseline;
}
static void row(const char* mode, size_t bytes, const char* stage, int active, const char* kind,
                int round, int id, double us, double submit, long long used = 0, long long late = 0,
                long long start = 0, long long end = 0) {
  fprintf(output, "%d,%s,%zu,%s,%d,%s,%d,%d,%.3f,%.3f,%lld,%lld,%lld,%lld\n",
          rank,mode,bytes,stage,active,kind,round,id,us,submit,used,late,start,end);
}

struct Group {
  int id, member, pair, sum;
  ncclComm_t comm;
  cudaStream_t stream;
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  float *src, *dst;

  void setup(int index) {
    id = index;
    // Keep a rank's logical position fixed. Rotate remote membership by
    // whole subgroups, preserving the local endpoints and the remote lane.
    int node = rank/local, sets = local/width;
    member = node*width + rank%width;
    pair = (rank%local/width + sets - node*((id*shift)%sets))%sets;
    int first = pair*width, second = local + ((pair+id*shift)%sets)*width;
    sum = width*(first+second+width-1);
    CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CHECK(cudaMalloc(reinterpret_cast<void**>(&src), capacity));
    CHECK(cudaMalloc(reinterpret_cast<void**>(&dst), capacity));
  }
  void init() {
    ncclUniqueId uid{};
    std::string path = dir+"/uid."+std::to_string(id)+"."+std::to_string(pair);
    if (member == 0) {
      CHECK(ncclGetUniqueId(&uid));
      publish(path, uid);
    } else receive(path, uid);
    auto late = alignRanks();
    auto t = Clock::now();
    CHECK(ncclCommInitRank(&comm, 2*width, uid, member));
    const double apiUs = elapsed(t);
    CHECK(cudaDeviceSynchronize());
    const double readyUs = elapsed(t);
    row("all",0,"init",id+1,"init",0,id,readyUs,apiUs,memory(),late);
  }
  void launch(size_t bytes) {
    if (exec) CHECK(cudaGraphLaunch(exec,stream));
    else CHECK(ncclAllReduce(src,dst,bytes/sizeof(float),ncclFloat,ncclSum,comm,stream));
  }
  void capture(size_t bytes) {
    CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));
    launch(bytes);
    CHECK(cudaStreamEndCapture(stream,&graph));
    CHECK(cudaGraphInstantiateWithFlags(&exec,graph,0));
  }
  void release() {
    if (exec) {
      CHECK(cudaGraphExecDestroy(exec));
      CHECK(cudaGraphDestroy(graph));
      exec = nullptr;
      graph = nullptr;
    }
  }
  int seed(size_t i, int phase) const {
    return 1 + int(i%127) + int(i/127%61)*3 + (phase%4096)*37 + id*257;
  }
  void input(size_t bytes, int phase) {
    for (size_t i=0; i<bytes/sizeof(float); ++i)
      host[i] = float((id%2 ? -1 : 1)*(seed(i,phase)+rank*11));
    CHECK(cudaMemcpy(src,host.data(),bytes,cudaMemcpyHostToDevice));
    CHECK(cudaMemset(dst,0,bytes));
  }
  void verify(size_t bytes, int phase) const {
    CHECK(cudaMemcpy(host.data(),dst,bytes,cudaMemcpyDeviceToHost));
    for (size_t i=0; i<bytes/sizeof(float); ++i) {
      float expected = float((id%2 ? -1 : 1)*(seed(i,phase)*2*width+sum*11));
      if (host[i] != expected) {
        fprintf(stderr,"BAD rank=%d group=%d phase=%d i=%zu got=%g expected=%g\n",
                rank,id,phase,i,host[i],expected);
        _exit(3);
      }
    }
  }
};

struct Sample { cudaEvent_t begin, end; double submit; };
struct Stage { std::string name; int active; bool serial, grouped; };
static std::vector<Sample> events;
static std::vector<Group> domain;
static int phase;

static long long prepare(size_t bytes, int count) {
  ++phase;
  for (int g=0; g<count; ++g) domain[g].input(bytes,phase);
  CHECK(cudaDeviceSynchronize());
  return alignRanks();
}
static void verify(size_t bytes, int count) {
  for (int g=0; g<count; ++g) domain[g].verify(bytes,phase);
}

// Exactly one batch is in flight at a time. For 'alt' and 'back' we also
// drain each stream before advancing to the next domain. A group submit is a
// single host call sequence, so do not ascribe its cost to any one member.
static double batch(size_t bytes, const Stage& stage, Sample* samples) {
  auto stamp = Clock::now();
  if (stage.grouped) {
    if (samples) for (int g=0; g<stage.active; ++g)
      CHECK(cudaEventRecord(samples[g].begin,domain[g].stream));
    stamp = Clock::now();
    CHECK(ncclGroupStart());
  }
  double submits = 0;
  for (int g=0; g<stage.active; ++g) {
    auto& a = domain[g];
    if (samples && !stage.grouped) CHECK(cudaEventRecord(samples[g].begin,a.stream));
    auto t = Clock::now();
    a.launch(bytes);
    if (!stage.grouped) {
      double submit = elapsed(t);
      submits += submit;
      if (samples) {
        samples[g].submit = submit;
        CHECK(cudaEventRecord(samples[g].end,a.stream));
      }
      if (stage.serial) CHECK(cudaStreamSynchronize(a.stream));
    }
  }
  if (stage.grouped) {
    CHECK(ncclGroupEnd());
    submits = elapsed(stamp);
    if (samples) for (int g=0; g<stage.active; ++g) {
      samples[g].submit = -1;
      CHECK(cudaEventRecord(samples[g].end,domain[g].stream));
    }
  }
  if (!stage.serial) for (int g=0; g<stage.active; ++g)
    CHECK(cudaStreamSynchronize(domain[g].stream));
  return submits;
}

static void measure(size_t bytes, const char* mode, const Stage& stage, int warm, int iters, int checks) {
  int count = stage.active;
  const char* name = stage.name.c_str();
  auto late = prepare(bytes,count);
  auto t = Clock::now();
  double firstSubmit = 0;
  double firstWall[16], firstCpu[16];
  if (stage.serial) {
    for (int g=0; g<count; ++g) {
      auto start = Clock::now();
      domain[g].launch(bytes);
      firstCpu[g] = elapsed(start);
      CHECK(cudaStreamSynchronize(domain[g].stream));
      firstWall[g] = elapsed(start);
      firstSubmit += firstCpu[g];
    }
  } else firstSubmit = batch(bytes,stage,nullptr);
  double first = elapsed(t);
  if (stage.serial) for (int g=0; g<count; ++g)
    row(mode,bytes,name,count,"first_one",0,g,firstWall[g],firstCpu[g]);
  row(mode,bytes,name,count,"first",0,-1,first,firstSubmit,memory(),late);
  verify(bytes,count);
  for (int i=1; i<checks; ++i) {
    prepare(bytes,count);
    batch(bytes,stage,nullptr);
    verify(bytes,count);
  }
  prepare(bytes,count);
  for (int i=0; i<warm; ++i) batch(bytes,stage,nullptr);
  verify(bytes,count);
  row(mode,bytes,name,count,"warm",warm,-1,0,0,memory());
  std::vector<double> wall(iters), submit(iters);
  late = prepare(bytes,count);
  auto start = monoNs();
  for (int i=0; i<iters; ++i) {
    t = Clock::now();
    submit[i] = batch(bytes,stage,events.data()+i*count);
    wall[i] = elapsed(t);
  }
  auto end = monoNs();
  verify(bytes,count);
  row(mode,bytes,name,count,"timing",iters,-1,(end-start)/1000.,0,memory(),late,start,end);
  for (int i=0; i<iters; ++i) {
    row(mode,bytes,name,count,"batch",i,-1,wall[i],submit[i]);
    for (int g=0; g<count; ++g) {
      auto& s = events[i*count+g];
      float ms;
      CHECK(cudaEventElapsedTime(&ms,s.begin,s.end));
      row(mode,bytes,name,count,"stream",i,g,1000.*ms,s.submit);
    }
  }
  fflush(output);
  // No event records during the bandwidth run. Preserve the same drain policy.
  int bw = std::min(iters,256);
  late = prepare(bytes,count);
  t = Clock::now();
  for (int i=0; i<bw; ++i) batch(bytes,stage,nullptr);
  double us = elapsed(t);
  verify(bytes,count);
  row(mode,bytes,name,count,"bw",bw,-1,us,0,memory(),late);
  fflush(output);
}

int main(int argc, char** argv) {
  if (argc < 12) fail("DIR RANK LOCAL WIDTH GROUPS SHIFT WARM ITERS CHECKS MODE KiB ...",__LINE__);
  dir = argv[1];
  rank = number(argv[2]); local = number(argv[3]); width = number(argv[4]);
  groups = number(argv[5]); shift = number(argv[6]); nranks = local*2;
  int warm = number(argv[7]), iters = number(argv[8]), checks = number(argv[9]);
  std::string modes = argv[10];
  if (local < 1 || local > 8 || rank >= nranks || !width || local%width || !groups || groups > 16 ||
      shift >= local/width || !warm || !iters || iters > 8192 || !checks || checks > 64 ||
      (modes != "eager" && modes != "graph" && modes != "both")) fail("invalid arguments",__LINE__);
  std::vector<size_t> sizes;
  for (int i=11; i<argc; ++i) {
    size_t n = size_t(number(argv[i]))<<10;
    if (!n || std::find(sizes.begin(),sizes.end(),n) != sizes.end()) fail("invalid size",__LINE__);
    sizes.push_back(n);
    capacity = std::max(capacity,n);
  }
  std::vector<Stage> stages;
  std::string todo = getenv("PHASES") ? getenv("PHASES") : "alt,group,burst,back";
  while (!todo.empty()) {
    auto comma = todo.find(',');
    std::string name = todo.substr(0,comma);
    size_t suffix = name.find_first_of("0123456789");
    std::string kind = name.substr(0,suffix);
    int n = suffix == std::string::npos ? groups : number(name.c_str()+suffix);
    bool serial = kind == "alt" || kind == "back";
    if (n < 1 || n > groups || (!serial && kind != "group" && kind != "burst"))
      fail("invalid PHASES",__LINE__);
    stages.push_back({name,n,serial,kind=="group"});
    if (comma == std::string::npos) break;
    todo.erase(0,comma+1);
  }
  if (stages.empty()) fail("no stages",__LINE__);
  alarm(240);
  output = fopen((dir+"/rank"+std::to_string(rank)+".csv").c_str(),"wx");
  if (!output) fail("cannot create output file",__LINE__);
  fprintf(output,"rank,mode,bytes,stage,active,kind,round,group,us,submit_us,bytes_delta,late_us,start_ns,end_ns\n");
  CHECK(cudaSetDevice(rank%local));
  host.resize(capacity/sizeof(float));
  domain.resize(groups);
  for (int g=0; g<groups; ++g) domain[g].setup(g);
  events.resize(groups*iters);
  for (auto& s:events) {
    CHECK(cudaEventCreate(&s.begin));
    CHECK(cudaEventCreate(&s.end));
  }
  baseline = memory();
  for (auto& a:domain) a.init();
  for (int graph=0; graph<2; ++graph) {
    if ((graph && modes=="eager") || (!graph && modes=="graph")) continue;
    const char* mode = graph ? "graph" : "eager";
    for (size_t bytes:sizes) {
      if (graph) {
        // Prime all connectors serially before capture when running only graphs.
        if (modes=="graph") {
          prepare(bytes,groups);
          batch(bytes,{"prime",groups,true,false},nullptr);
          verify(bytes,groups);
        }
        for (auto& a:domain) a.capture(bytes);
        row(mode,bytes,"capture",groups,"capture",0,-1,0,0,memory());
      }
      for (auto& s:stages) {
        // Separate graph executions have no common host ncclGroupEnd.
        if (graph && s.grouped) continue;
        measure(bytes,mode,s,warm,iters,checks);
      }
      if (graph) for (auto& a:domain) a.release();
    }
  }
  alignRanks();
  for (auto& a:domain) CHECK(ncclCommDestroy(a.comm));
  row("all",0,"destroy",0,"destroy",0,-1,0,0,memory());
  if (ferror(output) || fclose(output)) fail("output error",__LINE__);
  for (auto& s:events) {
    CHECK(cudaEventDestroy(s.begin));
    CHECK(cudaEventDestroy(s.end));
  }
  for (auto& a:domain) {
    CHECK(cudaFree(a.src));
    CHECK(cudaFree(a.dst));
    CHECK(cudaStreamDestroy(a.stream));
  }
  printf("PASS rank %d\n",rank);
}
