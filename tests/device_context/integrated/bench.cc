// SPDX-License-Identifier: Apache-2.0
// Derived from tests/device_context/p2p_protocol.cc. Permuted inter-node pairs, one process per GPU.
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

static int setting(const char* key, int fallback) {
  const char* value = std::getenv(key);
  return value ? number(value) : fallback;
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

static size_t capacity;
static std::vector<float> host;
static int local, ngroups;
static int shift;
static bool grouped, syncEach;

struct Group {
  cudaStream_t stream;
  ncclComm_t comm = nullptr;
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  float *send = nullptr, *recv = nullptr;
  int id = 0, size = 0, member = -1, sum = 0;

  int peer = -1, pairId = -1;

  // Each GPU belongs to both groups. Across two nodes with L GPUs each,
  // A pairs i with L+i, B pairs i with L+(i+shift)%L. The node-0 GPU
  // identifies a pair and publishes one unique id per pair per group.
  void setup(int index) {
    id = index;
    CHECK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    size = width*2;
    int node=rank/local, sets=local/width, i=rank%width;
    member=node*width+i;
    pairId=(rank%local/width+sets-node*((id*shift)%sets))%sets;
    int first=pairId*width, other=local+((pairId+id*shift)%sets)*width;
    peer=(node ? first : other)+i;
    sum=width*(first+other+width-1);
    size_t bytes=capacity*(grouped?2:1);
    CHECK(cudaMalloc(reinterpret_cast<void**>(&send), bytes));
    CHECK(cudaMalloc(reinterpret_cast<void**>(&recv), bytes));
    printf("METRIC {\"kind\":\"member\",\"rank\":%d,\"comm\":%d,\"member\":%d,\"size\":%d,\"peer\":%d}\n",
           rank,id,member,size,peer);
  }

  void init(bool rebuilt=false) {
    ncclUniqueId uid{};
    if (member>=0) {
      auto path=dir+"/id"+std::to_string(id)+"."+std::to_string(pairId)+(rebuilt?".rebuilt":"");
      if (member==0) {
        CHECK(ncclGetUniqueId(&uid));
        publish(path,uid);
      } else receive(path,uid);
    }
    auto late=alignRanks();
    auto t=Clock::now();
    if (member>=0) CHECK(ncclCommInitRank(&comm,size,uid,member));
    CHECK(cudaDeviceSynchronize());
    snapshot(rebuilt?"reinit":"init",id,0,elapsed(t),0,late);
  }
  static size_t length(size_t bytes,int j) {
    return j ? std::min(bytes/4,size_t(1)<<20) : bytes;
  }
  void reduce(size_t bytes) {
    if (grouped) CHECK(ncclGroupStart());
    for (int j=0;j<=int(grouped);++j) {
      const auto off=j*capacity/sizeof(float);
      CHECK(ncclAllReduce(send+off,recv+off,length(bytes,j)/sizeof(float),ncclFloat,ncclSum,comm,stream));
    }
    if (grouped) CHECK(ncclGroupEnd());
  }
  void launch(size_t bytes) {
    if (!comm) return;
    if (exec) CHECK(cudaGraphLaunch(exec,stream));
    else reduce(bytes);
  }
  void capture(size_t bytes) {
    auto late=alignRanks();
    auto t=Clock::now();
    if (comm) {
      CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));
      reduce(bytes);
      CHECK(cudaStreamEndCapture(stream,&graph));
      CHECK(cudaGraphInstantiateWithFlags(&exec,graph,0));
    }
    snapshot("capture",id,bytes,elapsed(t),0,late);
  }
  void releaseGraph() {
    if (!exec) return;
    CHECK(cudaGraphExecDestroy(exec));
    CHECK(cudaGraphDestroy(graph));
    graph=nullptr;
    exec=nullptr;
  }
  int globalRank(int m) const {
    int sets=local/width;
    return m<width ? pairId*width+m : local+((pairId+id*shift)%sets)*width+(m-width);
  }
  float seed(size_t i, int phase, int sub) const {
    return float((i%127)+((i/127)%61)*3+phase*37+sub*173+id*257+1);
  }
  void input(size_t bytes,int phase) {
    if (!comm) return;
    for (int j=0;j<=int(grouped);++j) {
      auto n=length(bytes,j),off=j*capacity/sizeof(float);
      for (size_t i=0;i<n/sizeof(float);++i) host[i]=(id?-1:1)*(seed(i,phase,j)+rank*11);
      CHECK(cudaMemcpy(send+off,host.data(),n,cudaMemcpyHostToDevice));
      CHECK(cudaMemset(recv+off,0,n));
    }
  }
  void verify(size_t bytes,int phase) const {
    if (!comm) return;
    for (int j=0;j<=int(grouped);++j) {
      auto n=length(bytes,j),off=j*capacity/sizeof(float);
      CHECK(cudaMemcpy(host.data(),recv+off,n,cudaMemcpyDeviceToHost));
      for (size_t i=0;i<n/sizeof(float);++i) {
        float expected=(id?-1:1)*(seed(i,phase,j)*size+11*sum);
        if (host[i]!=expected) {
          fprintf(stderr,"BAD rank=%d comm=%d phase=%d work=%d i=%zu got=%g expected=%g\n",
                  rank,id,phase,j,i,host[i],expected);
          _exit(3);
        }
      }
    }
  }
  void destroy() {
    if (comm) CHECK(ncclCommDestroy(comm));
    comm=nullptr;
  }
};

struct Sample { cudaEvent_t begin,end; double cpu; };
static std::vector<Sample> events;
static std::vector<Group> groups;
static int phase=0;

static long long input(size_t bytes) {
  ++phase;
  for (auto& g:groups) g.input(bytes,phase);
  CHECK(cudaDeviceSynchronize());
  return alignRanks();
}
static void verify(size_t bytes) {
  for (auto& g:groups) CHECK(cudaStreamSynchronize(g.stream));
  for (auto& g:groups) g.verify(bytes,phase);
}
static void burst(size_t bytes,int rounds) {
  for (int i=0;i<rounds;++i)
    for (auto& g:groups) {
      g.launch(bytes);
      if (syncEach && g.comm) CHECK(cudaStreamSynchronize(g.stream));
    }
  for (auto& g:groups) CHECK(cudaStreamSynchronize(g.stream));
}

static void measure(size_t bytes,bool replay,int warm,int iters,int checks) {
  const char* mode=replay?"graph":"eager";
  if (replay) for (auto& g:groups) g.capture(bytes);
  for (auto& g:groups) {
    g.input(bytes,++phase);
    CHECK(cudaDeviceSynchronize());
    auto late=alignRanks();
    auto t=Clock::now();
    g.launch(bytes);
    double submit=elapsed(t);
    CHECK(cudaStreamSynchronize(g.stream));
    snapshot(replay?"first_graph":"first_eager",g.id,bytes,elapsed(t),submit,late);
    g.verify(bytes,phase);
  }
  // Each validation round writes new inputs and checks every element after
  // consecutive A/B launches, including every replay of a captured pair.
  for (int i=0;i<checks;++i) {
    input(bytes);
    burst(bytes,1);
    verify(bytes);
  }
  input(bytes);
  burst(bytes,warm);
  verify(bytes);
  auto late=input(bytes);
  for (int i=0;i<iters;++i) {
    for (auto& g:groups) {
      if (!g.comm) continue;
      auto& s=events[i*ngroups+g.id];
      CHECK(cudaEventRecord(s.begin,g.stream));
      auto t=Clock::now();
      g.launch(bytes);
      s.cpu=elapsed(t);
      CHECK(cudaEventRecord(s.end,g.stream));
      if (syncEach) CHECK(cudaStreamSynchronize(g.stream));
    }
  }
  verify(bytes);
  int bw=std::min(256,iters);
  auto bwLate=input(bytes);
  auto t=Clock::now();
  burst(bytes,bw);
  double us=elapsed(t);
  verify(bytes);
  snapshot(mode,-1,bytes);
  printf("METRIC {\"kind\":\"batch\",\"rank\":%d,\"mode\":\"%s\",\"bytes\":%zu,\"bw_rounds\":%d,"
         "\"bw_us\":%.3f,\"late_us\":%lld,\"bw_late_us\":%lld}\n",rank,mode,bytes,bw,us,late,bwLate);
  for (auto& g:groups) {
    if (!g.comm) continue;
    for (int cpu=0;cpu<2;++cpu) {
      printf("METRIC {\"kind\":\"%s\",\"rank\":%d,\"mode\":\"%s\",\"bytes\":%zu,\"comm\":%d,\"us\":[",
             cpu?"cpu":"gpu",rank,mode,bytes,g.id);
      for (int i=0;i<iters;++i) {
        auto& s=events[i*ngroups+g.id];
        float ms=0;
        if (!cpu) CHECK(cudaEventElapsedTime(&ms,s.begin,s.end));
        printf("%s%.3f",i?",":"",cpu?s.cpu:1000.0*ms);
      }
      puts("]}");
    }
  }
  if (replay) for (auto& g:groups) g.releaseGraph();
  fflush(stdout);
}

// Additional correctness and life-cycle phases run outside the timing sample.
// Keep the old graph executable live while a different domain is destroyed,
// re-created, and used by new native operations. Inputs change at every check.
static void mixedCheck(int ops) {
  const size_t small=std::min<size_t>(capacity,4096);
  input(small);
  CHECK(ncclGroupStart());
  for (auto& g:groups) g.reduce(small);
  CHECK(ncclGroupEnd());
  verify(small);
  snapshot("mixed_group",-1,small);

  // Compact each message to a whole number of members for AG/RS.
  const size_t count=std::min<size_t>(capacity,8u<<20)/sizeof(float);
  const int size=2*width;
  const size_t block=count/size;
  const size_t full=block*size;
  const char* names[]={"broadcast","reduce","allgather","reducescatter","sendrecv"};
  const int operations=ops==1?5:(ops==2?4:0);
  for (int op=0;op<operations;++op) {
    input(full*sizeof(float));
    CHECK(ncclGroupStart());
    for (auto& g:groups) {
      switch (op) {
      case 0:
        CHECK(ncclBroadcast(g.send,g.recv,full,ncclFloat,g.size-1,g.comm,g.stream));
        break;
      case 1:
        CHECK(ncclReduce(g.send,g.recv,full,ncclFloat,ncclSum,0,g.comm,g.stream));
        break;
      case 2:
        CHECK(ncclAllGather(g.send,g.recv,block,ncclFloat,g.comm,g.stream));
        break;
      case 3:
        CHECK(ncclReduceScatter(g.send,g.recv,block,ncclFloat,ncclSum,g.comm,g.stream));
        break;
      case 4: {
        const int peer=(g.member+width)%size;
        CHECK(ncclSend(g.send,full,ncclFloat,peer,g.comm,g.stream));
        CHECK(ncclRecv(g.recv,full,ncclFloat,peer,g.comm,g.stream));
        break;
      }
      }
    }
    CHECK(ncclGroupEnd());
    CHECK(cudaDeviceSynchronize());
    const size_t out=(op==3)?block:full;
    for (auto& g:groups) {
      if (op==1 && g.member!=0) continue;
      CHECK(cudaMemcpy(host.data(),g.recv,out*sizeof(float),cudaMemcpyDeviceToHost));
      for (size_t i=0;i<out;++i) {
        const int sign=g.id?-1:1;
        float expected;
        if (op==1 || op==3) {
          const size_t j=(op==3)?i+block*g.member:i;
          expected=sign*(g.seed(j,phase,0)*size+11*g.sum);
        } else {
          const int source=op==0?g.globalRank(size-1):(op==2?g.globalRank(i/block):g.peer);
          expected=sign*(g.seed(op==2?i%block:i,phase,0)+11*source);
        }
        if (host[i]!=expected) {
          fprintf(stderr,"BAD op=%s rank=%d comm=%d i=%zu got=%g expected=%g\n",
                  names[op],rank,g.id,i,host[i],expected);
          _exit(3);
        }
      }
    }
    snapshot(names[op],-1,full*sizeof(float));
  }
  for (int i=0;i<3;++i) {
    input(capacity);
    // Old graph on a survivor, Eager on the other communicators, including
    // the re-created one. Deliberately do not synchronize between submits.
    for (auto& g:groups) g.launch(capacity);
    verify(capacity);
    input(small);
    for (auto& g:groups) g.reduce(small);
    verify(small);
  }
  snapshot("mixed_replay",-1,capacity);
  for (auto& g:groups) g.releaseGraph();
}

#ifdef RESOURCE_TEST
#include "resources.cc"
#endif

int main(int argc,char** argv) {
  if (argc<14) fail("DIR RANK NRANKS LOCAL GROUPS WARM ITERS MODE CHECKS GROUPED SHIFT SYNC KiB ...",__LINE__);
  dir=argv[1]; rank=number(argv[2]); nranks=number(argv[3]); local=number(argv[4]); ngroups=number(argv[5]);
  int warm=number(argv[6]),iters=number(argv[7]),checks=number(argv[9]);
  std::string modes=argv[8];
  grouped=number(argv[10])!=0;
  shift=number(argv[11]);
  syncEach=number(argv[12])!=0;
  if (local<2 || local>8 || shift>=local || rank>=nranks || nranks!=local*2 || !warm || !iters ||
      ngroups<1 || ngroups>16 || !checks || checks>64 || argc>29 ||
      (modes!="eager" && modes!="both" && modes!="graph")) fail("invalid arguments",__LINE__);
  std::vector<size_t> sizes;
  for (int j=13;j<argc;++j) {
    size_t n=size_t(number(argv[j]))<<10;
    if (n<1024 || n>(size_t(256)<<20) || std::find(sizes.begin(),sizes.end(),n)!=sizes.end())
      fail("invalid size",__LINE__);
    sizes.push_back(n);
    capacity=std::max(capacity,n);
  }
  setvbuf(stdout,nullptr,_IOLBF,0);
  alarm(240);
  CHECK(cudaSetDevice(rank%local));
  width=setting("GROUP_WIDTH",1);
  if (width < 1 || local%width || shift>=local/width) fail("width",__LINE__);
  host.resize(capacity/sizeof(float));
  groups.resize(ngroups);
  for (int i=0;i<ngroups;++i) groups[i].setup(i);
  events.resize(ngroups*iters);
  for (auto& s:events) {
    CHECK(cudaEventCreate(&s.begin));
    CHECK(cudaEventCreate(&s.end));
  }
  int version;
  CHECK(ncclGetVersion(&version));
  printf("METRIC {\"kind\":\"config\",\"rank\":%d,\"version\":%d,\"nranks\":%d,\"groups\":%d,"
         "\"warm\":%d,\"iters\":%d,\"checks\":%d,\"modes\":\"%s\"}\n",
         rank,version,nranks,ngroups,warm,iters,checks,modes.c_str());
  snapshot("base",-1,0);
#ifdef RESOURCE_TEST
  ResourceProbe probe;
#endif
  bool reverse=setting("GROUP_REVERSE",0);
  for (int i=0;i<ngroups;++i) {
    int g=reverse ? ngroups-1-i : i;
    groups[g].init();
#ifdef RESOURCE_TEST
    probe.created(g);
#endif
  }
#ifdef RESOURCE_TEST
  probe.read("base");
#endif
  // A graph-only diagnostic must still prepare the actual NET connectors.
  if (modes=="graph") {
    input(capacity);
    burst(capacity,1);
    verify(capacity);
    snapshot("prepared",-1,capacity);
  }
  for (int graph=0;graph<2;++graph) {
    if ((graph&&modes=="eager") || (!graph&&modes=="graph")) continue;
    for (size_t bytes:sizes) measure(bytes,graph!=0,warm,iters,checks);
  }
  alignRanks();
#ifdef RESOURCE_TEST
  probe.read("after_launch");
#endif
  const bool mixed=setting("GROUP_MIXED",1)!=0;
  if (mixed && ngroups>1) groups[1].capture(capacity);
  groups.front().destroy();
#ifdef RESOURCE_TEST
  if (ngroups>=2) probe.read("after_A_destroy");
#endif
  snapshot("first_destroy",-1,0);
  if (ngroups>=2) {
    input(capacity);
    burst(capacity,1);
    verify(capacity);
    snapshot("survivor",1,capacity);
    alignRanks();
#ifdef RESOURCE_TEST
    probe.read("survivor");
#endif
  }
  if (mixed) {
    groups.front().init(true);
    if (ngroups==1) {
      input(capacity);
      burst(capacity,1);
      verify(capacity);
      groups.front().capture(capacity);
    }
    mixedCheck(setting("GROUP_OPS",1));
    alignRanks();
  }
  for (auto& g:groups) g.destroy();
  snapshot("destroy",-1,0);
  for (auto& s:events) {
    CHECK(cudaEventDestroy(s.begin)); CHECK(cudaEventDestroy(s.end));
  }
  for (auto& g:groups) {
    if (g.send) CHECK(cudaFree(g.send));
    if (g.recv) CHECK(cudaFree(g.recv));
  }
  for (auto& g:groups) CHECK(cudaStreamDestroy(g.stream));
  printf("PASS rank %d\n",rank);
}
