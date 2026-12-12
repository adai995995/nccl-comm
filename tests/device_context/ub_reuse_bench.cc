// Public-API regression benchmark: two same-member communicators, one process/GPU.
// CLI: RANK NRANKS SHARED_RUN_DIR memory|registered|concurrent [MiB=64] [iters=10]
// All ranks launch A then B. File barriers are outside reported timings.
#include <nccl.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

#define CUDA(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) { \
  fprintf(stderr,"ERROR rank=%d CUDA line=%d %s\n",rank,__LINE__,cudaGetErrorString(e_)); _exit(2); } } while(0)
#define NCCL(call) do { ncclResult_t e_ = (call); if (e_ != ncclSuccess) { \
  fprintf(stderr,"ERROR rank=%d NCCL line=%d %s\n",rank,__LINE__,ncclGetErrorString(e_)); _exit(2); } } while(0)

static int rank = -1, nranks = 0;
static std::string directory;
static std::atomic<bool> finished{false};
static double now() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static void atomicFile(const std::string& name, const void* data, size_t size) {
  std::string path=directory+"/"+name, tmp=path+".tmp-"+std::to_string(getpid());
  std::ofstream out(tmp, std::ios::binary);
  out.write(static_cast<const char*>(data), size); out.close();
  if (!out || std::rename(tmp.c_str(),path.c_str())) {
    fprintf(stderr,"ERROR rank=%d cannot publish %s\n",rank,path.c_str()); _exit(2);
  }
}
static void barrier(const std::string& stage) {
  const char ready='1';
  atomicFile("barrier-"+stage+"-"+std::to_string(rank), &ready, 1);
  double end=now()+80;
  for (;;) {
    bool all=true;
    for (int r=0;r<nranks;r++) {
      std::ifstream in(directory+"/barrier-"+stage+"-"+std::to_string(r));
      char c=0; if (!in.get(c) || c!='1') {all=false;break;}
    }
    if (all) return;
    if (now()>end) {fprintf(stderr,"TIMEOUT rank=%d barrier=%s\n",rank,stage.c_str());_exit(124);}
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
}
static ncclUniqueId uniqueId(int index) {
  std::string name="nccl-id-"+std::to_string(index);
  if (rank==0) {ncclUniqueId id;NCCL(ncclGetUniqueId(&id));atomicFile(name,&id,sizeof(id));}
  double end=now()+80;
  for (;;) {
    ncclUniqueId id;
    std::ifstream in(directory+"/"+name,std::ios::binary);
    if(in.read(reinterpret_cast<char*>(&id),sizeof(id))) return id;
    if(now()>end){fprintf(stderr,"TIMEOUT rank=%d uniqueId=%d\n",rank,index);_exit(124);}
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
}
static void memory(const char* stage,size_t appBytes) {
  CUDA(cudaDeviceSynchronize());
  size_t freeBytes=0,totalBytes=0;CUDA(cudaMemGetInfo(&freeBytes,&totalBytes));
  unsigned long sizePages=0,rssPages=0;
  std::ifstream stat("/proc/self/statm");stat>>sizePages>>rssPages;
  printf("METRIC {\"kind\":\"memory\",\"rank\":%d,\"stage\":\"%s\",\"gpu_used_bytes\":%zu,\"rss_bytes\":%llu,\"app_buffer_bytes\":%zu}\n",
    rank,stage,totalBytes-freeBytes,(unsigned long long)rssPages*sysconf(_SC_PAGESIZE),appBytes);
}
struct Buffer {float* send=nullptr;float* recv=nullptr;void* sendReg=nullptr;void* recvReg=nullptr;};
static void registerBuffers(ncclComm_t comm,Buffer& b,size_t bytes) {
  NCCL(ncclCommRegister(comm,b.send,bytes,&b.sendReg));
  NCCL(ncclCommRegister(comm,b.recv,bytes,&b.recvReg));
}
static void validate(const char* phase,const Buffer& b,std::vector<float>& host,float expected) {
  CUDA(cudaMemcpy(host.data(),b.recv,host.size()*sizeof(float),cudaMemcpyDeviceToHost));
  for(size_t i=0;i<host.size();i++) if(host[i]!=expected) {
    fprintf(stderr,"BADDATA rank=%d phase=%s index=%zu value=%g expected=%g\n",rank,phase,i,host[i],expected);_exit(4);
  }
  printf("METRIC {\"kind\":\"check\",\"rank\":%d,\"phase\":\"%s\",\"elements\":%zu,\"pass\":true}\n",rank,phase,host.size());
}
struct Timers {cudaEvent_t begin,endA,endB,end;cudaStream_t stream;};
template<typename Launch>
static void measure(const char* phase,int iterations,Timers& t,cudaStream_t a,cudaStream_t b,bool pair,Launch launch) {
  barrier(std::string("timing-")+phase);
  CUDA(cudaEventRecord(t.begin,t.stream));
  CUDA(cudaStreamWaitEvent(a,t.begin,0));
  if(pair) CUDA(cudaStreamWaitEvent(b,t.begin,0));
  double started=now();
  for(int i=0;i<iterations;i++)launch();
  double submitted=now();
  CUDA(cudaEventRecord(t.endA,a));
  CUDA(cudaStreamWaitEvent(t.stream,t.endA,0));
  if(pair){CUDA(cudaEventRecord(t.endB,b));CUDA(cudaStreamWaitEvent(t.stream,t.endB,0));}
  CUDA(cudaEventRecord(t.end,t.stream));
  CUDA(cudaEventSynchronize(t.end));
  double done=now();float elapsed=0;CUDA(cudaEventElapsedTime(&elapsed,t.begin,t.end));
  printf("METRIC {\"kind\":\"timing\",\"rank\":%d,\"phase\":\"%s\",\"iterations\":%d,\"cuda_ms\":%.6f,\"host_submit_ms\":%.6f,\"wall_ms\":%.6f}\n",
    rank,phase,iterations,elapsed/iterations,1000*(submitted-started)/iterations,1000*(done-started)/iterations);
}
int main(int argc,char** argv) {
  if(argc<5)return 2;
  rank=std::atoi(argv[1]);nranks=std::atoi(argv[2]);directory=argv[3];std::string mode=argv[4];
  if(rank<0||rank>=nranks||(mode!="memory"&&mode!="registered"&&mode!="concurrent"))return 2;
  size_t bytes=(argc>5?std::strtoull(argv[5],nullptr,10):64)*1024*1024;
  int iters=argc>6?std::atoi(argv[6]):10;
  if(!bytes||bytes%sizeof(float)||iters<1)return 2;
  setvbuf(stdout,nullptr,_IONBF,0);
  std::thread([]{
    double deadline=now()+110;
    while(!finished.load()){if(now()>deadline){fprintf(stderr,"TIMEOUT rank=%d watchdog\n",rank);_exit(124);}
      std::this_thread::sleep_for(std::chrono::milliseconds(100));}
  }).detach();
  CUDA(cudaSetDevice(rank%8));CUDA(cudaFree(nullptr));
  int deviceCount=0;CUDA(cudaGetDeviceCount(&deviceCount));
  char hostname[256]={};gethostname(hostname,sizeof(hostname)-1);
  Dl_info library={};dladdr(reinterpret_cast<void*>(&ncclCommInitRank),&library);
  printf("META {\"rank\":%d,\"nranks\":%d,\"mode\":\"%s\",\"host\":\"%s\",\"library\":\"%s\",\"device_count\":%d,\"bytes\":%zu}\n",
    rank,nranks,mode.c_str(),hostname,library.dli_fname?library.dli_fname:"unknown",deviceCount,bytes);
  bool registered=mode!="memory";size_t count=bytes/sizeof(float);
  cudaStream_t s0,s1;CUDA(cudaStreamCreateWithFlags(&s0,cudaStreamNonBlocking));CUDA(cudaStreamCreateWithFlags(&s1,cudaStreamNonBlocking));
  Timers timers;CUDA(cudaStreamCreateWithFlags(&timers.stream,cudaStreamNonBlocking));
  CUDA(cudaEventCreate(&timers.begin));CUDA(cudaEventCreate(&timers.endA));CUDA(cudaEventCreate(&timers.endB));CUDA(cudaEventCreate(&timers.end));
  Buffer a,b;std::vector<float> host(count);
  for(Buffer* x:{&a,&b}) {
    if(registered){NCCL(ncclMemAlloc(reinterpret_cast<void**>(&x->send),bytes));NCCL(ncclMemAlloc(reinterpret_cast<void**>(&x->recv),bytes));}
    else{CUDA(cudaMalloc(&x->send,bytes));CUDA(cudaMalloc(&x->recv,bytes));}
    std::fill(host.begin(),host.end(),float((x==&a?1:2)*(rank+1)));
    CUDA(cudaMemcpy(x->send,host.data(),bytes,cudaMemcpyHostToDevice));CUDA(cudaMemset(x->recv,0,bytes));
  }
  memory("app_ready",4*bytes);barrier("app-ready");
  ncclComm_t A,B;double start=now();NCCL(ncclCommInitRank(&A,nranks,uniqueId(0),rank));
  printf("METRIC {\"kind\":\"init\",\"rank\":%d,\"comm\":\"A\",\"wall_ms\":%.6f}\n",rank,1000*(now()-start));
  memory("after_A_init",4*bytes);if(registered)registerBuffers(A,a,bytes);
  auto runA=[&]{NCCL(ncclAllReduce(a.send,a.recv,count,ncclFloat,ncclSum,A,s0));};
  measure("first_A",1,timers,s0,s1,false,runA);
  float expected=float(nranks*(nranks+1)/2);
  validate("first_A",a,host,expected);
  measure("warm_A",3,timers,s0,s1,false,runA);memory("after_A_use",4*bytes);barrier("A-used");
  start=now();NCCL(ncclCommInitRank(&B,nranks,uniqueId(1),rank));
  printf("METRIC {\"kind\":\"init\",\"rank\":%d,\"comm\":\"B\",\"wall_ms\":%.6f}\n",rank,1000*(now()-start));
  memory("after_B_init",4*bytes);if(registered)registerBuffers(B,b,bytes);
  auto runB=[&]{NCCL(ncclAllReduce(b.send,b.recv,count,ncclFloat,ncclSum,B,s1));};
  measure("first_B",1,timers,s1,s0,false,runB);validate("first_B",b,host,2*expected);
  measure("warm_B",3,timers,s1,s0,false,runB);memory("after_B_use",4*bytes);
  measure("solo_A",iters,timers,s0,s1,false,runA);validate("solo_A",a,host,expected);
  measure("solo_B",iters,timers,s1,s0,false,runB);validate("solo_B",b,host,2*expected);
  barrier("alternating");
  for(int i=0;i<4;i++){runA();CUDA(cudaStreamSynchronize(s0));runB();CUDA(cudaStreamSynchronize(s1));}
  validate("alternating_A",a,host,expected);validate("alternating_B",b,host,2*expected);
  memory("after_alternating",4*bytes);
  if(mode=="concurrent") {
    measure("pair",iters,timers,s0,s1,true,[&]{runA();runB();});
    validate("pair_A",a,host,expected);validate("pair_B",b,host,2*expected);memory("after_pair",4*bytes);
  }
  barrier("before-destroy");
  if(registered){NCCL(ncclCommDeregister(B,b.sendReg));NCCL(ncclCommDeregister(B,b.recvReg));NCCL(ncclCommDeregister(A,a.sendReg));NCCL(ncclCommDeregister(A,a.recvReg));}
  NCCL(ncclCommDestroy(B));NCCL(ncclCommDestroy(A));memory("after_destroy",4*bytes);
  for(Buffer* x:{&a,&b}){if(registered){NCCL(ncclMemFree(x->send));NCCL(ncclMemFree(x->recv));}else{CUDA(cudaFree(x->send));CUDA(cudaFree(x->recv));}}
  CUDA(cudaEventDestroy(timers.begin));CUDA(cudaEventDestroy(timers.endA));CUDA(cudaEventDestroy(timers.endB));CUDA(cudaEventDestroy(timers.end));
  CUDA(cudaStreamDestroy(timers.stream));CUDA(cudaStreamDestroy(s0));CUDA(cudaStreamDestroy(s1));
  finished=true;printf("PASS rank=%d mode=%s\n",rank,mode.c_str());return 0;
}
