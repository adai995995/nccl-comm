// Exercise communicator isolation and context-scoped buffer management.
// Ordinary communicators share device metadata and the buffer manager. Only
// explicit splitShare children inherit transport state and execution streams.
#include <nccl.h>
#include "comm.h"
#include "register.h"
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

#define CUDA(call) do { cudaError_t cuda_err_ = (call); if (cuda_err_ != cudaSuccess) { \
  fprintf(stderr, "CUDA line %d: %s\n", __LINE__, cudaGetErrorString(cuda_err_)); _exit(1); } } while (0)
#define NCCL(call) do { ncclResult_t nccl_err_ = (call); if (nccl_err_ != ncclSuccess) { \
  fprintf(stderr, "NCCL line %d: %s\n", __LINE__, ncclGetErrorString(nccl_err_)); _exit(1); } } while (0)
#define CHECK(cond) do { if (!(cond)) { \
  fprintf(stderr, "CHECK failed line %d: %s\n", __LINE__, #cond); _exit(4); } } while (0)

static double nowSec() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static ncclUniqueId getId(const std::string& dir, int rank, int leaderRank, const std::string& tag) {
  std::string path = dir + "/id-" + tag;
  if (rank == leaderRank) {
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
  fprintf(stderr, "Timed out waiting for %s on rank %d\n", path.c_str(), rank);
  _exit(1);
}

static void hostBarrier(const std::string& dir, int rank, int nranks, const std::string& tag) {
  std::string myFile = dir + "/bar-" + tag + "-" + std::to_string(rank);
  {
    std::ofstream f(myFile + ".tmp");
    f << rank;
    f.close();
    if (std::rename((myFile + ".tmp").c_str(), myFile.c_str()) != 0) _exit(1);
  }
  for (int r = 0; r < nranks; ++r) {
    std::string peerFile = dir + "/bar-" + tag + "-" + std::to_string(r);
    for (int i = 0; i < 6000; ++i) {
      std::ifstream f(peerFile);
      if (f.good()) break;
      if (i == 5999) {
        fprintf(stderr, "Barrier timeout waiting for %s\n", peerFile.c_str());
        _exit(3);
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
  }
}

static void waitStreams(const char* phase, int rank, const std::vector<cudaStream_t>& streams, double timeoutSec = 45.0) {
  double deadline = nowSec() + timeoutSec;
  for (;;) {
    bool done = true;
    for (cudaStream_t s : streams) {
      cudaError_t e = cudaStreamQuery(s);
      if (e == cudaErrorNotReady) {
        done = false;
        continue;
      }
      CUDA(e);
    }
    if (done) return;
    if (nowSec() > deadline) {
      fprintf(stderr, "HANG rank %d phase %s after %.1f s\n", rank, phase, timeoutSec);
      _exit(3);
    }
    std::this_thread::sleep_for(std::chrono::microseconds(200));
  }
}

static void verifyAllReduce(ncclComm_t comm, int rank, size_t count, float scale, cudaStream_t stream,
                            const char* phase, bool registerBuffers = false) {
  int n = 0;
  NCCL(ncclCommCount(comm, &n));
  float *send = nullptr, *recv = nullptr;
  CUDA(cudaMalloc(&send, count * sizeof(float)));
  CUDA(cudaMalloc(&recv, count * sizeof(float)));
  void *sendHandle = nullptr, *recvHandle = nullptr;
  if (registerBuffers) {
    NCCL(ncclCommRegister(comm, send, count * sizeof(float), &sendHandle));
    NCCL(ncclCommRegister(comm, recv, count * sizeof(float), &recvHandle));
  }
  std::vector<float> hSend(count, scale), hRecv(count, -1.0f);
  CUDA(cudaMemcpyAsync(send, hSend.data(), count * sizeof(float), cudaMemcpyHostToDevice, stream));
  NCCL(ncclAllReduce(send, recv, count, ncclFloat, ncclSum, comm, stream));
  waitStreams(phase, rank, {stream});
  CUDA(cudaMemcpy(hRecv.data(), recv, count * sizeof(float), cudaMemcpyDeviceToHost));
  float expected = scale * static_cast<float>(n);
  size_t probes[4] = {0, count / 3, count / 2, count - 1};
  for (size_t idx : probes) {
    if (hRecv[idx] != expected) {
      fprintf(stderr, "BADDATA rank %d phase %s idx %zu got %f expected %f\n",
              rank, phase, idx, hRecv[idx], expected);
      _exit(4);
    }
  }
  if (registerBuffers) {
    NCCL(ncclCommDeregister(comm, recvHandle));
    NCCL(ncclCommDeregister(comm, sendHandle));
  }
  CUDA(cudaFree(send));
  CUDA(cudaFree(recv));
}

static void checkIndependent(ncclComm_t a, ncclComm_t b) {
  CHECK(a->context && a->context == b->context && a->context->bufferManager);
  CHECK(a->deviceFacts && a->deviceFacts == b->deviceFacts && a->deviceFacts == a->context->facts);
  CHECK(a->sharedRes && b->sharedRes && a->sharedRes != b->sharedRes);
  CHECK(a->proxyState && b->proxyState && a->proxyState != b->proxyState);
  CHECK(a->proxyState->thread.joinable() && b->proxyState->thread.joinable());
  CHECK(a->proxyState->thread.get_id() != b->proxyState->thread.get_id());
  for (auto comm : {a, b}) {
    CHECK(comm->proxyState->bufferManager == comm->context->bufferManager);
    CHECK(comm->proxyState->bufferPreparation == &comm->context->bufferPreparation);
  }
  CHECK(a->exec && b->exec && a->exec != b->exec);
  CHECK(a->exec->deviceStream.liveStream != b->exec->deviceStream.liveStream);
  CHECK(a->exec->hostStream.liveStream != b->exec->hostStream.liveStream);
  CHECK(a->exec->scratchEvent != b->exec->scratchEvent && a->exec->launchEvent != b->exec->launchEvent);
}

static void checkSplitShare(ncclComm_t parent, ncclComm_t child) {
  CHECK(parent->context == child->context && parent->deviceFacts == child->deviceFacts);
  CHECK(parent->sharedRes == child->sharedRes && parent->exec == child->exec);
  CHECK(parent->proxyState == child->proxyState);
}

// Compare two warmed rings with identical membership. Check live endpoint
// control words separately from the allocator that backs the two FIFOs.
static int checkRingEdges(ncclComm_t a, ncclComm_t b) {
  CHECK(a->nRanks == b->nRanks);
  int checked = 0;
  for (int c = 0; c < a->nChannels && c < b->nChannels; ++c) {
    auto& x = a->channels[c];
    auto& y = b->channels[c];
    for (int r = 0; r < a->nRanks; ++r) {
      CHECK(x.peers[r] != y.peers[r] && x.devPeersHostPtr[r] != y.devPeersHostPtr[r]);
      for (int send = 0; send < 2; ++send) {
        auto& u = send ? x.peers[r]->send[0] : x.peers[r]->recv[0];
        auto& v = send ? y.peers[r]->send[0] : y.peers[r]->recv[0];
        if (!u.connected || !v.connected) continue;
        CHECK(u.conn.head && v.conn.head && u.conn.head != v.conn.head);
        CHECK(u.conn.tail && v.conn.tail && u.conn.tail != v.conn.tail);
        if (u.conn.buffs[NCCL_PROTO_SIMPLE] && v.conn.buffs[NCCL_PROTO_SIMPLE]) {
          CHECK(u.conn.buffs[NCCL_PROTO_SIMPLE] != v.conn.buffs[NCCL_PROTO_SIMPLE]);
        }
        ++checked;
      }
    }
  }
  CHECK(checked > 0);
  return checked;
}

int main(int argc, char** argv) {
  if (argc < 4) return 2;
  setvbuf(stdout, nullptr, _IONBF, 0);
  int rank = std::atoi(argv[1]);
  int nranks = std::atoi(argv[2]);
  std::string dir = argv[3];
  std::string mode = argc > 4 ? argv[4] : "all";
  CHECK(mode == "independent" || mode == "ring-socket" || mode == "subfirst" || mode == "all");
  if (mode == "ring-socket") CHECK(nranks == 2);
  else if (mode == "independent") CHECK(nranks >= 2);
  else CHECK(nranks >= 4 && (nranks % 2 == 0));

  int localGpus = 0;
  CUDA(cudaGetDeviceCount(&localGpus));
  CHECK(localGpus > 0);
  CUDA(cudaSetDevice(rank % localGpus));
  CUDA(cudaFree(nullptr));

  cudaStream_t s0, s1;
  CUDA(cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking));
  CUDA(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking));

  // The launcher forces Ring SIMPLE and interprocess P2P Write.
  if (mode == "independent") {
    ncclComm_t a = nullptr, b = nullptr, child = nullptr;
    NCCL(ncclCommInitRank(&a, nranks, getId(dir, rank, 0, "first"), rank));
    NCCL(ncclCommInitRank(&b, nranks, getId(dir, rank, 0, "second"), rank));
    checkIndependent(a, b);
    verifyAllReduce(a, rank, 262144, 1.0f, s0, "first");
    verifyAllReduce(b, rank, 262144, 2.0f, s1, "second");
    int checked = checkRingEdges(a, b);
    ncclConfig_t config = NCCL_CONFIG_INITIALIZER;
    config.splitShare = 1;
    NCCL(ncclCommSplit(a, 0, rank, &child, &config));
    checkSplitShare(a, child);
    NCCL(ncclCommDestroy(a));
    verifyAllReduce(child, rank, 262144, 3.0f, s0, "child-after-parent");
    NCCL(ncclCommDestroy(child));
    verifyAllReduce(b, rank, 262144, 4.0f, s1, "survivor");
    NCCL(ncclCommDestroy(b));
    CUDA(cudaStreamDestroy(s1));
    CUDA(cudaStreamDestroy(s0));
    printf("PASS rank %d independent edges %d\n", rank, checked);
    return 0;
  }

  // Force a non-GDR NET link on one host using a distinct NCCL_HOSTID per process.
  if (mode == "ring-socket") {
    ncclComm_t first = nullptr, second = nullptr;
    NCCL(ncclCommInitRank(&first, nranks, getId(dir, rank, 0, "ring-first"), rank));
    verifyAllReduce(first, rank, 262144, 1.0f, s0, "first-ring", true);
    CHECK(first->nNodes == 2 && !first->useNetPXN && !first->useGdr);
    NCCL(ncclCommInitRank(&second, nranks, getId(dir, rank, 0, "ring-second"), rank));
    verifyAllReduce(second, rank, 262144, 2.0f, s1, "second-ring", true);
    checkIndependent(first, second);
    CHECK(second->nNodes == 2 && !second->useNetPXN && !second->useGdr);
    checkRingEdges(first, second);
    // Socket needs a progress thread, unlike direct P2P.
    const auto& x = first->proxyState->progressState;
    const auto& y = second->proxyState->progressState;
    CHECK(x.opsPool && y.opsPool && x.opsPool != y.opsPool);
    CHECK(x.thread.joinable() && y.thread.joinable() && x.thread.get_id() != y.thread.get_id());
    NCCL(ncclCommDestroy(second));
    verifyAllReduce(first, rank, 262144, 3.0f, s0, "socket-survivor", true);
    NCCL(ncclCommDestroy(first));
    CUDA(cudaStreamDestroy(s1));
    CUDA(cudaStreamDestroy(s0));
    printf("PASS rank %d mode ring-socket\n", rank);
    return 0;
  }

  // ---------------------------------------------------------------------------
  // A subset created on a cold context must not constrain later world comms.
  if (mode == "subfirst") {
    int subSize = nranks / 2;
    ncclComm_t subFirst = nullptr;
    if (rank < subSize) {
      NCCL(ncclCommInitRank(&subFirst, subSize, getId(dir, rank, 0, "subfirst-small"), rank));
      verifyAllReduce(subFirst, rank, 1024, 1.0f, s0, "subfirst-small-ar");
    }
    hostBarrier(dir, rank, nranks, "subfirst-after-small");

    ncclComm_t w0 = nullptr, w1 = nullptr, w2 = nullptr;
    NCCL(ncclCommInitRank(&w0, nranks, getId(dir, rank, 0, "subfirst-w0"), rank));
    NCCL(ncclCommInitRank(&w1, nranks, getId(dir, rank, 0, "subfirst-w1"), rank));
    NCCL(ncclCommInitRank(&w2, nranks, getId(dir, rank, 0, "subfirst-w2"), rank));
    checkIndependent(w0, w1);
    checkIndependent(w0, w2);
    checkIndependent(w1, w2);
    if (subFirst) checkIndependent(subFirst, w0);
    verifyAllReduce(w0, rank, 1024, 1.0f, s0, "subfirst-w0-ar");
    verifyAllReduce(w1, rank, 1024, 2.0f, s1, "subfirst-w1-ar");
    verifyAllReduce(w2, rank, 262144, 3.0f, s0, "subfirst-w2-ar");
    if (subFirst != nullptr) {
      verifyAllReduce(subFirst, rank, 1024, 4.0f, s0, "subfirst-small-ar2");
      NCCL(ncclCommDestroy(subFirst));
    }
    NCCL(ncclCommDestroy(w2));
    NCCL(ncclCommDestroy(w1));
    NCCL(ncclCommDestroy(w0));
    CUDA(cudaStreamDestroy(s0));
    CUDA(cudaStreamDestroy(s1));
    printf("PASS rank %d mode subfirst\n", rank);
    return 0;
  }

  // ---------------------------------------------------------------------------
  // Phase 1: Small-message (4 KiB) dual-stream concurrency with skewed rank
  // timing, a third independent communicator, and asymmetric
  // subset-comm abort isolation.
  // ---------------------------------------------------------------------------
  ncclComm_t A = nullptr, B = nullptr, C = nullptr;
  NCCL(ncclCommInitRank(&A, nranks, getId(dir, rank, 0, "p1-A"), rank));
  NCCL(ncclCommInitRank(&B, nranks, getId(dir, rank, 0, "p1-B"), rank));
  NCCL(ncclCommInitRank(&C, nranks, getId(dir, rank, 0, "p1-C"), rank));
  checkIndependent(A, B);
  checkIndependent(A, C);
  checkIndependent(B, C);

  constexpr size_t kSmallCount = 1024; // 4 KiB
  float *aSend = nullptr, *aRecv = nullptr, *bSend = nullptr, *bRecv = nullptr;
  CUDA(cudaMalloc(&aSend, kSmallCount * sizeof(float)));
  CUDA(cudaMalloc(&aRecv, kSmallCount * sizeof(float)));
  CUDA(cudaMalloc(&bSend, kSmallCount * sizeof(float)));
  CUDA(cudaMalloc(&bRecv, kSmallCount * sizeof(float)));
  std::vector<float> ones(kSmallCount, 1.0f), twos(kSmallCount, 2.0f), out(kSmallCount);
  CUDA(cudaMemcpy(aSend, ones.data(), kSmallCount * sizeof(float), cudaMemcpyHostToDevice));
  CUDA(cudaMemcpy(bSend, twos.data(), kSmallCount * sizeof(float), cudaMemcpyHostToDevice));

  // Warmup A and B
  NCCL(ncclAllReduce(aSend, aRecv, kSmallCount, ncclFloat, ncclSum, A, s0));
  waitStreams("p1-warmA", rank, {s0});
  NCCL(ncclAllReduce(bSend, bRecv, kSmallCount, ncclFloat, ncclSum, B, s1));
  waitStreams("p1-warmB", rank, {s1});

  // Preserve NCCL's launch ordering across ranks, with deliberate timing skew.
  for (int iter = 0; iter < 20; ++iter) {
    if ((rank + iter) % 2 == 1) usleep(300);
    NCCL(ncclAllReduce(aSend, aRecv, kSmallCount, ncclFloat, ncclSum, A, s0));
    if ((rank + iter) % 3 == 0) usleep(200);
    NCCL(ncclAllReduce(bSend, bRecv, kSmallCount, ncclFloat, ncclSum, B, s1));
  }
  waitStreams("p1-skew-same", rank, {s0, s1});

  CUDA(cudaMemcpy(out.data(), aRecv, kSmallCount * sizeof(float), cudaMemcpyDeviceToHost));
  CHECK(out[0] == static_cast<float>(nranks) && out[kSmallCount - 1] == static_cast<float>(nranks));
  CUDA(cudaMemcpy(out.data(), bRecv, kSmallCount * sizeof(float), cudaMemcpyDeviceToHost));
  CHECK(out[0] == 2.0f * nranks && out[kSmallCount - 1] == 2.0f * nranks);
  CUDA(cudaFree(aSend));
  CUDA(cudaFree(aRecv));
  CUDA(cudaFree(bSend));
  CUDA(cudaFree(bRecv));

  // Global -> independent subset comm (created via ncclCommInitRank, NOT split).
  int subRanks = nranks / 2;
  if (rank < subRanks) {
    ncclComm_t indepSub = nullptr;
    NCCL(ncclCommInitRank(&indepSub, subRanks, getId(dir, rank, 0, "p1-indep-sub"), rank));
    checkIndependent(A, indepSub);
    verifyAllReduce(indepSub, rank, 262144, 1.5f, s0, "p1-indep-sub-ar");
    // Only ranks in the subgroup abort. The world communicators must survive.
    NCCL(ncclCommAbort(indepSub));
  }
  hostBarrier(dir, rank, nranks, "p1-after-sub-abort");
  verifyAllReduce(A, rank, 4096, 1.0f, s0, "p1-post-abort-A");
  verifyAllReduce(B, rank, 4096, 2.0f, s1, "p1-post-abort-B");
  verifyAllReduce(C, rank, 4096, 3.0f, s0, "p1-post-abort-C");
  printf("PHASE1 PASS rank %d\n", rank);

  // ---------------------------------------------------------------------------
  // Phase 2: register the same allocations on two communicators. Destroying
  // one must preserve the surviving communicator's registration and connections.
  // ---------------------------------------------------------------------------
  NCCL(ncclCommDestroy(C));
  NCCL(ncclCommDestroy(B));
  NCCL(ncclCommDestroy(A));
  hostBarrier(dir, rank, nranks, "p2-clean");

  ncclComm_t R0 = nullptr, R1 = nullptr, F = nullptr;
  NCCL(ncclCommInitRank(&R0, nranks, getId(dir, rank, 0, "p2-R0"), rank));
  NCCL(ncclCommInitRank(&R1, nranks, getId(dir, rank, 0, "p2-R1"), rank));
  NCCL(ncclCommInitRank(&F, nranks, getId(dir, rank, 0, "p2-F"), rank));
  checkIndependent(R0, F);
  checkIndependent(R1, F);

  constexpr size_t kRegBytes = 4 * 1024 * 1024;
  constexpr size_t kRegFloats = kRegBytes / sizeof(float);
  float *regSend = nullptr, *regRecv = nullptr;
  NCCL(ncclMemAlloc(reinterpret_cast<void**>(&regSend), kRegBytes));
  NCCL(ncclMemAlloc(reinterpret_cast<void**>(&regRecv), kRegBytes));
  std::vector<float> hRegIn(kRegFloats, static_cast<float>(rank + 1)), hRegOut(kRegFloats, -1.0f);
  CUDA(cudaMemcpy(regSend, hRegIn.data(), kRegBytes, cudaMemcpyHostToDevice));
  CUDA(cudaMemset(regRecv, 0, kRegBytes));

  void *hSend = nullptr, *hRecv = nullptr;
  NCCL(ncclCommRegister(F, regSend, kRegBytes, &hSend));
  NCCL(ncclCommRegister(F, regRecv, kRegBytes, &hRecv));
  CHECK(hSend != nullptr && hRecv != nullptr);

  void *hOtherSend = nullptr, *hOtherRecv = nullptr;
  NCCL(ncclCommRegister(R1, regSend, kRegBytes, &hOtherSend));
  NCCL(ncclCommRegister(R1, regRecv, kRegBytes, &hOtherRecv));
  CHECK(hOtherSend && hOtherRecv && hOtherSend != hSend && hOtherRecv != hRecv);

  int nextPeer = (rank + 1) % nranks;
  int prevPeer = (rank + nranks - 1) % nranks;
  NCCL(ncclGroupStart());
  NCCL(ncclSend(regSend, kRegFloats, ncclFloat, nextPeer, F, s0));
  NCCL(ncclRecv(regRecv, kRegFloats, ncclFloat, prevPeer, F, s0));
  NCCL(ncclGroupEnd());
  waitStreams("p2-p2p-fwd-before-destroy", rank, {s0});
  CUDA(cudaMemcpy(hRegOut.data(), regRecv, kRegBytes, cudaMemcpyDeviceToHost));
  CHECK(hRegOut[0] == static_cast<float>(prevPeer + 1) && hRegOut[kRegFloats - 1] == static_cast<float>(prevPeer + 1));

  NCCL(ncclGroupStart());
  NCCL(ncclSend(regSend, kRegFloats, ncclFloat, prevPeer, F, s0));
  NCCL(ncclRecv(regRecv, kRegFloats, ncclFloat, nextPeer, F, s0));
  NCCL(ncclGroupEnd());
  waitStreams("p2-p2p-bwd-before-destroy", rank, {s0});
  CUDA(cudaMemcpy(hRegOut.data(), regRecv, kRegBytes, cudaMemcpyDeviceToHost));
  CHECK(hRegOut[0] == static_cast<float>(nextPeer + 1) && hRegOut[kRegFloats - 1] == static_cast<float>(nextPeer + 1));

  // Also drive an AllReduce over the registered buffers (exercises NVLS UB when NCCL_NVLS_UB_SIZE > 0).
  NCCL(ncclAllReduce(regSend, regRecv, kRegFloats, ncclFloat, ncclSum, F, s0));
  waitStreams("p2-ar-before-destroy", rank, {s0});
  float expectedSum = static_cast<float>(nranks * (nranks + 1) / 2);
  CUDA(cudaMemcpy(hRegOut.data(), regRecv, kRegBytes, cudaMemcpyDeviceToHost));
  CHECK(hRegOut[0] == expectedSum && hRegOut[kRegFloats - 1] == expectedSum);

  auto* internalRegSend = reinterpret_cast<struct ncclReg*>(hSend);
  auto* internalRegRecv = reinterpret_cast<struct ncclReg*>(hRecv);
  uint32_t sendState = internalRegSend->state, recvState = internalRegRecv->state;
  NCCL(ncclAllReduce(regSend, regRecv, kRegFloats, ncclFloat, ncclSum, R1, s1));
  waitStreams("p2-other-ar", rank, {s1});
  CUDA(cudaMemcpy(hRegOut.data(), regRecv, kRegBytes, cudaMemcpyDeviceToHost));
  CHECK(hRegOut[0] == expectedSum && hRegOut[kRegFloats - 1] == expectedSum);
  NCCL(ncclCommDeregister(R1, hOtherSend));
  NCCL(ncclCommDeregister(R1, hOtherRecv));
  NCCL(ncclCommDestroy(R1));
  CHECK(internalRegSend->localRefs == 1 && internalRegRecv->localRefs == 1);
  CHECK(internalRegSend->state == sendState && internalRegRecv->state == recvState);

  // Reuse the surviving registration and existing proxy connections.
  CUDA(cudaMemsetAsync(regRecv, 0, kRegBytes, s0));
  NCCL(ncclGroupStart());
  NCCL(ncclSend(regSend, kRegFloats, ncclFloat, nextPeer, F, s0));
  NCCL(ncclRecv(regRecv, kRegFloats, ncclFloat, prevPeer, F, s0));
  NCCL(ncclGroupEnd());
  waitStreams("p2-p2p-after-destroy", rank, {s0});
  CUDA(cudaMemcpy(hRegOut.data(), regRecv, kRegBytes, cudaMemcpyDeviceToHost));
  CHECK(hRegOut[0] == static_cast<float>(prevPeer + 1) && hRegOut[kRegFloats - 1] == static_cast<float>(prevPeer + 1));

  NCCL(ncclAllReduce(regSend, regRecv, kRegFloats, ncclFloat, ncclSum, F, s0));
  waitStreams("p2-ar-after-destroy", rank, {s0});
  CUDA(cudaMemcpy(hRegOut.data(), regRecv, kRegBytes, cudaMemcpyDeviceToHost));
  CHECK(hRegOut[0] == expectedSum && hRegOut[kRegFloats - 1] == expectedSum);

  NCCL(ncclCommDeregister(F, hSend));
  NCCL(ncclCommDeregister(F, hRecv));
  NCCL(ncclMemFree(regSend));
  NCCL(ncclMemFree(regRecv));
  printf("PHASE2 PASS rank %d (regStateBefore=0x%x)\n", rank, sendState | recvState);

  // ---------------------------------------------------------------------------
  // Phase 3: NVLS symmetric window isolation across independent peers and
  // an explicit splitShare child.
  // ---------------------------------------------------------------------------
  ncclComm_t S0 = nullptr, F2 = nullptr;
  ncclConfig_t splitCfg = NCCL_CONFIG_INITIALIZER;
  splitCfg.splitShare = 1;
  NCCL(ncclCommSplit(R0, 0, rank, &S0, &splitCfg));
  NCCL(ncclCommInitRank(&F2, nranks, getId(dir, rank, 0, "p3-F2"), rank));
  checkSplitShare(R0, S0);
  checkIndependent(R0, F2);

  if (R0->nvlsSupport && R0->cuMemSupport) {
    constexpr size_t kWinBytes = 2 * 1024 * 1024;
    void *winBuf0 = nullptr, *winBuf1 = nullptr, *winBufS = nullptr, *winBufF = nullptr;
    NCCL(ncclMemAlloc(&winBuf0, kWinBytes));
    NCCL(ncclMemAlloc(&winBuf1, kWinBytes));
    NCCL(ncclMemAlloc(&winBufS, kWinBytes));
    NCCL(ncclMemAlloc(&winBufF, kWinBytes));

    ncclWindow_t win0 = nullptr, win1 = nullptr, winS = nullptr, winF = nullptr;
    NCCL(ncclCommWindowRegister(R0, winBuf0, kWinBytes, &win0, NCCL_WIN_COLL_SYMMETRIC));
    NCCL(ncclCommWindowRegister(F, winBuf1, kWinBytes, &win1, NCCL_WIN_COLL_SYMMETRIC));
    NCCL(ncclCommWindowRegister(S0, winBufS, kWinBytes, &winS, NCCL_WIN_COLL_SYMMETRIC));
    NCCL(ncclCommWindowRegister(F2, winBufF, kWinBytes, &winF, NCCL_WIN_COLL_SYMMETRIC));

    void *mcPtr0 = nullptr, *mcPtr1 = nullptr, *mcPtrS = nullptr, *mcPtrF = nullptr;
    NCCL(ncclGetLsaMultimemDevicePointer(win0, 0, &mcPtr0));
    NCCL(ncclGetLsaMultimemDevicePointer(win1, 0, &mcPtr1));
    NCCL(ncclGetLsaMultimemDevicePointer(winS, 0, &mcPtrS));
    NCCL(ncclGetLsaMultimemDevicePointer(winF, 0, &mcPtrF));
    CHECK(mcPtr0 != nullptr && mcPtr1 != nullptr && mcPtrS != nullptr && mcPtrF != nullptr);
    CHECK(mcPtr0 != mcPtrS && mcPtr0 != mcPtrF && mcPtr1 != mcPtrF && mcPtrS != mcPtrF);

    NCCL(ncclCommWindowDeregister(F2, winF));
    NCCL(ncclCommWindowDeregister(S0, winS));
    NCCL(ncclCommWindowDeregister(F, win1));
    NCCL(ncclCommWindowDeregister(R0, win0));
    NCCL(ncclMemFree(winBufF));
    NCCL(ncclMemFree(winBufS));
    NCCL(ncclMemFree(winBuf1));
    NCCL(ncclMemFree(winBuf0));
  }
  printf("PHASE3 PASS rank %d\n", rank);

  NCCL(ncclCommDestroy(F2));
  NCCL(ncclCommDestroy(S0));
  NCCL(ncclCommDestroy(F));
  NCCL(ncclCommDestroy(R0));
  CUDA(cudaStreamDestroy(s0));
  CUDA(cudaStreamDestroy(s1));
  printf("PASS rank %d: all correctness phases complete\n", rank);
  return 0;
}
