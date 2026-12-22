/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "strongstream.h"
#include "cudawrap.h"
#include "checks.h"
#include "param.h"
#include "enqueue.h"
#include "fabric/channel_slab.h"
#include "fabric/buffer_manager.h"
#include "fabric/buffer_pool.h"
#include <cinttypes>
#include <mutex>
#include <memory>

#if CUDART_VERSION >= 13000
#define cudaStreamGetCaptureInfo_v3 cudaStreamGetCaptureInfo
#define cudaGraphAddDependencies_v2 cudaGraphAddDependencies
#define cudaStreamUpdateCaptureDependencies_v2 cudaStreamUpdateCaptureDependencies
#endif

// Tracks the captured work a given graph captured identified by its graph id.
struct ncclStrongStreamCapture {
  struct ncclStrongStreamCapture* next;
  cudaGraph_t graph;
  unsigned long long graphId;
  cudaStream_t captureStream;
  void* acquiredBy;
};

////////////////////////////////////////////////////////////////////////////////

static ncclCudaContext* cxtListHead = nullptr;
static std::mutex cxtListMutex;

int64_t ncclParamSetStackSize();
NCCL_PARAM(BufferManager, "BUFFER_MANAGER", 0);
static_assert(NCCL_NUM_PROTOCOLS == ncclBufferProtocolCount, "Update the buffer range layout for new protocols");

static ncclResult_t contextEnvInit(ncclCudaContext* cxt, uint64_t* kernelTime) {
  // Only the registry's initializing thread runs this sequence. Keep device
  // discovery (including NVML startup) out of the kernel timing bucket.
  uint64_t start = clockNano();
  ncclWarmupKernelModule();
  uint64_t warmupTime = clockNano() - start;
  NCCLCHECK(ncclDeviceFactsGet(cxt->cudaDev, &cxt->facts));

  start = clockNano();
  NCCLCHECK(ncclInitKernelsForDevice(cxt->facts, &cxt->kernels));
  if (cxt->kernels.maxStackBytes > 0 && ncclParamSetStackSize() == 1) {
    CUDACHECKIGNORE(cudaDeviceSetLimit(cudaLimitStackSize, cxt->kernels.maxStackBytes));
  }
  if (kernelTime) *kernelTime = warmupTime + (clockNano() - start);
  NCCLCHECK(ncclStrongStreamConstruct(&cxt->launchOrder));
  cxt->bufferPreparation.resources = &cxt->resourceRegistry;
  cxt->bufferPreparation.trace = [](const char* event, const ncclPreparedPage& p,
                                    const ncclBufferDemand* d, unsigned grow) {
    const char* kind = p.kind == ncclPreparePhysical ? "physical" :
                       p.kind == ncclPrepareNetSend ? "net_send" :
                       p.kind == ncclPrepareNet ? "net" : "p2p";
    INFO(NCCL_ALLOC, "BUFFER_PREPARE context=%p id=%" PRIu64 " kind=%s event=%s bytes=%zu "
         "slice=%zu need=%u bound=%u ordered=%u growthLimit=%u grow=%u",
         (void*)p.owner, p.id, kind, event, p.bytes, d ? d->slice : 0, d ? d->count : 0, d ? d->bound : 0,
         d ? d->ordered : 0, d ? d->growth : 0, grow);
  };
  cxt->bufferManager = ncclBufferManagerCreate(cxt->cudaDev, ncclParamBufferManager() == 1);
  if (!cxt->bufferManager) return ncclSystemError;
  INFO(NCCL_INIT, "ContextEnv: initialized context %p cudaDev %d", cxt->hcontext, cxt->cudaDev);
  return ncclSuccess;
}

static int launchOrderImplicitEffective(int launchOrderImplicit) {
  return launchOrderImplicit == 1 ? 1 : 0;
}

ncclResult_t ncclCudaContextTrack(struct ncclCudaContext** out, int launchOrderImplicit, uint64_t commHash,
                                  int cudaDev, uint64_t* kernelTime) {
  *out = nullptr;
  if (kernelTime) *kernelTime = 0;
  NCCLCHECK(ncclCudaLibraryInit());
  CUcontext hcontext = nullptr;
  CUCHECK(cuCtxGetCurrent(&hcontext));
  if (hcontext == nullptr) {
    // On older runtimes cudaSetDevice alone need not make a primary context
    // current on an async initialization thread. Materialize it only on demand.
    CUDACHECK(cudaFree(nullptr));
    CUCHECK(cuCtxGetCurrent(&hcontext));
    if (hcontext == nullptr) return ncclInvalidUsage;
  }
  int launchOrderImplicitEnabled = launchOrderImplicitEffective(launchOrderImplicit);

  std::unique_lock<std::mutex> lock(cxtListMutex);
  struct ncclCudaContext* p = cxtListHead;
  bool initialize = false;
  while (1) {
    if (p == nullptr) {
      NEW_NOTHROW(p, ncclCudaContext);
      p->refCount = 1;
      p->hcontext = hcontext;
      p->cudaDev = cudaDev;
      p->initState = ncclCudaContext::Initializing;
      p->launchOrderImplicitEverEnabled = launchOrderImplicitEnabled;
      p->launchOrderImplicitEverDisabled = !launchOrderImplicitEnabled;
      p->next = cxtListHead;
      cxtListHead = p;
      initialize = true;
      break;
    }
    if (p->hcontext == hcontext) {
      if (p->cudaDev != cudaDev) return ncclInvalidUsage;
      if (launchOrderImplicitEnabled ? p->launchOrderImplicitEverDisabled : p->launchOrderImplicitEverEnabled) {
        INFO(NCCL_INIT,
             "commHash 0x%lx uses config launchOrderImplicit=%d after this CUDA context used the opposite value. "
             "Only overlap communication with communicators that share the same launchOrderImplicit settings.",
             (unsigned long)commHash, launchOrderImplicitEnabled ? 1 : 0);
      }
      p->launchOrderImplicitEverEnabled |= launchOrderImplicitEnabled;
      p->launchOrderImplicitEverDisabled |= !launchOrderImplicitEnabled;
      p->refCount += 1;
      break;
    }
    p = p->next;
  }
  lock.unlock();

  // Reserve a reference before waiting, but never hold the registry lock during
  // CUDA initialization. Independent contexts can initialize concurrently.
  ncclResult_t result;
  if (initialize) {
    result = contextEnvInit(p, kernelTime);
    {
      std::lock_guard<std::mutex> initLock(p->initMutex);
      p->initResult = result;
      p->initState = result == ncclSuccess ? ncclCudaContext::Ready : ncclCudaContext::Failed;
    }
    p->initCond.notify_all();
  } else {
    std::unique_lock<std::mutex> initLock(p->initMutex);
    p->initCond.wait(initLock, [p] { return p->initState != ncclCudaContext::Initializing; });
    result = p->initResult;
  }
  if (result != ncclSuccess) {
    ncclCudaContextDrop(p);
    return result;
  }
  *out = p;
  return ncclSuccess;
}

struct ncclCudaContext* ncclCudaContextCurrent() {
  CUcontext hcontext = nullptr;
  if (CUPFN(cuCtxGetCurrent) != nullptr) (void)CUPFN(cuCtxGetCurrent)(&hcontext);
  int cudaDev = -1;
  if (hcontext == nullptr) {
    (void)cudaGetDevice(&cudaDev);
  }
  std::lock_guard<std::mutex> lock(cxtListMutex);
  for (struct ncclCudaContext* p = cxtListHead; p != nullptr; p = p->next) {
    if (hcontext != nullptr && p->hcontext == hcontext) {
      std::lock_guard<std::mutex> initLock(p->initMutex);
      return p->initState == ncclCudaContext::Ready ? p : nullptr;
    }
  }
  if (cudaDev < 0) (void)cudaGetDevice(&cudaDev);
  if (cudaDev >= 0) {
    for (struct ncclCudaContext* p = cxtListHead; p != nullptr; p = p->next) {
      if (p->cudaDev != cudaDev) continue;
      std::lock_guard<std::mutex> initLock(p->initMutex);
      if (p->initState == ncclCudaContext::Ready) return p;
    }
  }
  return nullptr;
}

void ncclCudaContextDrop(struct ncclCudaContext* cxt) {
  std::unique_lock<std::mutex> lock(cxtListMutex);
  if (0 == --cxt->refCount) {
    struct ncclCudaContext** pp = &cxtListHead;
    while (*pp != cxt) pp = &(*pp)->next;
    *pp = cxt->next; // remove from list
    lock.unlock();
    const size_t remaining = cxt->commRegistry.snapshot(nullptr, 0);
    if (remaining) WARN("CommRegistry: %zu communicators still registered at context teardown", remaining);
    else INFO(NCCL_INIT, "CommRegistry: empty at context teardown");
    // Destroy resources held in cxt
    ncclNetPoolDestroy(cxt->bufferManager);
    ncclPoolDestroy(ncclBufferPages(cxt->bufferManager));
    ncclControlSlabPoolDestroy(cxt);
    if (!cxt->resourceRegistry.empty()) WARN("ResourceRegistry: remaining records at context teardown");
    else INFO(NCCL_INIT, "ResourceRegistry: empty at context teardown");
    const auto prep = cxt->bufferPreparation.snapshot();
    if (prep.requests) {
      INFO(NCCL_ALLOC, "BUFFER_PREPARE_END context=%p requests=%" PRIu64 " commits=%" PRIu64
           " cancels=%" PRIu64 " frees=%" PRIu64 " bound=%" PRIu64 " ordered=%" PRIu64
           " uncovered=%" PRIu64 " pending=%zu resident=%zu peak=%zu",
           (void*)&cxt->bufferPreparation, prep.requests, prep.commits, prep.cancels, prep.releases,
           prep.bound, prep.ordered, prep.uncovered, prep.pending, prep.resident, prep.peak);
    }
    if (cxt->bufferManager) {
      const auto s = ncclBufferSummary(cxt->bufferManager);
      INFO(NCCL_ALLOC, "BUFFER_MANAGER device=%d registered=%" PRIu64 " unregistered=%" PRIu64
           " remaining=%" PRIu64 " peakBytes=%" PRIu64 " issued=%" PRIu64 " canceled=%" PRIu64
           " released=%" PRIu64 " abandoned=%" PRIu64 " active=%" PRIu64 " peakLeaseBytes=%" PRIu64
           " errors=%" PRIu64, cxt->cudaDev, s.registered, s.unregistered, s.residentBytes, s.peakBytes,
           s.issued, s.canceled, s.released, s.abandoned, s.active, s.peakActiveBytes, s.errors);
      ncclBufferManagerDestroy(cxt->bufferManager);
    }
    if (cxt->initState == ncclCudaContext::Ready) {
      ncclStrongStreamDestruct(&cxt->launchOrder);
    } else {
      // Construction can fail between creating the stream and its event.
      if (cxt->launchOrder.liveStream) CUDACHECKIGNORE(cudaStreamDestroy(cxt->launchOrder.liveStream));
#if CUDART_VERSION >= 11030
      if (cxt->launchOrder.serialEvent) CUDACHECKIGNORE(cudaEventDestroy(cxt->launchOrder.serialEvent));
#endif
    }
    free(cxt->kernels.symMaxDynamicSmem);
    free(cxt->kernels.symMaxThreads);
    free(cxt->kernels.genMaxDynamicSmem);
    free(cxt->kernels.symConfigured);
    free(cxt->kernels.genConfigured);
    INFO(NCCL_INIT, "ContextEnv: released context %p cudaDev %d", cxt->hcontext, cxt->cudaDev);
    delete cxt;
  }
}

////////////////////////////////////////////////////////////////////////////////

ncclResult_t ncclCudaGetCapturingGraph(struct ncclCudaGraph* graph, cudaStream_t stream, int graphUsageMode) {
#if CUDART_VERSION >= 10000 // cudaStreamGetCaptureInfo
  int driver;
  NCCLCHECK(ncclCudaDriverVersion(&driver));
  if (CUDART_VERSION < 11030 || driver < 11030) {
    cudaStreamCaptureStatus status;
    CUDACHECK(cudaStreamGetCaptureInfo(stream, &status, nullptr));
#if CUDART_VERSION >= 11030
    graph->origin = nullptr;
    graph->graph = nullptr;
    graph->graphId = ULLONG_MAX;
    graph->graphUsageMode = graphUsageMode;
#endif
    if (status != cudaStreamCaptureStatusNone) {
      WARN("NCCL cannot be captured in a graph if either it wasn't built with CUDA runtime >= 11.3 or if the installed "
           "CUDA driver < R465.");
      return ncclInvalidUsage;
    }
  } else {
#if CUDART_VERSION >= 11030
    cudaStreamCaptureStatus status;
#if CUDART_VERSION >= 13000
    CUDACHECK(cudaStreamGetCaptureInfo_v3(stream, &status, &graph->graphId, &graph->graph, nullptr, nullptr, nullptr));
#else
    CUDACHECK(cudaStreamGetCaptureInfo_v2(stream, &status, &graph->graphId, &graph->graph, nullptr, nullptr));
#endif
    if (status != cudaStreamCaptureStatusActive) {
      graph->origin = nullptr;
      graph->graph = nullptr;
      graph->graphId = ULLONG_MAX;
    } else {
      graph->origin = stream;
    }
    graph->graphUsageMode = graphUsageMode;
#endif
  }
#endif
  return ncclSuccess;
}

ncclResult_t ncclCudaGraphAddDestructor(struct ncclCudaGraph graph, cudaHostFn_t fn, void* arg) {
#if CUDART_VERSION >= 11030
  cudaUserObject_t object;
  CUDACHECK(cudaUserObjectCreate(&object, arg, fn, /*initialRefcount=*/1, cudaUserObjectNoDestructorSync));
  // Hand over ownership to CUDA Graph
  CUDACHECK(cudaGraphRetainUserObject(graph.graph, object, 1, cudaGraphUserObjectMove));
  return ncclSuccess;
#else
  return ncclInvalidUsage;
#endif
}

////////////////////////////////////////////////////////////////////////////////

ncclResult_t ncclStrongStreamConstruct(struct ncclStrongStream* ss) {
  CUDACHECK(cudaStreamCreateWithFlags(&ss->liveStream, cudaStreamNonBlocking));
#if CUDART_VERSION >= 11030
  ss->everCaptured = false;
  ss->captureHead = nullptr;
  CUDACHECK(cudaEventCreateWithFlags(&ss->serialEvent, cudaEventDisableTiming));
#endif
  return ncclSuccess;
}

ncclResult_t ncclStrongStreamDestruct(struct ncclStrongStream* ss) {
  CUDACHECK(cudaStreamDestroy(ss->liveStream));
#if CUDART_VERSION >= 11030
  struct ncclStrongStreamCapture* cap = ss->captureHead;
  while (cap) {
    struct ncclStrongStreamCapture* next = cap->next;
    CUDACHECK(cudaStreamDestroy(cap->captureStream));
    free(cap);
    cap = next;
  }
  CUDACHECK(cudaEventDestroy(ss->serialEvent));
#endif
  return ncclSuccess;
}

NCCL_PARAM(LaunchRaceFatal, "LAUNCH_RACE_FATAL", 1);
constexpr char const* launchRaceFatalMsg = "Fatal: host threads racing to launch NCCL on same device.";

static thread_local char threadIdMarker;
static void* localThreadId() {
  return &threadIdMarker;
}

ncclResult_t ncclStrongStreamAcquire(struct ncclCudaGraph graph, struct ncclStrongStream* ss, bool concurrent,
                                     cudaStream_t* workStream) {
#if CUDART_VERSION >= 11030
  bool mixing = graph.graphUsageMode == 2;
  if (graph.graphId == ULLONG_MAX) {
    *workStream = ss->liveStream;
    ss->liveAcquiredBy = localThreadId();
    if (mixing && COMPILER_ATOMIC_LOAD(&ss->everCaptured, std::memory_order_relaxed)) {
      CUDACHECK(cudaStreamWaitEvent(ss->liveStream, ss->serialEvent, 0));
    }
  } else {
    bool firstCapture = !ss->everCaptured;
    COMPILER_ATOMIC_STORE(&ss->everCaptured, true, std::memory_order_relaxed);

    ncclResult_t ret = ncclSuccess;
    std::unique_lock<std::mutex> lock(ss->mutex, std::defer_lock);
    if (concurrent) lock.lock();

    // Look for capture in our list of active captures.
    struct ncclStrongStreamCapture** pcap = &ss->captureHead;
    struct ncclStrongStreamCapture* cap;
    struct ncclStrongStreamCapture* spare = nullptr;
    while (*pcap != nullptr) {
      cap = *pcap;
      if (cap->graphId == graph.graphId) {
        // Capture node already exists.
        *workStream = cap->captureStream;
        cap->acquiredBy = localThreadId();
        return ncclSuccess;
      } else {
        cudaStreamCaptureStatus status;
        CUDACHECKGOTO(cudaStreamIsCapturing(cap->captureStream, &status), ret, do_unlock);
        if (status == cudaStreamCaptureStatusActive) {
          pcap = &cap->next; // Active capture doesn't match, on to next.
        } else {
          // Capture no longer active
          *pcap = cap->next; // Remove from current list
          if (spare == nullptr) {
            // Keep one spare to reuse below.
            spare = cap;
          } else {
            cudaStreamDestroy(cap->captureStream);
            free(cap);
          }
        }
      }
    }
    // No matching capture, need a new entry.
    cap = spare;
    if (cap == nullptr) {
      cap = (struct ncclStrongStreamCapture*)calloc(1, sizeof(struct ncclStrongStreamCapture));
      CUDACHECKGOTO(cudaStreamCreateWithFlags(&cap->captureStream, cudaStreamNonBlocking), ret, do_unlock);
    }
    cap->graphId = graph.graphId;
    cap->acquiredBy = localThreadId();
    // Push to capturing list.
    cap->next = ss->captureHead;
    ss->captureHead = cap;

  do_unlock:
    if (concurrent) lock.unlock();
    if (ret != ncclSuccess) return ret;

    *workStream = cap->captureStream;

    // Bring captureStream into the graph but without any dependencies.
    cudaEvent_t scratch;
    CUDACHECK(cudaEventCreateWithFlags(&scratch, cudaEventDisableTiming));
    CUDACHECK(cudaEventRecord(scratch, graph.origin));
    CUDACHECK(cudaStreamWaitEvent(cap->captureStream, scratch, 0));
    CUDACHECK(cudaEventDestroy(scratch));
#if CUDART_VERSION >= 13000
    CUDACHECK(cudaStreamUpdateCaptureDependencies_v2(cap->captureStream, nullptr, nullptr, 0,
                                                     cudaStreamSetCaptureDependencies));
#else
    CUDACHECK(cudaStreamUpdateCaptureDependencies(cap->captureStream, nullptr, 0, cudaStreamSetCaptureDependencies));
#endif

    if (mixing && firstCapture) {
      CUDACHECK(cudaEventRecord(ss->serialEvent, ss->liveStream));
    }
    if (mixing) {
      // First dependency is to wait on serialEvent
      CUDACHECK(cudaStreamWaitEvent(cap->captureStream, ss->serialEvent, cudaEventWaitExternal));
    }
  }
#endif
  return ncclSuccess;
}

ncclResult_t ncclStrongStreamAcquiredWorkStream(struct ncclCudaGraph graph, struct ncclStrongStream* ss,
                                                bool concurrent, cudaStream_t* workStream) {
#if CUDART_VERSION >= 11030
  if (graph.graphId == ULLONG_MAX) {
    *workStream = ss->liveStream;
  } else {
    std::unique_lock<std::mutex> lock(ss->mutex, std::defer_lock);
    if (concurrent) lock.lock();
    struct ncclStrongStreamCapture* cap = ss->captureHead;
    while (cap->graphId != graph.graphId) cap = cap->next;
    *workStream = cap->captureStream;
  }
#else
  *workStream = ss->liveStream
#endif
  return ncclSuccess;
}

// Add `event` as a record node on `stream` with stream's current capture frontier
// as explicit dependencies. If updateFrontier is true, advance stream's capture
// pointer to that node (needed for captureStream so subsequent NCCL work on the
// same stream depends on the record). For the graph origin stream pass false —
// the origin's frontier must not be modified or nodes captured on it after NCCL
// will get unexpected topology that breaks cudaGraphExecUpdate.
#if CUDART_VERSION >= 11030
static ncclResult_t recordEventOnStream(struct ncclCudaGraph graph, cudaEvent_t event, cudaStream_t stream,
                                        bool updateFrontier) {
  cudaGraphNode_t recordNode;
  CUDACHECK(cudaGraphAddEventRecordNode(&recordNode, graph.graph, nullptr, 0, event));

  cudaStreamCaptureStatus status;
  cudaGraphNode_t const* nodes;
  size_t count = 0;
#if CUDART_VERSION >= 13000
  cudaError_t res = cudaStreamGetCaptureInfo_v3(stream, &status, nullptr, nullptr, &nodes, nullptr, &count);
#else
  cudaError_t res = cudaStreamGetCaptureInfo_v2(stream, &status, nullptr, nullptr, &nodes, &count);
#endif

#if CUDART_VERSION >= 12030
  if (res == cudaErrorLossyQuery) {
    cudaGraphEdgeData const* edges;
    CUDACHECK(cudaStreamGetCaptureInfo_v3(stream, &status, nullptr, nullptr, &nodes, &edges, &count));
    for (int i = 0; i < (int)count; i++) {
      CUDACHECK(cudaGraphAddDependencies_v2(graph.graph, &nodes[i], &recordNode, &edges[i], 1));
    }
  }
#else
  if (false) {
  }
#endif
  else {
    CUDACHECK(res);
    for (int i = 0; i < (int)count; i++) {
#if CUDART_VERSION >= 13000
      CUDACHECK(cudaGraphAddDependencies_v2(graph.graph, &nodes[i], &recordNode, nullptr, 1));
#else
      CUDACHECK(cudaGraphAddDependencies(graph.graph, &nodes[i], &recordNode, 1));
#endif
    }
  }

  if (updateFrontier) {
#if CUDART_VERSION >= 13000
    CUDACHECK(cudaStreamUpdateCaptureDependencies_v2(stream, &recordNode, nullptr, 1,
                                                     cudaStreamSetCaptureDependencies));
#else
    CUDACHECK(cudaStreamUpdateCaptureDependencies(stream, &recordNode, 1, cudaStreamSetCaptureDependencies));
#endif
  }
  return ncclSuccess;
}
#endif

ncclResult_t ncclStrongStreamRelease(struct ncclCudaGraph graph, struct ncclStrongStream* ss, bool concurrent) {
#if CUDART_VERSION >= 11030
  bool mixing = graph.graphUsageMode == 2;
  if (mixing) {
    if (graph.graphId == ULLONG_MAX) {
      if (COMPILER_ATOMIC_LOAD(&ss->everCaptured, std::memory_order_relaxed)) {
        CUDACHECK(cudaEventRecord(ss->serialEvent, ss->liveStream));
      }
      if (ss->liveAcquiredBy != localThreadId() && ncclParamLaunchRaceFatal()) {
        WARN("%s", launchRaceFatalMsg);
        return ncclInvalidUsage;
      }
    } else {
      std::unique_lock<std::mutex> lock(ss->mutex, std::defer_lock);
      if (concurrent) lock.lock();
      struct ncclStrongStreamCapture* cap = ss->captureHead;
      while (cap->graphId != graph.graphId) cap = cap->next;
      if (concurrent) lock.unlock();

      NCCLCHECK(recordEventOnStream(graph, ss->serialEvent, cap->captureStream, /*updateFrontier=*/true));

      if (cap->acquiredBy != localThreadId() && ncclParamLaunchRaceFatal()) {
        WARN("%s", launchRaceFatalMsg);
        return ncclInvalidUsage;
      }
    }
  }
#endif
  return ncclSuccess;
}

// Record `event` on `stream` as a graph node with the stream's current capture
// frontier as dependencies. Used when GRAPH_STREAM_ORDERING=0 to serialize
// collectives across graph launches without an ss-owned captureStream.
ncclResult_t ncclCudaGraphRecordEvent(struct ncclCudaGraph graph, cudaEvent_t event, cudaStream_t stream) {
#if CUDART_VERSION >= 11030
  if (graph.graphId != ULLONG_MAX) {
    NCCLCHECK(recordEventOnStream(graph, event, stream, /*updateFrontier=*/false));
  }
#endif
  return ncclSuccess;
}

ncclResult_t ncclStreamWaitStream(cudaStream_t a, cudaStream_t b, cudaEvent_t scratchEvent) {
  CUDACHECK(cudaEventRecord(scratchEvent, b));
  CUDACHECK(cudaStreamWaitEvent(a, scratchEvent, 0));
  return ncclSuccess;
}

ncclResult_t ncclStreamAdvanceToEvent(struct ncclCudaGraph g, cudaStream_t s, cudaEvent_t e) {
  ncclResult_t ret = ncclSuccess;
  cudaStream_t tmp = nullptr;
  if (g.graphId == ULLONG_MAX) {
    CUDACHECK(cudaStreamWaitEvent(s, e, 0));
  } else {
    cudaStreamCaptureStatus status;
    cudaGraphNode_t const* nodes;
    size_t count = 0;
    cudaError_t res;
    CUDACHECK(cudaStreamCreateWithFlags(&tmp, cudaStreamNonBlocking));
    // From here on, every failure must destroy the temporary stream.
    CUDACHECKGOTO(cudaStreamWaitEvent(tmp, e, 0), ret, fail);

#if CUDART_VERSION >= 13000
    res = cudaStreamGetCaptureInfo_v3(tmp, &status, nullptr, nullptr, &nodes, nullptr, &count);
#else
    res = cudaStreamGetCaptureInfo_v2(tmp, &status, nullptr, nullptr, &nodes, &count);
#endif

#if CUDART_VERSION >= 12030
    if (res == cudaErrorLossyQuery) {
      // CUDA is telling us the dependencies have edge annotations.
      cudaGraphEdgeData const* edges;
      CUDACHECKGOTO(cudaStreamGetCaptureInfo_v3(tmp, &status, nullptr, nullptr, &nodes, &edges, &count), ret, fail);
      CUDACHECKGOTO(cudaStreamUpdateCaptureDependencies_v2(s, (cudaGraphNode_t*)nodes, edges, count,
                                                           cudaStreamSetCaptureDependencies),
                    ret, fail);
    }
#else
    if (false) {
    }
#endif
    else {
      CUDACHECKGOTO(res /* = cudaStreamGetCaptureInfo_v2(...)*/, ret, fail);
#if CUDART_VERSION >= 13000
      CUDACHECKGOTO(cudaStreamUpdateCaptureDependencies_v2(s, (cudaGraphNode_t*)nodes, nullptr, count,
                                                           cudaStreamSetCaptureDependencies),
                    ret, fail);
#else
      CUDACHECKGOTO(cudaStreamUpdateCaptureDependencies(s, (cudaGraphNode_t*)nodes, count,
                                                        cudaStreamSetCaptureDependencies),
                    ret, fail);
#endif
    }
  }
  if (tmp) CUDACHECK(cudaStreamDestroy(tmp));
exit:
  return ret;
fail:
  if (tmp) (void)cudaStreamDestroy(tmp);
  goto exit;
}

ncclResult_t ncclStrongStreamSynchronize(struct ncclStrongStream* ss) {
#if CUDART_VERSION >= 11030
  CUDACHECK(cudaStreamWaitEvent(ss->liveStream, ss->serialEvent, 0));
#endif
  CUDACHECK(cudaStreamSynchronize(ss->liveStream));
  return ncclSuccess;
}
