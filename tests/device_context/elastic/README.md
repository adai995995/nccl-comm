# Multi-communicator submission workload

This standalone AllReduce driver uses two GPU hosts and one process per GPU.
Every process takes part in every round. No MPI, CUDA compiler, local package
manager, or library-private headers are required. Use a build with CUDA Graph
support and a fresh shared output directory for every run.

```sh
c++ -O3 -std=c++17 -pthread -I"$CUDA_HOME/include" -I"$NCCL_HOME/include" \
  bench.cc -L"$CUDA_HOME/lib64" -L"$NCCL_HOME/lib" -lnccl -lcudart -o bench
export LD_LIBRARY_PATH="$NCCL_HOME/lib:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export PHASES=alt,group2,group4,burst,back
./bench "$SHARED_DIR" "$RANK" 8 2 4 1 100 256 2 both 8192
```

Launch one copy per rank with these positional arguments.

| Argument | Meaning |
|---|---|
| DIR | Shared writable path for rendezvous and one CSV per rank |
| RANK | Global rank, host 0 first |
| LOCAL | GPU processes per host, 1 through 8. GPU index is RANK modulo LOCAL |
| WIDTH | Participating GPUs per host in each communicator, a divisor of LOCAL |
| GROUPS | Number of live communicators on each GPU, 1 through 16 |
| SHIFT | Remote subgroup rotation per domain, from 0 to LOCAL/WIDTH minus one |
| WARM ITERS CHECKS | Warmup rounds, timing rounds, and changed-input validation rounds per stage |
| MODE | eager, graph, or both |
| KiB ... | One or more distinct AllReduce payload sizes, each at most 262144 KiB |

Each host is partitioned into LOCAL/WIDTH contiguous subgroups. In domain
`g`, subgroup `i` on host 0 pairs with subgroup `(i + g * SHIFT) % (LOCAL/WIDTH)`
on host 1. The logical rank within each communicator stays fixed. With SHIFT=1
and at least GROUPS subgroups, the physical remote membership changes every
time. SHIFT=0 is a control with constant membership. Verify the selected
transport and connector eligibility in separate diagnostics.

## Reading a run

All domains, application tensors, and CUDA timing events exist before the
first measured AllReduce. The default sequence is `alt,group,burst,back`.
A numeric suffix selects a prefix of the live domains, so `group2,group4`
raises submission width while membership and application tensors stay fixed.
Keep stage names unique. Each rank uses one stream per domain.

* `alt` and `back` drain each stream before submitting the next domain.
* `group` uses a single NCCL group with one AllReduce per participating domain.
* `burst` submits individual calls consecutively without a wait between domains.

All modes drain the participating streams at round boundaries. Independent
graphs are captured once per domain and size, then replayed across phases.
Replay skips `group` because graph launches have no common NCCL group call.
Graph-only runs prime connections with eager calls before capture. For a cold
start use a fresh eager process and put the desired size first. Capacity can
persist between stages and sizes, including across the transition from eager
to graph. Run burst before group in a separate process to check for
order effects.

Every validation round uses a new data pattern derived from rank, communicator,
phase, and element index. The warmup, timed, and bandwidth batches each use
their own pattern. All output elements are checked after each batch outside
the timed interval. A successful process prints a PASS line after teardown.

## Optional overlap capture

Link `gpu_audit.cc` into a separate copy of the driver with CUPTI headers
and `-lcupti`. Set `GPU_AUDIT_FILE` to a new path per process. Collect
concurrent kernel activity only in these short diagnostic runs. Check for
dropped or invalid records and count intersecting device intervals during
the timed phase on each GPU. Keep uninstrumented runs for latency and bandwidth.

## Measurements

* The `init` row has two host-clock readings. `submit_us` ends at return
  from `ncclCommInitRank` and `us` ends after device synchronization.
  Both exclude unique-ID generation, exchange, rank alignment and memory sampling.
  Compare the slowest rank at each communicator index across builds.

* `bytes_delta` on init, first, warm, timing, bw, capture, and destroy rows
  comes from synchronized device memory snapshots relative to the state after
  application buffers, streams, and events were created. These observations
  include CUDA and other allocations and can miss transient peaks. Collect
  library allocation records separately for physical buffer attribution.
* `first_one` gives the first synchronized wall time per domain in serial stages.
  `first` gives the first full batch time for each stage. A first observation
  includes any new paths encountered at that point. Use a matched control to separate
  setup cost from steady execution.
* `stream` gives elapsed CUDA event time in microseconds on each domain stream.
  It includes queuing and dependencies. Grouped markers surround the common
  submission. Their host submit field is -1 because only a batch cost exists.
  `batch` gives synchronized wall time and total host submission time per round.
  Match ranks by round and domain before computing percentiles.
* `bw` measures a separate block without event recording. Divide payload bytes
  times active domains times rounds by the slowest rank's elapsed seconds for
  aggregate algorithm throughput. Multiply by `2 - 1/WIDTH` for equivalent
  AllReduce bus bandwidth. This includes the selected drain policy.
* `timing` carries the local monotonic start and end in nanoseconds to correlate
  independent kernel activity traces. Multiple streams and overlapping event
  envelopes alone do not establish concurrent kernel execution. For a separate
  profiling run, use the fraction of device busy time with two or more active
  NCCL kernels. Track proxy or NIC progress separately.

## Checking independent execution

Ordinary communicators use independent execution streams, events, proxy
services, connector controls and data ranges. Explicit sharing children
keep the parent execution group. A CUDA context provides the common page
directory. Eligible direct interprocess cuMem writes pack each connector's
private control header into a separate offset on a context-owned page.

Compare `SHIFT=0` and `SHIFT=1` with at least two subgroups. Keep the same
host launch order across ranks. Compare batch completion against upstream
and the preceding build. Collect kernel activity separately to measure
actual overlap. The [independent test](../README.md#independent-communicators)
checks isolation, explicit parent sharing and lifetime.

## Optional NET staging

Set `NCCL_DEVICE_POOL=1` on all ranks to exercise eligible GDR Ring SIMPLE
FIFOs. Each live connector keeps its own full-size FIFO and registration.
The context can reuse an idle physical page of the same direction and size
after closing the previous connection and deregistering its memory. The
last communicator releases cached pages at context teardown.

Use `NCCL_DEVICE_POOL=0` in a fresh process as a control. Both runs use
independent progress and the same native protocol sizes. The stages in
this benchmark keep all communicators live. Varying submission width tests
concurrency, while the [integration test](../integrated/README.md) covers
teardown and recreation.
