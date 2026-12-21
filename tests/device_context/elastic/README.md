# Elastic buffer pool workload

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
to graph. Run burst before group in a separate process to test growth without
prior grouped submissions.

Every validation round uses a new data pattern derived from rank, communicator,
phase, and element index. The warmup, timed, and bandwidth batches each use
their own pattern. All output elements are checked after each batch outside
the timed interval. A successful process prints a PASS line after teardown.

## Measurements

* `bytes_delta` on init, first, warm, timing, bw, capture, and destroy rows
  comes from synchronized device memory snapshots relative to the state after
  application buffers, streams, and events were created. These observations
  include CUDA and other allocations and can miss transient peaks. Collect
  library allocation records separately for physical buffer attribution.
* `first_one` gives the first synchronized wall time per domain in serial stages.
  `first` gives the first full batch time for each stage. A first observation
  includes any new paths encountered at that point. It cannot isolate expansion
  cost without a matched control.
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

Ordinary communicators in one Fabric slot share the endpoint directory,
allocator and proxy service. Each has its own execution streams, events,
logical connectors and data ranges. Explicit resource-sharing children
keep the parent execution group. A shared control page allocates different
offsets for each direct interprocess cuMem write connector.

Run the same workload with SHIFT=0 and SHIFT=1, then check concurrent
kernel activity in a separate profiling run. Compare overlapping time and
batch completion against upstream and the ordered baseline. Run the
`independent` mode of `run_correctness.py` to check pointer isolation,
shared parent execution and lifetime. Match the internal test build's
`NCCL_P2P_CREDITS` definition to the linked static library.

## Enabling ordered elastic staging

The earlier FIFO and alias policies require shared execution. To reproduce
them, set `NCCL_FABRIC_LEGACY_ORDER=1` on every rank before initialization.
Leave this option unset to test independent execution with private data.
The ordered pool options alone cannot enable cross-domain data aliases.


Set both `NCCL_DEVICE_POOL=1` and `NCCL_ELASTIC_POOL=1` on all ranks.
For a control set only `NCCL_ELASTIC_POOL=0` on the same build. The
experimental path requires Linux, CUDA VMM, the built-in IB transport,
runtime connection and an eligible ordered local GDR FIFO. It requires
neither P2P credit kernels nor special group names. To isolate the
mechanism choose Ring and Simple and disable PXN and graph user registration.
Also test automatic selection without these overrides.

Each ordered direction, channel, producer and peer role starts with one
complete FIFO. Up to 256 FIFO positions are reserved in virtual address
space per eligible lane. This ceiling limits address space and carries
no promise of that much physical memory. A grouped plan supplies the
smaller of the distinct stream and connector counts as a prefetch bound.
Outside grouped planning, the proxy can signal contention when another
stream still owns the base FIFO. A GPU-complete transfer still awaiting
network retirement can queue without requesting growth.

A worker maps additional backing and registers it for each requesting
network connection. The proxy can select a ready slice before issuing
credit or posting a receive. The original ordered queue handles a miss,
a failed preparation or a saturated bank. Repeated requests at the same
failed width are suppressed. Growth does not release the strong stream
or change how many independent fabric slots exist. One lane can have
multiple live NIC operations even if GPU kernels execute serially.
Physical slices remain resident until their lane is destroyed. Different
fabric slots have independent pools. User buffers, LL, LL128 and
device-initiated network paths do not borrow these extra slices.

For a separate diagnostic, set `NCCL_DEBUG=INFO` and
`NCCL_DEBUG_SUBSYS=ALLOC`, keep a complete NCCL log per rank, and run:

```sh
python3 tests/device_context/elastic/audit.py --require-growth "$RUN"/nccl*.log
```

Use `--no-growth` with an ordered control. The report counts actual
backing bytes over lane lifetimes, worker tasks and peak simultaneous
proxy leases per lane. Growth bytes are cumulative allocation traffic.
They equal additional residency only while all observed lanes remain
live. Workspace and CUDA runtime memory are measured separately by
the benchmark. Collect production timings with diagnostics disabled.
