# NET shared buffer allocation and latency checks

Use idle Linux GPUs with a normal NCCL build. This test creates independent
communicators, allocates the test tensors before measuring memory, and checks
every output element after the first transfer, the steady loop and each burst.
Use the same binary to test alternating, overlapping and graph-replayed operations.
Each communicator has its own nonblocking stream and input/output buffers.

## Build

```sh
export CUDA_HOME=/usr/local/cuda
export LD_LIBRARY_PATH="$PWD/build/lib:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
g++ -O2 -std=c++17 tests/device_context/net_shared.cc -Ibuild/include -I"$CUDA_HOME/include" \
  -Lbuild/lib -L"$CUDA_HOME/lib64" -lnccl -lcudart -lpthread -o build/net_shared
```

## Reproduce

Create an empty private directory on a shared filesystem for each launch.
Set `RUN_DIR` to its absolute path, `MASTER_IPV4` to a reachable private address
on node zero and `PORT` to an unused TCP port on that interface. Use an isolated
job network. The control socket provides synchronization only. The shared
directory briefly contains NCCL bootstrap IDs. All ranks must see the same
directory. Select the appropriate network interface on both nodes if needed.

Run the following in Bash on both nodes with `NODE` set to 0 or 1. For the
single-node case use `NODE=0` and adjust the settings as described below.
Allow one process per GPU. Avoid other jobs on those devices.

```bash
export NCCL_CUMEM_ENABLE=0 NCCL_NVLS_ENABLE=0 NCCL_NET_SHARED_BUFFERS=1
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET,ALLOC
export NCCL_RAS_ENABLE=0
NODES=2
LOCAL=8
FULL=1
HALF=0
OP=pair
umask 077
pids=()
for ((i=0; i<LOCAL; ++i)); do
  r=$((NODE*LOCAL+i))
  build/net_shared "$RUN_DIR" "$r" "$((NODES*LOCAL))" "$LOCAL" "$FULL" "$HALF" \
    "$OP" 8192 400 2048 "$MASTER_IPV4" "$PORT" 128 >"$RUN_DIR/out$r.log" 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p" || exit 1; done
```

After all ranks exit, run the checker once. Each case requires a new directory.

| Case | Settings | Check |
|---|---|---|
| Shared device storage | Two nodes with GDR, paired full-duplex sends and receives | `python3 tests/device_context/check_net_shared.py "$RUN_DIR" 16 gdr` |
| Unused preallocation | One node, `NODES=1 FULL=4 HALF=1 OP=allreduce` | `python3 tests/device_context/check_net_shared.py "$RUN_DIR" 8 unused` |
| Pinned host storage | Two nodes with `NCCL_NET_GDR_LEVEL=LOC NCCL_PXN_DISABLE=1` | `python3 tests/device_context/check_net_shared.py "$RUN_DIR" 16 host` |

For cuMem with eager connection setup, set `NCCL_CUMEM_ENABLE=1 NCCL_RUNTIME_CONNECT=0`.
For automatic policy controls, unset the overrides for cuMem, NVLS, shared
buffers and runtime connect. Legacy configurations with eager setup exercise
the initialization path even if no later connector requires shared storage.

## Independent streams and CUDA Graph

The executable accepts the following arguments. The four trailing parameters
default to 64, 1, 0 and 0 respectively.

```text
net_shared DIR RANK NRANKS LOCAL_RANKS WORLD_COMMS HALF OP KIB WARMUP ITERS MASTER_IPV4 PORT [BURST [WIDTH [GRAPH [RAMP]]]]
```

- `WORLD_COMMS` creates 1 to 64 independent full communicators. Set `HALF=1`
  to add two disjoint half-size groups with each rank in one of them.
  `OP` accepts `allreduce`, `pair`, `mixed`, `allgather`, `reducescatter`,
  `broadcast`, `reduce`, `gather`, `scatter` and `alltoall`. Pair mode
  requires even group sizes. For the gather and scatter families and
  AlltoAll, KIB specifies the full tensor size, and the float count must
  be divisible by each group size. Rooted operations vary the root by
  domain. Only the root checks output for Gather and Reduce. `mixed` sends 4 KiB, 1 MiB and
  128 KiB AllReduces (skipping sizes at least KIB), then a KIB-sized
  AllReduce. Each result has its own output range. This is a correctness
  check. Its batch timings are unsuitable for single-operation comparisons.
- `WIDTH` selects how many communicators are submitted before waiting on any
  stream. All groups remain alive. For example, compare fresh launches with
  `WORLD_COMMS=4 HALF=0` using widths 1, 2 and 4 at fixed message size.
- `GRAPH=1` captures each communicator separately after one eager activation.
  The first measured wave, warmup, steady and burst phases then replay graphs.
  Cycle through both modes with identical communicator counts and widths.
  This does not test capture before first use.
- `RAMP=1` replaces the cold fixed-width sweep with widths from 1 through
  WIDTH and back to 1 in one process. Each level records `ramp_first` and
  optionally `ramp_burst` on the first WIDTH-at-that-level communicators.
  The normal warmup and steady phases then use the requested maximum width.
  After destroying any graphs, this mode closes communicators oldest first.
  Each `survivor` row verifies a new eager transfer on the last communicator
  after an earlier communicator closes. Use separate fixed-width launches for
  cold comparisons. A ramp retains the memory allocated at its widest point.
- For collective FIFO comparisons use `OP=allreduce` and automatic routing.
  Unset the path overrides from the shared send/receive example, including
  `NCCL_CUMEM_ENABLE`, `NCCL_NVLS_ENABLE` and `NCCL_NET_SHARED_BUFFERS`.
  Compare the baseline and candidate using the same configuration.

## Timing and accounting

Use `NCCL_DEBUG=WARN` without allocation logging for timing. Alternate
both versions on the same machines. Use independent fresh processes to sample
first use. Keep the same number of active communicators, peer mapping, stream
order and message size. KIB is per rank. Warmup and steady counts are in
waves. Set BURST to zero to skip the bandwidth phase.

- `init` measures each communicator after the unique ID exchange.
- `first` includes connection work triggered by each initial operation.
  This stage always runs one communicator at a time. CSV fields `width` and
  `graph` identify the requested configuration except for ramp and survivor
  rows, which use the actual width and replay mode.
- `capture` records the memory snapshot after optional graph instantiation.
  Specifying WIDTH enables a `first_batch` pass before warmup at the chosen
  width. All results are checked after each wave of this pass.
- `steady` rotates across communicators, submitting a wave from local index
  `(iteration * WIDTH) % (WORLD_COMMS + HALF)` and wrapping as needed. The
  `comm` and `nranks` columns identify the first domain of a wave.
  `wall_us` measures whole-wave completion. Use width 1 for per-operation
  latency. At larger widths report the latency of a wave without dividing by
  width. Take the slowest participating rank before computing percentiles.
- `burst` interleaves BURST operations per selected communicator and waits once
  on each stream at the end. For full-communicator AllReduce, aggregate
  algorithm bandwidth per rank in GB/s is
  `KIB * 1024 * BURST * WIDTH / (1000 * max_rank_wall_us)`. For pair mode
  at width 1, use the slower endpoint and count one direction per GPU.
  Both `burst` and `first_batch` advance by WIDTH until every domain has
  participated, wrapping around to fill the final wave when necessary.
  The `iteration` column in these rows gives the per-stream operation count.
- `submit_us` spans host submission including intermediate event records.
  `gpu_us` is the longest stream event interval. `event_sum_us` sums the
  intervals, while `event_span_us` covers the earliest start to the latest
  finish. Event windows can include dispatch and wait time. Their overlap
  alone does not prove concurrent kernel execution.
- `bytes_delta` is relative to the state after application buffers are ready.
  Steady rows share one post-loop snapshot. No logging, memory query or
  control-socket barrier runs inside the timed loop. Verify every output
  element after the first activation, steady loop and each burst using
  distinct inputs across phases and communicators. Graphs are destroyed
  before the per-communicator `destroy` measurements.

## Unified context pool

Use an unmodified upstream library for the baseline. Use the same build
toolchain, devices, benchmark executable, inputs and environment for both
libraries. Set `NCCL_DEVICE_POOL=1` on the experimental build. Keep runtime
connection setup enabled. Test the default transport selection first.

Use a separate diagnostic process for each configuration. Select one GPU
per process and save both stdout and stderr in the same per-rank file.
Do not redirect NCCL logs away from the program's steady markers.

```sh
export NCCL_DEVICE_POOL=1 NCCL_RUNTIME_CONNECT=1
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET,ALLOC,TUNING,COLL
export NCCL_DEVICE_POOL_TRACE=1 NCCL_BUFFER_MANAGER=1 NCCL_NET_PROTOCOL_TRACE=1
```

For isolated NET testing use working IB devices, cuMem, GPUDirect RDMA,
dedicated index-zero collective connectors and a local host proxy. On
hardware supporting a local IB loopback test, the settings below force NET
on one host. Verify the selected provider and routes. This run does not
measure inter-node performance.

```sh
export NCCL_NET=IB NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=1
export NCCL_PXN_DISABLE=1 NCCL_NVLS_ENABLE=0 NCCL_NET_GDR_LEVEL=SYS
export NCCL_ALGO=Ring NCCL_PROTO=Simple
```

Launch AllReduce with four live communicators, initially at width one.
Run independent processes for widths two and four. Test graph registration
at its default setting and with `NCCL_GRAPH_REGISTER=0`. The registered
user-buffer path can bypass staging on every replay. A ramp run increases
then decreases width. Check the high-water mark while all communicators are
still alive. The first wide wave includes any initial capacity miss.

```sh
python3 tests/device_context/check_pool_trace.py --require comm --steady "$RUN_DIR"/out*.log
python3 tests/device_context/check_net_shared.py "$RUN_DIR" "$((NODES*LOCAL))" pools --reuse
python3 tests/device_context/check_buffer_prepare.py "$RUN_DIR"/out*.log
python3 tests/device_context/check_buffer_manager.py "$RUN_DIR/out0.log"
```

Use `--require comm` or `--reuse` only when actual cross-communicator
handoffs are expected. `--steady` requires physical leases and zero new
slabs or MR views in the marked interval. Run without that option to
quantify late growth, graph bypass or a new demand peak. Never infer a
post-completion handoff from CUDA timestamps alone.

## Deferred private buffers

Use an empty shared job directory and the per-rank launcher above, replacing
the benchmark invocation with the following commands. Run with one process
per GPU and a normal P2P + NET/IB path. Leave the allocation policy at its
defaults. Set LL128 to 1 only on systems supporting that protocol.

```sh
unset NCCL_DEVICE_POOL NCCL_P2P_SIMPLE_DEFER NCCL_NET_SEND_POOL NCCL_NET_PROTOCOL_DEFER
unset NCCL_NET_SHARED_BUFFERS NCCL_P2P_DISABLE NCCL_SHM_DISABLE
export NCCL_RUNTIME_CONNECT=1 NCCL_CUMEM_ENABLE=1 NCCL_PXN_DISABLE=1
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET,P2P,ALLOC
build/net_shared --private-switch "$RUN_DIR" "$RANK" "$NRANKS" "$LOCAL" \
  "$MASTER_IPV4" "$PORT" "${LL128:-0}" >"$RUN_DIR/out$RANK.log" 2>&1
```

This is a correctness test. It fixes Ring and selects LL for AllReduce,
SIMPLE for AllGather and optionally LL128 for ReduceScatter. Graph buffer
registration is disabled to exercise staging. Both communicators start
with LL. The first requests SIMPLE eagerly and the second during capture.
Each wave changes the data and checks every element. The test replays the
old LL graph after the protocol change and replays the SIMPLE graph after
the first communicator is destroyed. Require a PASS from every rank.
Inspect per-rank allocation logs at the PRIVATE markers to confirm the
intended links deferred SIMPLE and prepared it once. Data checks alone
cannot distinguish an eager fallback from a deferred allocation.

## Protocol and transport changes

Use the same per-rank launcher with either argument list below. For the first
test allow automatic protocol selection. Check `NET_PROTOCOL`, `P2P_DATA`
and tuning records to see which sizes exercised different protocols.
The test varies the input seed between waves, submits different sizes both
separately and inside a group, captures the medium transfer before its
first eager execution, replays after other operations and verifies the
surviving communicator after teardown.

```sh
unset NCCL_PROTO
build/net_shared --protocol-switch "$RUN_DIR" "$RANK" "$NRANKS" "$LOCAL" 3 \
  "$MASTER_IPV4" "$PORT" 1 4 4096 131072
# After all ranks exit on a run using at least two pooled NET protocols
python3 tests/device_context/check_pool_trace.py --require protocol "$RUN_DIR"/out*.log
```

For direct P2P repeat the switch test with P2P enabled, with and without
`NCCL_P2P_READ_ENABLE=1`. Inspect deferred masks and pointer additions
in the log. Pure direct P2P does not issue dynamic operation leases.

The transport test uses two local reduction groups in succession and a
full-world gather communicator kept alive across both. Set the last
argument to the size of one local reduction group. Use a new launch
environment without the NET forcing settings. On NVLS-capable hosts with
a supported topology, try the following.

```sh
export NCCL_NVLS_ENABLE=1 NCCL_GRAPH_REGISTER=0 NCCL_PROTO=Simple
export NCCL_ALGO='allreduce:nvls;allgather:ring'
export NCCL_P2P_USE_CUDA_MEMCPY=1
build/net_shared --transport-switch "$RUN_DIR" "$RANK" "$NRANKS" "$LOCAL" \
  "$MASTER_IPV4" "$PORT" 1 32768 "$LOCAL"
# After all ranks exit
python3 tests/device_context/check_pool_trace.py --require transport "$RUN_DIR"/out*.log
```

A single-host run can cover NVLS and P2P copy staging. A network edge
requires suitable routing. Check `uses` and `transitions` for each rank.
An NVLS transition requires an actual unbind. A dedicated CE staging
area is independent of its destination FIFO. Holding two live multicast
views continues to require two disjoint ranges.

To check overlap of communicator lifetimes, repeat with Ring on both
collectives and use a topology with both IB and copy-engine edges.
The `--require live_comm` check looks for the same quantum being
returned and obtained by A, B and then A again. The `live_transport`
variant additionally requires the returning A to use a different transport
from B. Each communicator in the test has a fresh unique ID. A simple
transfer from a destroyed communicator does not pass this check.

## Reading the audit

- `grow` creates a physical slab. `create_ns` measures handle creation
  and `map_ns` includes access configuration. Count each slab once.
- `view` and `unview` identify a registration domain. `reg_ns` includes
  DMA-BUF export where used. Several views can cover the same allocation.
- `take`, `use` and `return` identify a physical range by slab ID,
  offset and generation. `wait_ns` is queued proxy wait until polling
  obtains a lease. Driver work and waiting can overlap. Do not sum these
  values as operator latency.
- The checker validates the range bounds, live overlap, publication and
  release, MR direction and final destruction in one context lifetime.
  Reuse counters count new leases intersecting previously returned bytes,
  not extra bytes saved. Peak logical lease bytes exclude unused rounding.
  Measure whole-device changes with the benchmark CSV in separate runs.
  Legacy footprint rows describe fixed pages only.

## Physical range pooling measurements

One eight-GPU H20D host, one process per GPU. Each cell compares upstream
NCCL v2.32.6-1 (ad2d192c) with the context pool enabled. The test uses four
live independent communicators and FP32 AllReduce, with 400 warmup waves,
2,048 separately timed waves and a burst of 128. Entries are medians of
three fresh launches. Memory is the median device delta after the steady
loop. Times measure a whole wave on the slowest rank. The last column is
aggregate bus bandwidth per GPU, including the AllReduce bus factor.

| Selection and submission | MiB/GPU | First wave ms | P50 us | P99 us | GB/s |
|---|---:|---:|---:|---:|---:|
| Automatic, 4 MiB alternating | 2344 / 1416 | 0.21 / 0.18 | 72.13 / 69.23 | 80.56 / 77.55 | 141.19 / 140.75 |
| Automatic, 16 MiB alternating | 2344 / 1416 | 0.25 / 0.21 | 137.70 / 137.29 | 156.26 / 152.55 | 239.17 / 238.92 |
| Automatic, 16 MiB four streams | 2344 / 1416 | 0.47 / 0.63 | 352.08 / 353.26 | 368.98 / 363.67 | 371.66 / 374.51 |
| IB only, automatic tuning, 4 MiB alternating | 824 / 422 | 0.52 / 0.63 | 633.32 / 788.42 | 689.94 / 839.90 | 12.27 / 9.63 |
| IB Ring SIMPLE, 16 MiB four streams | 824 / 512 | 2.76 / 6.59 | 2849.58 / 2851.68 | 3138.26 / 3159.86 | 41.78 / 42.47 |

The first wave follows one activation per communicator. Initial expansion
can delay the first overlap. The automatic 4 MiB case selected 16 NVLS
SIMPLE channels. The observed memory difference was already present after
initialization. Four multicast data bindings still pinned 256 MiB each.
Forcing IB within the host while leaving tuning automatic selected four
Ring LL128 channels. This exercises a different data path and includes
local flag invalidation and acknowledgment. Do not extrapolate these
numbers to a multi-node job. A separate forced copy-engine test with two
simultaneous graph streams and 32 queued replays timed out on both builds.
Eight queued replays and eager launches completed on both builds.

## Historical measurements before physical range pooling

Two nodes, eight GPUs each, one process per GPU, four independent 16-rank
communicators and an 8 MiB FP32 AllReduce per stream. The three numbers
in each cell are stock NCCL (ad2d192c), receive pool (d719b8ad) and both
pools, respectively. Routing was automatic. Both custom versions used
NCCL_DEVICE_POOL=1. This is a workload measurement, not a capacity limit.

| Submission | MiB/GPU | First batch ms | P50 us | P99 us | GB/s per GPU |
|---|---:|---:|---:|---:|---:|
| Alternating | 3240 / 2502 / 2310 | 0.397 / 0.394 / 0.359 | 159.08 / 163.44 / 163.71 | 203.50 / 182.75 / 185.45 | 44.94 / 44.11 / 44.49 |
| Two streams | 3240 / 2566 / 2438 | 0.488 / 2.169 / 4.434 | 202.45 / 205.73 / 204.69 | 219.11 / 219.74 / 220.95 | 70.64 / 70.84 / 72.52 |
| Four streams | 3240 / 2694 / 2694 | 0.647 / 3.647 / 7.228 | 286.81 / 272.67 / 273.42 | 316.53 / 296.60 / 314.50 | 99.39 / 99.73 / 97.51 |
| Two graph replays | 3248 / 2574 / 2451 | 0.557 / 2.248 / 4.240 | 325.13 / 348.31 / 315.30 | 408.44 / 405.76 / 389.65 | 60.85 / 53.41 / 60.05 |

Each value is a median over three fresh launches per build in rotating order.
All domains ran once individually before the first batch. The steady phase
used 400 warmup batches and 2,048 timed batches (1,024 for graph replay).
Times refer to the slowest rank for the whole batch. Bandwidth is aggregate
payload throughput from 128 back-to-back batches. Memory is the per-rank
mean steady delta from the preallocated test baseline, including runtime
overheads. These timings used uninstrumented builds.

In a separate alternating run every GPU used 16 send slots of 4 MiB for
64 live send connectors. The additional saving compared to the receive-only
build was 192 MiB per GPU. At full overlap this incremental saving vanished.
The first wide batch could wait for new mappings and registrations. Four-stream
P99 varied between 302 and 526 us with both pools enabled. Repeat the
comparison for the target workload before making a latency guarantee.
