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
for p in "${pids[`]}"; do wait "$p" || exit 1; done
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
  `OP` accepts `allreduce`, `pair`, `mixed`, `allgather` and `reducescatter`.
  Pair mode requires even group sizes. For AllGather and ReduceScatter, KIB
  specifies the total gathered output or scattered input. The float count
  must be divisible by each group size. `mixed` sends 4 KiB, 1 MiB and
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

## Context send and receive pools

Use a cuMem-capable device with GPUDirect RDMA, host network progress and
one process per GPU. Start in a fresh shell without the legacy overrides.
Set `NCCL_DEVICE_POOL=1 NCCL_RUNTIME_CONNECT=1` for **both** builds. The
feature is opt-in. Only dedicated, local, device-backed SIMPLE network
connections at index zero are eligible. Sending requires the built-in IB
provider with global registration. Repeat with `NCCL_NET_SEND_POOL=0` to
isolate the effect of send pooling. A registered user transfer bypasses
staging. LL and LL128 payloads remain private. All protocols use bounded
send credits on eligible connectors.

Use independent launches for each width. Physical pages grow on demand and
stay resident until the last context user exits. A wide run followed by a
narrow run in the same process will retain that high-water mark. Measure
three distinct points in each fresh process.

1. After all `init` rows, every communicator exists.
2. After all `first` rows, each communicator has run alone.
3. The first `first_batch` row includes any initial overlap and registration
   costs. The `total` row reports memory after warmup and steady iterations.

Use a separate diagnostic launch with `NCCL_DEBUG=INFO` and
`NCCL_DEBUG_SUBSYS=INIT,ALLOC,NET`. Check the following evidence per rank.

- `DEVICE_PLAN candidates` reports eligible edges. A plan reserves
  capacity per direction without acquiring the pages. `NET_POOL event=grow` reports mapped
  capacity. Multiply the final count by the stride in bytes. A demand value
  of one identifies growth during proxy execution.
- For the built-in IB global path, `async=1` indicates worker preparation.
  The sum of `batch` values should equal the final count within an arena.
  `NET_POOL event=register` with `global=1` covers `slots` adjacent FIFOs
  starting at the given offset. In a single arena on one NIC expect at most
  one registration per slab while any compatible endpoint remains alive.
  Other providers use private registrations. A repeated registration on a
  different NIC does not imply an additional physical allocation.
  Compare acquisitions at close with the number of slots. Check zero active
  leases at close, zero abandoned pages and zero residual preparation bytes.
- Test ordinary graph registration and also repeat with
  `NCCL_GRAPH_REGISTER=0 NCCL_LOCAL_REGISTER=0` to exercise graph replay
  through the FIFO. A graph with only user bindings exercises the bypass.
  Confirm that the acquisition count grows beyond the eager activation.
- The older footprint CSV analyzer assumes one backing page per endpoint.
  Use the pool records and the benchmark memory snapshots for dynamic entries.

For a multi-communicator collective run with one process per GPU, use the
pool checker below on the diagnostic logs. `--reuse` additionally requires
more active connectors than physical slots in each direction over the run.
Try four communicators with width one. Omit `--reuse` for width four. Use
separate runs for `OP=mixed` with `NCCL_ALGO=Ring` and automatic protocols,
then `OP=allgather` and `OP=reducescatter` with `NCCL_ALGO=PAT` on supported
systems. Check routing in `NCCL_DEBUG_SUBSYS=INIT,ALLOC,NET,TUNING,COLL`.

```sh
python3 tests/device_context/check_net_shared.py "$RUN_DIR" 16 pools --reuse
python3 tests/device_context/check_buffer_prepare.py "$RUN_DIR"/out*.log
```

The CPU test checks batch limits, exclusivity and delayed completions without a GPU.

```sh
c++ -std=c++14 -pthread -Isrc/fabric tests/device_context/test_buffer_pool.cc -o build/test_buffer_pool
build/test_buffer_pool
```

## Example send pool measurements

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

## Protocol switching with the device pool

Build the same binary as above. On each rank supply a shared, empty private
directory, the rank and world size, the local GPU count, the number of
communicators, the IPv4 address and TCP port of rank zero, the capture flag
(0 or 1), and three increasing sizes in KiB. For example, run on every rank
with the same arguments except for RANK.

```sh
NCCL_DEVICE_POOL=1 NCCL_RUNTIME_CONNECT=1 NCCL_ALGO=Ring \
NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=ALLOC,TUNING,COLL NCCL_NET_PROTOCOL_TRACE=1 \
  build/net_shared --protocol-switch "$DIR" "$RANK" "$WORLD" "$LOCAL_GPUS" \
  2 "$MASTER_ADDR" "$PORT" 1 4 1024 131072
```

Check the tuning log before labeling a size LL, LL128 or SIMPLE. Protocol
selection depends on the machine and number of ranks. The probe starts with
large and small messages, then runs the middle size twice, switches sizes,
and checks a surviving communicator after the first is destroyed. With
capture enabled the first middle-size call is captured before any eager
call of that size. Capture and instantiation have their own row. Measure
with tracing and debug logs off, reporting maximum rank wall time per wave.

On supported local IB/GDR collective connections, the device pool reserves a
stable LL128 address and maps, initializes and registers it once on first use.
LL receive slices have independent flags and share physical pages when small
enough. The final slice release frees its page. NCCL_NET_PROTOCOL_DEFER=0
restores eager protocol banks without disabling the SIMPLE pools. Protocol
trace records are emitted per connector on teardown and count proxy work,
including replays. SIMPLE registration bypasses are reported separately.
A workload using every protocol may pay a first-use cost and extra alignment
overhead compared with packing LL and LL128 in a single bank.
