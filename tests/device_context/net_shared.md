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
  `OP` accepts `allreduce` or `pair`. Pair mode requires even group sizes.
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

## Context receive pool

Use a cuMem-capable device with GPUDirect RDMA, host network progress and
one process per GPU. Start in a fresh shell without the legacy overrides.
Set `NCCL_DEVICE_POOL=1 NCCL_RUNTIME_CONNECT=1` for **both** builds. The
feature is opt-in. Only dedicated, local, device-backed SIMPLE network
receives at connection index zero use execution-scoped slices. A registered
user transfer bypasses staging. Native shared P2P banks, send credits,
LL and LL128 retain their existing lifetimes.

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

- `DEVICE_PLAN candidates` reports eligible receive edges. A plan reserves
  capacity without acquiring the pages. `NET_POOL event=grow` reports mapped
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

The CPU test checks batch limits, exclusivity and delayed completions without a GPU.

```sh
c++ -std=c++14 -pthread -Isrc/fabric tests/device_context/test_buffer_pool.cc -o build/test_buffer_pool
build/test_buffer_pool
```
