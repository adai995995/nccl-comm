# Per-communicator execution and context buffer tests

See [Measuring concurrent FIFO demand](footprint.md) for diagnostic builds,
per-GPU allocation accounting and access windows across streams and CUDA Graphs.

See [NET shared buffer checks](net_shared.md) for eager initialization, first
Send/Recv, allocation lifetime and steady throughput tests.

Run from the repository root on a Linux CUDA machine. The internal lifecycle
test needs two GPUs, the current-context test needs one GPU, and the process
test defaults to eight GPUs. Use the correctness checks first, then collect timings and memory changes
in fresh processes without tracing.

```sh
make -j32 src.build CUDA_HOME=/usr/local/cuda NVCC_GENCODE='-gencode=arch=compute_90,code=sm_90'
mkdir -p build/test/device_context
g++ -std=c++17 -DNCCL_OS_LINUX \
  -Ibuild/include -Isrc -Isrc/include -Isrc/include/plugin \
  -I/usr/local/cuda/include -I/usr/local/cuda/include/cccl \
  tests/device_context/env_lifecycle.cc build/lib/libnccl_static.a \
  -Wl,--wrap=cudaDeviceGetAttribute,--wrap=cudaEventCreateWithFlags,--wrap=cudaFuncGetAttributes,--wrap=cudaFuncSetAttribute \
  -L/usr/local/cuda/lib64 \
  -lcudart_static -ldl -lpthread -lrt -o build/test/device_context/env_lifecycle
g++ -std=c++17 -DNCCL_OS_LINUX \
  -Ibuild/include -Isrc -Isrc/include -Isrc/include/plugin \
  -I/usr/local/cuda/include -I/usr/local/cuda/include/cccl \
  tests/device_context/context_lazy.cc build/lib/libnccl_static.a \
  -L/usr/local/cuda/lib64 -L/usr/local/cuda/lib64/stubs \
  -lcuda -lcudart_static -ldl -lpthread -lrt -o build/test/device_context/context_lazy
g++ -std=c++17 -Ibuild/include -I/usr/local/cuda/include tests/device_context/multi_comm.cc \
  -Lbuild/lib -Wl,-rpath,"$PWD/build/lib" -L/usr/local/cuda/lib64 -Wl,-rpath,/usr/local/cuda/lib64 \
  -lnccl -lcudart -lpthread -o build/test/device_context/multi_comm
g++ -std=c++17 -Ibuild/include -I/usr/local/cuda/include tests/device_context/fabric_concurrency.cc \
  -Lbuild/lib -Wl,-rpath,"$PWD/build/lib" -L/usr/local/cuda/lib64 -Wl,-rpath,/usr/local/cuda/lib64 \
  -lnccl -lcudart -lpthread -o build/test/device_context/fabric_concurrency
g++ -std=c++17 -DNCCL_OS_LINUX \
  -Ibuild/include -Isrc -Isrc/include -Isrc/include/plugin \
  -I/usr/local/cuda/include -I/usr/local/cuda/include/cccl \
  tests/device_context/fabric_correctness.cc build/lib/libnccl_static.a \
  -L/usr/local/cuda/lib64 -L/usr/local/cuda/lib64/stubs \
  -lcuda -lcudart_static -ldl -lpthread -lrt -o build/test/device_context/fabric_correctness
NCCL_SET_STACK_SIZE=0 NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT build/test/device_context/env_lifecycle
NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT build/test/device_context/context_lazy
python3 tests/device_context/run_multi.py build/test/device_context/multi_comm 8
python3 tests/device_context/run_concurrency.py build/test/device_context/fabric_concurrency 8 4k
python3 tests/device_context/run_concurrency.py build/test/device_context/fabric_concurrency 8 64
python3 tests/device_context/run_correctness.py build/test/device_context/fabric_correctness 8 independent
python3 tests/device_context/run_correctness.py build/test/device_context/fabric_correctness 8 all
python3 tests/device_context/run_correctness.py build/test/device_context/fabric_correctness 8 subfirst
python3 tests/device_context/run_correctness.py build/test/device_context/fabric_correctness 2 ring-socket
```

The internal tests above use the Makefile's default `CUDARTLIB=cudart_static`.
Match their CUDA runtime linkage to the NCCL build if changing that setting.
For private-header tests, match the library build flags, including any
trace options. Public API tests can use the same binary across compatible
NCCL builds.
Use the driver stubs only at link time. Keep them out of `LD_LIBRARY_PATH`.

The lifecycle test injects failures during device discovery and after stream
creation. Both CUDA warnings are expected. It checks retry, concurrent first
initialization, per-context kernel tables and last-reference teardown.

Each new ContextEnv warms the CUDA module before acquiring DeviceFacts.
The lifecycle test checks the order at the first shared-memory capability
probe. With the default stack policy, it counts CUDA calls
to verify concurrent users share the query, first use still configures that
kernel, and a failed warmup leaves the cache empty for retry. Setting
`NCCL_SET_STACK_SIZE=1` retains the full kernel scan. Use the process test
to exercise that policy.

The current-context test first acquires an existing CUDA context, explicitly
unbinds it from the calling thread, and checks that ContextEnv restores the same
primary context and reuses the same shared object. After releasing all references,
it repeats the missing-current-context path with a fresh ContextEnv. It verifies
balanced references and that dropping ContextEnv preserves the application-owned
CUDA context. Unlike tests that always call `cudaFree(nullptr)` before acquiring
ContextEnv, this exercises the lazy context initialization branch directly.

The process test runs independent communicators, shared-resource TP/DP splits,
AllReduce result checks, CUDA Graph capture/replay, parent-before-child teardown,
and a new communicator after all old references are released. Its log assertions
require one DeviceFacts probe and two ContextEnv lifetimes per rank. The launcher
sets NCCL debug logging and retains all logs in a fresh temporary directory.

## Independent communicators

See the [ownership model and validation criteria](../../docs/dev_guide/context_buffers.md).

Each ordinary communicator has its own execution streams, events, connector
state, proxy service and, when needed, network progress thread. Communicators
in the same CUDA context share device facts, the page directory and allocation
accounting. An explicit `splitShare=1` child inherits the parent's execution
and transport resources. The historical `fabric_*` filenames remain usable.

| Mode | What each rank checks |
| --- | --- |
| `independent` | Same endpoints, shared context and buffer manager, separate services, streams and connector controls. Destroy the parent before its explicit sharing child. |
| `ring-socket` | Two local ranks with distinct host IDs and Socket. Check separate progress threads and queues, non-GDR transport, and a survivor after teardown. |
| `subfirst` | A subgroup starts first on half the GPUs, followed by three independent world communicators. |
| `all` | Same-order, skewed dual-stream submissions, subgroup abort isolation, registration lifetime, and NVLS symmetric windows when available. |

Run each mode separately. `ring-socket` exercises host progress on one
machine. Use multiple hosts to evaluate real network performance.

`run_concurrency.py` runs the public API test on two streams. All ranks
submit A then B. `same_ms` measures one pair. The reported overlap estimates
how much time the pair saves relative to the sum of the solo times. Noise
and hardware contention can push this estimate outside the interval from
zero to one. Use a separate GPU trace to establish kernel overlap. Leave
`NCCL_TEST_REVERSE_ORDER` unset for compatibility checks.

### Order and lifetime test

Build from the repository root after the NCCL build above.

```sh
g++ -O2 -std=c++17 -pthread -Ibuild/include -I/usr/local/cuda/include \
  tests/device_context/fabric_order.cc -Lbuild/lib -L/usr/local/cuda/lib64 \
  -lnccl -lcudart -o build/test/device_context/fabric_order
export LD_LIBRARY_PATH="$PWD/build/lib:/usr/local/cuda/lib64:$LD_LIBRARY_PATH"
build/test/device_context/fabric_order "$RUN_DIR" "$GLOBAL_RANK" 16 8 dp-first 16
```

Start one process per GPU on two eight-GPU nodes, with ranks 0–7 and 8–15 respectively. Use a fresh shared directory created before launch and the same order on all ranks.

| Order | Group sequence | AllReduce checks per rank |
| --- | --- | ---: |
| `dp-first` | DP, TP, DP2, TP2, World | 19 |
| `tp-first` | TP, DP, TP2, DP2, World | 19 |
| `world-first` | World, DP, TP, DP2, TP2 | 19 |
| `recreate` | Keep DP while creating and destroying three successive TP groups | 9 |

DP pairs GPUs at the same local ordinal across hosts. TP spans one host. DP2 and TP2 use fresh unique IDs. The first three tests recheck the original group after expansion and the survivors after destroying the first group. Append `--p2p` and set `NCCL_NET_SHARED_BUFFERS=1` for bidirectional Send/Recv checks. Require exit code zero and a final `PASS` on every rank.

The `init` measurement excludes ID exchange and file barriers. First transfers
include stream synchronization. Compare `gpu_since_app_bytes` after the fifth
group's `first_large` for device-wide usage above the application baseline
with all five groups alive. CUDA lazy loading and other allocations contribute
to this value.

### Teardown with a resident TP group

Create two transient communicators while keeping the original TP group alive.
Each ordinary communicator stops its own proxy and drops its connectors when
destroyed. The context outlives a single communicator. Inspect the surviving
groups after each destroy and record device memory between stages.

Build from the repository root. Use one process per GPU and an even number of GPUs per host (at least four).

```sh
mkdir -p build/test/device_context
g++ -O2 -std=c++17 -pthread -Ibuild/include -I/usr/local/cuda/include \
  tests/device_context/fabric_reclaim.cc -Lbuild/lib -L/usr/local/cuda/lib64 \
  -lnccl -lcudart -o build/test/device_context/fabric_reclaim
export LD_LIBRARY_PATH="$PWD/build/lib:/usr/local/cuda/lib64:$LD_LIBRARY_PATH"
export NCCL_ALGO=Ring NCCL_PROTO=Simple
export NCCL_NVLS_ENABLE=0 NCCL_MNNVL_ENABLE=0 NCCL_P2P_READ_ENABLE=0
export NCCL_PXN_DISABLE=1 NCCL_NET_SHARED_BUFFERS=0
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,P2P,NET,ALLOC
python3 tests/device_context/run_buffer_test.py build/test/device_context/fabric_reclaim 8
```

On two hosts, launch this command on each rank with a fresh shared directory.
Give the first host ranks 0–7 and the second ranks 8–15.

```sh
build/test/device_context/fabric_reclaim "$GLOBAL_RANK" 16 "$RUN_DIR" 8
```

TP spans one contiguous half of a host. Each transient group pairs matching
ranks from both halves, for example 0 and 4 locally or 0, 4, 8 and 12 on
two hosts. These checks exercise collective connectors. Use `--p2p` with
`fabric_order` to test Send/Recv.

Each cycle uses fresh IDs, destroys A first on cycles 1 and 3 and B first on cycle 2, and checks the surviving transient communicator and TP. After the last transient user exits it rechecks TP. Require `PASS rank N cycles=3 checks=19` on every rank. Each check compares all elements of a 4 MiB FP32 AllReduce with a changing input.

Every rank emits 15 `METRIC` rows. File barriers bracket each device-wide `cudaMemGetInfo` sample. Compare `a_live`, `both_live`, `after_first` and `after_last` with `tp_ready` for each cycle and across builds. Both destruction samples precede the next collective. Inspect the delta on the last release and the cost of recreating A in the next cycle. CUDA lazy loading, other allocations and memory pools can affect these figures, so there is no byte threshold.

### Native NCCL comparison after repeated collectives

Use an unmodified upstream build from the same base version as the comparison library. Build the test once against the public API, select one library per run with `LD_LIBRARY_PATH`, and check the resolved path with `ldd`. Use fresh processes for each version and order. Leave other GPU jobs stopped during memory sampling.

Append `--steady` instead of `--p2p` to any of the three five-group orders. For example, run the following command on each rank.

```sh
build/test/device_context/fabric_order "$RUN_DIR" "$GLOBAL_RANK" 16 8 dp-first 16 --steady
```

The test keeps all five communicators alive on a single stream and reuses the same send and receive allocations. Every round runs AllReduce, ReduceScatter, AllGather and Broadcast on each group. The MiB argument sets the full buffer size. ReduceScatter receives and AllGather sends one equal slice per participant. Broadcast rotates the root.

- `all_live` follows one small and one large AllReduce per group.
- `mixed_20`, `mixed_200`, `mixed_1000` and `mixed_2000` count additional operations per process. In each checkpoint round the test verifies every output element on all five groups, then samples memory after synchronization. Each process must report `STEADY` with 2000 operations and 80 checked outputs, followed by `PASS`.
- `all_destroyed` follows the survivor checks and group teardown. Application buffers are still allocated. The remaining delta can include CUDA runtime state. These snapshots do not measure transient peaks or steady-state bandwidth.

### P2P control pages and buffer capacity

For eligible direct interprocess cuMem writes, the context packs separate
4 KiB control headers into 2 MiB pages keyed by the physical IPC peer.
Independent communicators can share backing pages. Each connector keeps
private counters and its own data range. Imports stay scoped to the owning
communicator family. Page addresses and slice indices stay fixed for the lifetime of the connections. P2P reads with a SIMPLE payload, same-process pointers, indirect transfers, CE copies, MNNVL and legacy IPC keep their original layouts. Use the same build on every rank.

Build the tests from the repository root. The launcher uses a fresh local directory for each run and prints its location.

```sh
mkdir -p build/test/device_context
for test in p2p_header_pages buffer_capacity; do
  g++ -O3 -std=c++17 -Ibuild/include -I/usr/local/cuda/include "tests/device_context/$test.cc" \
    -Lbuild/lib -L/usr/local/cuda/lib64 -lnccl -lcudart -pthread -o "build/test/device_context/$test"
done
export LD_LIBRARY_PATH="$PWD/build/lib:/usr/local/cuda/lib64:$LD_LIBRARY_PATH"
runner=tests/device_context/run_buffer_test.py
tests=build/test/device_context

NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,P2P NCCL_ALGO=Ring NCCL_PROTO=Simple NCCL_NVLS_ENABLE=0 \
  NCCL_P2P_READ_ENABLE=0 python3 "$runner" "$tests/p2p_header_pages" 8
NCCL_ALGO=Ring NCCL_PROTO=Simple NCCL_NVLS_ENABLE=0 NCCL_P2P_READ_ENABLE=0 \
  python3 "$runner" "$tests/buffer_capacity" 8
for chunk in 131072 65536 32768; do
  NCCL_NVLS_ENABLE=1 NCCL_ALGO=NVLS NCCL_PROTO=Simple NCCL_NVLS_CHUNKSIZE="$chunk" \
    python3 "$runner" "$tests/buffer_capacity" 8
done
```

- The lifecycle test expects a multiple of four ranks. It checks Send/Recv, AllReduce, CUDA graph replay after subgroup teardown, surviving communicators and repeated creation. Compare the per-rank `METRIC` lines across builds. In the write case, look for `P2P control page allocated` and `P2P control page imported`. Repeat with `NCCL_P2P_READ_ENABLE=1` to check the read path.
- The capacity test runs out-of-place FP32 AllReduce. Optional arguments after the rank count specify warmups, samples, comma-separated sizes in bytes, operations per batch and batch count. Defaults are 400, 2048, 4096/1048576/16777216/268435456 bytes, 64 and 9. Each latency sample includes one host call and stream synchronization. Each bandwidth batch uses CUDA events. The launcher takes the slowest rank per iteration or batch and reports nearest-rank percentiles and median bandwidth. Bus bandwidth uses the AllReduce factor `2*(n-1)/n`.
- Memory is the median per-device change from the application baseline, measured after allocating the maximum payload. Test NVLS on supported hardware and repeat with automatic algorithm selection to check application behavior. Use the same benchmark binary and change the library search path when comparing builds.

### Concurrent NET receive buffer use

This diagnostic counts dedicated GDR SIMPLE receive buffers on connector index
zero. Each interval starts at entry to the first successful network receive post
and ends after the progress thread observes the last GPU acknowledgement and
completes any required receive-consumed callback. It counts the entire SIMPLE
slice once per active connector. Registered transfers, shared NET, sends, host
staging, LL, LL128, NVLS and intra-node P2P buffers are outside this measurement.

Build on Linux from a clean tree, with the same NCCL version on all ranks.
The trace code is compiled out of normal builds. Use a separate build directory
for performance runs. The example uses the Makefile and a CUDA installation
under CUDA_HOME.

```sh
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
CXXFLAGS=-DNCCL_NET_RECV_TRACE make -j src.build
g++ -std=c++17 -O2 -Ibuild/include -I"$CUDA_HOME/include" \
    tests/device_context/fabric_pairs.cc -Lbuild/lib -L"$CUDA_HOME/lib64" \
    -lnccl -lcudart -pthread -o build/fabric_pairs
export LD_LIBRARY_PATH="$PWD/build/lib:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
```

Give every process a unique GLOBAL_RANK in host-major order, starting at zero.
Use a new shared RUN_DIR per invocation and create its parent before launch.
For two eight-GPU hosts run this once per rank, concurrently.

```sh
export NCCL_NET_RECV_TRACE_DIR="$RUN_DIR/trace-$GLOBAL_RANK"
mkdir -p "$NCCL_NET_RECV_TRACE_DIR"
build/fabric_pairs "$RUN_DIR" "$GLOBAL_RANK" 8 shift queued 16 400 512 \
    > "$RUN_DIR/rank$GLOBAL_RANK.log" 2>&1
```

- Layouts: `single` connects matching local GPU indices across hosts.
  `same` adds a second independent group with that same partner. `shift`
  pairs local GPU i with GPU (i + shift) modulo the local size on the other
  host for the second group. The optional final shift argument defaults to 1.
- Modes: `sync` drains after each AllReduce, `queued` queues both groups
  on one stream, and `dual` uses two streams. Each rank calls group A then
  group B in every round.
- The last three required arguments are MiB, warmup rounds and measured rounds.
  The benchmark validates every output element at phase boundaries, including
  the surviving group after teardown. The timing window excludes these checks.
  CUDA events include waits. Their intersection does not establish GPU kernel
  overlap. For a one-group World control, run `fabric_order` with
  `world-only` and `--steady` for the same 2,000 mixed operations as `dp-first`.

Each progress thread reserves space for 262,144 events at startup and emits one
private CSV on exit. Use a fresh trace directory per process. Check for
`PASS` on all ranks and wait for exit before reading. Pass all the files for
**one process on one GPU** to the analyzer. For steady-state results, copy
the two monotonic timestamps from that rank's `METRIC` window line.

```sh
python3 tests/device_context/analyze_net_recv.py \
    --start-ns "$START_NS" --end-ns "$END_NS" "$NCCL_NET_RECV_TRACE_DIR"/recv-*
python3 tests/device_context/test_analyze_net_recv.py
```

The analyzer rejects dropped, truncated and unpaired events. An empty trace can
also mean the workload used an unobserved path. Verify the transport and
protocol before interpreting it. The overlap percentage uses the time with at
least one measured receive outstanding as denominator. Group peaks preserve
proxy, NIC, channel and capacity boundaries. They describe the observed run
only. Changing the lifetime or aliasing any buffers requires separate checks
for flow control, ordering and forward progress.

### NET SIMPLE FIFO isolation

With `NCCL_DEVICE_POOL=1` each eligible local-proxy GDR Ring connector
owns a full-size SIMPLE FIFO while connected. Every connector retains
private registration and progress state. The context can cache the physical
page after the transport connection has closed and its memory registration
has been removed. A new connection in the same CUDA context can reuse that
page if direction and size match. It must register the page for its own
transport. Idle time between operations does not release a live FIFO.
The last communicator's teardown releases cached pages with the context.

For a reuse check, keep one communicator alive, destroy a second one,
then recreate the second with the same topology. Compare device memory
after recreation and after the final teardown. In a separate diagnostic run, set
`NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=ALLOC` and look for `NET_PAGE` events
`alloc`, `return` and `reuse` with the same ID, direction and size within one
context. `return` leaves the page resident. Use `BUFFER_PREPARE_END` to
check for zero resident prepared bytes after the final teardown.
See the [two-node workload](integrated/README.md) for the survivor and
recreation phases.

### Buffer plans and shadow pool replay (Linux)

Use a clean build tree. The following switch enables host and GPU tracing and
the dedicated NET receive trace described above. Build every translation unit
with the same switch. For CMake, configure with `-DBUFFER_PLAN_TRACE=ON`.

```sh
make -j src.build BUFFER_PLAN_TRACE=1
```

Compile and run the same benchmark as above, setting the following variables
before each rank starts. Use a new directory for each process and invocation.

```sh
unset NCCL_NET_RECV_TRACE_DIR
export NCCL_BUFFER_PLAN_TRACE_DIR="$RUN_DIR/trace-$GLOBAL_RANK"
mkdir -p "$NCCL_BUFFER_PLAN_TRACE_DIR"
```

Wait for all ranks to exit normally. Check benchmark correctness, the expected
number of communicators, and warnings about missing files or incomplete traces.
Run the analyzer once per process on a single GPU. It checks record counts,
the candidate layout and the NET replay against the raw receive trace.

```sh
python3 tests/device_context/analyze_buffer_plan.py "$NCCL_BUFFER_PLAN_TRACE_DIR"
python3 tests/device_context/test_analyze_buffer_plan.py
c++ -std=c++11 -O2 -Isrc/fabric tests/device_context/test_buffer_shadow.cc -o build/test_buffer_shadow
build/test_buffer_shadow
```

- Stage 3.1 records plan metadata (P), queried connections (E) and observed
  SIMPLE primitive accesses (G) in one `plan-*` file per communicator. The
  header M includes record counts, drops and the SIMPLE slice size. A local
  candidate block identifies one P2P Write SIMPLE receive connector within a
  plan. The sum of candidates across plans counts repeated requests. Compare
  `max_plan_blocks` with actual FIFO, bypass-only and unknown observations.
  CE, RMA and symmetric plans have no guaranteed connector coverage.
- Stage 3.2 replays NET receives when the progress thread exits. Each
  `shadow-*` pairs with a `recv-*` file. Blocks are interchangeable in this
  simulation only within the same proxy, GPU, NIC and byte size. Each accepted
  receive borrows a block until the proxy observes the last GPU acknowledgement
  and completes any receive-consumed callback. `shadow_peak_blocks` sums the
  separate class peaks. `peak_buffers` measures simultaneous occupancy across
  all classes. These statistics include warmup and teardown checks.
- For local P2P the analyzer replays receive-side FIFO windows per GPU and
  size. `local_peak_blocks` and `local_reuses` count hypothetical slots and
  repeat borrows. The window starts when a wait thread selects its address and
  ends after the primitive barrier. A remote write may start earlier. Missing
  observations, graph replays sharing a plan ID, and unobserved paths limit
  interpretation. Do not infer safe reuse or size a real pool from these peaks.
- The trace holds up to 32,768 plans, 262,144 edges, 131,072 GPU events and
  131,072 FIFO runs per communicator. Device scratch uses about 6 MiB per traced communicator
  before allocation rounding. The analyzer rejects dropped records. Use a normal
  build for latency, bandwidth and footprint measurements. Both stages leave
  the actual transport buffers, credits and address mappings unchanged.

### Context buffer registry and live receive leases (Stage 3.3 A/B)

A context always owns its page directory. Detailed per-allocation tracking
defaults to off. Enable it in a regular build for diagnostics.
Set these variables for each rank before launching the benchmark.

```sh
export NCCL_BUFFER_MANAGER=1
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=ALLOC
```

One registry lives in each CUDA context. Only the allocating transport registers
device storage. Dedicated NET banks, shared NET pages, P2P send and receive
storage and packed P2P headers count once. Imported mappings add no bytes.
Protocol and control ranges describe parts of the same allocation. Sizes use
the mapped extent where available and fall back to the requested size. Counts
track ownership across suspend and resume. They exclude driver memory, NVLS,
user buffers and other resources outside these transports.

- `BUFFER_USAGE` samples the context totals during communicator teardown.
- `BUFFER_MANAGER` summarizes one context lifetime. `peakBytes` covers registered
  allocations currently bound to transports. Returned idle NET pages are
  accounted for by `BUFFER_PREPARE` until their physical release.
  `peakLeaseBytes` covers tracked dedicated GDR SIMPLE receives and eligible
  unregistered NET SIMPLE FIFO sends. The difference between the two
  peaks cannot quantify wasted memory.

A lease records the existing SIMPLE slice just before the initial receive post.
An unaccepted post cancels it. The final GPU acknowledgement and completion
of any receive-consumed callback allow retirement. An unfinished lease at
unregister counts as abandoned. Missing observations and invalid retirements
increment errors. Communication always uses the original pointers and credits.
The registry neither moves storage nor limits concurrency.

Run the CPU-only checks from the repository root.

```sh
c++ -std=c++11 -O2 -pthread -DNCCL_TEST_COUNT_NEW -Isrc/fabric \
  tests/device_context/test_buffer_manager.cc src/fabric/buffer_manager.cc \
  -o /tmp/test_buffer_manager
/tmp/test_buffer_manager
```

For one GPU per process, save a separate complete log including the final
`PASS rank` line for each rank. Check each log after normal exit. The optional
second command uses a trace build and the per-rank trace directory described
above to cross-check accepted receive counts and peak occupancy. For this
receive-only cross-check set `NCCL_DEVICE_POOL=0` so transmit leases cannot
enter the aggregate count.

```sh
python3 tests/device_context/check_buffer_manager.py "$RANK_LOG"
python3 tests/device_context/check_buffer_manager.py "$RANK_LOG" --trace "$NCCL_BUFFER_PLAN_TRACE_DIR"
```

### P2P Write SIMPLE end-to-end traces and deferred storage (Stages 3.3 C and 3.4 A)

With a trace build, collect one directory per rank as described above. After
every process exits, check all ranks from a single invocation together.

```sh
python3 tests/device_context/check_p2p_endpoints.py --require-fifo "$RUN_DIR"/trace-*
python3 tests/device_context/test_check_p2p_endpoints.py
```

The GPU records absolute steps after the normal credit check and address
selection. The corresponding event ends after the primitive completion
barrier on each device. The checker compares FIFO intervals at both ends of each
directed edge by communicator, rank pair, channel and connector index. Omit
`--require-fifo` for workloads that may bypass the FIFO entirely. Check unknown
blocks separately. Matching intervals do not establish when the remote device
has stopped accessing the buffer or permit sharing a slice across connections.

`NCCL_P2P_SIMPLE_DEFER=1` opts into deferred storage. It defaults to zero.
Set it on every rank and use runtime connection setup. For direct same-host,
interprocess cuMem P2P writes at connector index zero, a Ring or Tree setup
that needs only LL or LL128 can leave the SIMPLE FIFO unallocated. A first
setup that already needs SIMPLE keeps the original layout. An existing
deferred connection gets its FIFO before the first operation that needs it.
This can increase first-use latency. The receiver allocates one page per peer
and setup batch, with disjoint channel slices. The sender imports the page
once. Each connector keeps its slice until teardown and the last reference
releases the page. No per-operation remapping is needed. P2P Read, copy
engine and NET storage are unchanged. The registry and tracing are optional.

Use a normal build without tracing for latency and memory comparisons. Launch
one process per GPU with contiguous ranks on each host and a fresh shared
directory for all ranks. Use a different directory for each configuration.

```sh
g++ -O2 -std=c++17 -Ibuild/include -I/usr/local/cuda/include \
  tests/device_context/p2p_protocol.cc -Lbuild/lib -L/usr/local/cuda/lib64 \
  -lnccl -lcudart -pthread -o build/p2p_protocol
export LD_LIBRARY_PATH="$PWD/build/lib:${LD_LIBRARY_PATH:-}"
export NCCL_P2P_SIMPLE_DEFER=1
build/p2p_protocol "$RUN_DIR" "$GLOBAL_RANK" "$NRANKS" "$LOCAL_SIZE" \
  global 2 400 1024 16 > "$RUN_DIR/rank$GLOBAL_RANK.log" 2>&1
# After all ranks exit
python3 tests/device_context/summarize_p2p_protocol.py "$RUN_DIR"
```

Use `local` in place of `global` to run independent groups per host. The last
four arguments specify communicator count, warmup rounds, measured rounds
and large message size in MiB. No size guarantees a particular protocol.
Cold measurements include stream synchronization. Steady GPU quantiles use
the maximum rank duration at each operation index. Bandwidth uses a separate
batch without per-call events. The test also checks a surviving communicator
and a newly created one after destroying a peer communicator.

### Fixed buffer plans

The CPU plan records protocols, registration types and connector ranges before
launch. The kernel consumes the original device peer table. CUDA graphs retain
stable addresses. Symmetric GIN kernels capture their own DevComm handles.
User kernels issuing GIN operations directly keep their original window lifetimes.

Run the host checks from the repository root without a CUDA driver.

```sh
c++ -std=c++17 -O2 -Wall -Wextra -Isrc/fabric tests/device_context/test_virtual_buffer.cc -o /tmp/test_fixed_buffers
/tmp/test_fixed_buffers
```

For a diagnostic run set `NCCL_DEBUG=INFO` and `NCCL_DEBUG_SUBSYS=ALLOC,TUNING`.
Use `NCCL_DEVICE_POOL=1` to inspect `DEVICE_PLAN` lines. Compare eager and
capture runs, keeping in mind that graph replay uses the captured plan.
Planned edges record access requirements. Measure payload traffic and
physical capacity separately.

On a GIN-capable system, run a symmetric-window ReduceScatter with
`NCCL_SYM_GIN_KERNELS_ENABLE=1` and
`NCCL_SYM_KERNEL=ReduceScatter:ReduceScatter_RailA2A_LsaLD`. Check for
both the scheduled kernel name and `route=gin-rail`. Validate the data in
eager and replay modes. Disable diagnostic logging before measuring latency.

## Context-level buffer preparation

The context records capacity requests for deferred P2P receive pages and
eligible NET send and receive FIFOs. An owner reserves capacity during
setup, publishes a completed page, then retires it at physical release. Rollback
cancels the reservation. These records work with `NCCL_BUFFER_MANAGER=0`.
Connector progress and remote permissions stay with the transport.

The following host test checks compatibility, rollback and simultaneous
P2P and NET requests under an injected test limit. Normal builds do not
impose that limit.

```sh
c++ -std=c++17 -O2 -pthread -Isrc/fabric tests/device_context/test_buffer_prepare.cc src/fabric/resource_registry.cc -o /tmp/test_buffer_prepare
/tmp/test_buffer_prepare
```

To exercise both backends, use one process per GPU in a multi-node job,
with several local GPUs in each communicator and different remote peers
in the next communicator. Enable the existing experimental paths on all
ranks. Use a separate INFO log per process.

```sh
export NCCL_RUNTIME_CONNECT=1
export NCCL_ALGO=Ring NCCL_P2P_READ_ENABLE=0 NCCL_CUMEM_ENABLE=1
unset NCCL_PROTO
export NCCL_DEVICE_POOL=1 NCCL_P2P_SIMPLE_DEFER=1 NCCL_BUFFER_MANAGER=0
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=ALLOC NCCL_DEBUG_FILE='prepare.%h.%p.log'
```

Run small then large AllReduces on each communicator, replay CUDA graphs, destroy the first
communicator, verify the remaining ones and then destroy them. Check the
logs after context teardown.

```sh
python3 tests/device_context/check_buffer_prepare.py prepare.*.log
```

Use `--mixed` only when every context logged both a P2P commit and a NET
send or receive commit. An initial SIMPLE operation can bypass deferral. Each file
must contain one process's logs. The checker verifies that every allocation
is committed and freed or canceled, and that final counts agree. Bytes
are requested SIMPLE payload capacity. A missing range can still require
a dedicated allocation. Count dedicated banks, other protocols and allocator
rounding separately when reporting total GPU memory. Disable logging
before comparing performance.

### Communicators per CUDA context (4.4-B, part 1)

The internal registry records communicators before the first launch. A
resource ID identifies a control resource instance within that context.
Independent communicators have distinct IDs. Explicit sharing children
inherit their parent’s resource ID. It does not indicate a buffer lease or give permission to write.
A caller must keep the context alive throughout a snapshot. Query the
count, allocate outside the registry lock, then retry if the count grew.
Never send a local ID to another rank for matching.

The CPU test checks rollback, rebinding, concurrent snapshots, address
reuse and teardown. Run from the repository root.

```sh
c++ -std=c++17 -O2 -pthread -Isrc/fabric tests/device_context/test_comm_registry.cc \
  src/fabric/comm_registry.cc -o /tmp/test_comm_registry
/tmp/test_comm_registry
```

On Linux with two compatible GPUs, use the same build options as the
static library. The probe links into the test executable only. No new
NCCL API or environment variable is required.

```sh
make -j src.build
make -C src -f Makefile -f ../tests/device_context/comm_registry.mk test-comm-registry
NCCL_RAS_ENABLE=0 NCCL_BUFFER_MANAGER=0 NCCL_CUMEM_ENABLE=1 \
  NCCL_ALGO=Ring NCCL_PROTO=Simple NCCL_NVLS_ENABLE=0 \
  NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT build/bin/test_comm_registry_cuda
```

Each GPU sees exactly its own two communicators. The test checks the
actual binding, finalizes the newer communicator and destroys it first.
The older communicator retains its original IDs. Look for one
`CommRegistry: empty at context teardown` per context in each run.

### Physical allocation dependencies per CUDA context (4.4-B, part 2)

The GPU test also launches AllReduce on each communicator. Both must
appear as users before finalization. Only the older one may appear as a
user after the newer one has finalized, including with detailed allocation tracking off. Check for `ResourceRegistry: empty at context teardown`
as well as the communicator registry's teardown message.

```sh
c++ -std=c++17 -O2 -pthread -Isrc/fabric tests/device_context/test_resource_registry.cc \
  src/fabric/comm_registry.cc src/fabric/resource_registry.cc -o /tmp/test_resource_registry
/tmp/test_resource_registry
```

The internal test probe `ncclTestResourceSnapshot` returns a count of
rows. Retry with a larger array if necessary. Keep the owning context
alive until the query completes. IDs have meaning only within it.

* Charge capacity once per owner row (`connectionId == 0`). Pool pages
  report payload capacity. Dedicated NET device banks also report mapped
  bytes when available. Keep unknown sizes separate in physical totals.
* Other rows associate a local communicator and a specific connector
  with a protocol range. Never sum them as additional physical bytes.
  Multiple ranges may have the same page ID. A snapshot alone cannot
  establish whether a GPU kernel accessed the range.
* `pageId == 0` on a dependency means the local backing is unknown.
  Coverage includes prepared P2P and NET FIFO pages and dedicated NET
  device banks. Remote mappings, other allocators and registrations are
  outside this total. An owner row can exist before a connector is bound
  or after its last user exits. A snapshot alone cannot authorize reuse
  or release.

## Integrated device buffer pool

Run the [two-node test](integrated/README.md) for eager and captured work,
then the [multi-stream benchmark](elastic/README.md) for concurrent batches.
Compare the same workload on upstream, the preceding build and this build.
Use a separate diagnostic run to verify eligibility and page lifetimes.
`NCCL_DEVICE_POOL=0` disables the optional NET staging and plan bindings.
The context page directory and eligible P2P control-header packing remain
active in both runs.

The following CPU tests cover page directory isolation, operation with
tracking disabled, independent FIFO reservations and plan classification.

```bash
mkdir -p build/test/device_context
for name in device_pool plan_bindings; do
  c++ -std=c++17 -O2 -pthread -Isrc/fabric -Isrc/include -Isrc/device \
    "tests/device_context/test_$name.cc" src/fabric/comm_registry.cc \
    src/fabric/resource_registry.cc src/fabric/buffer_manager.cc \
    -o "build/test/device_context/$name"
  "build/test/device_context/$name"
done
```
