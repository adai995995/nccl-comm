# DeviceFacts / ContextEnv regression checks

Run from the repository root on a Linux CUDA machine. The internal lifecycle
test needs two GPUs, the current-context test needs one GPU, and the process
test defaults to eight GPUs. These check correctness and reuse, not
initialization performance or memory savings.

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
NCCL_FABRIC_SLOTS=2 python3 tests/device_context/run_correctness.py build/test/device_context/fabric_correctness 8 subfirst
python3 tests/device_context/run_correctness.py build/test/device_context/fabric_correctness 2 ring-socket
```

The internal tests above use the Makefile's default `CUDARTLIB=cudart_static`.
Match their CUDA runtime linkage to the NCCL build if changing that setting.
When linking the internal tests against a `P2P_CREDITS=1` build, add
`-DNCCL_P2P_CREDITS=1` to their compiler flags to match internal layouts.
Tests that use only the public NCCL API can use one binary for both builds.
The driver stub directory is used only at link time; execution uses the installed
NVIDIA driver, so do not add the stub directory to `LD_LIBRARY_PATH`.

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

## Independent communicator growth

With `NCCL_FABRIC_SHARE=1` and the default `NCCL_FABRIC_SLOTS=1`, the first eligible communicator starts a proxy service for its CUDA context. A subsequent independent communicator can add peers to that slot. A world communicator is optional.

- Each communicator keeps its logical ranks. The context assigns local IDs using GPU UUID, host and process identity, and proxy listener generation. Peer tables grow by 64 entries per page. Existing device addresses stay valid as new pages are added.
- The bootstrap address exchange carries slot availability. Ranks prefer a slot empty everywhere, then a slot they can extend to more GPUs. Once all common slots are populated, the communicator hash selects one of them.
- AllGather1 carries endpoint offers. Connections use the destination listener's address and magic. The service assigns local queue slots to producers. NET setup exchanges the sender's tag so processes can enumerate peers in different orders. Shared NET P2P buffers grow in groups of four channels.
- By default a slot retains ordinary connections and step counters until its last user releases it. Recreating a subgroup can reuse those connections. See the connector reclamation test below for the opt-in policy. NVLS reuse requires matching membership, head mapping and compatible buffer geometry.
- Independent groups choose their own channel counts. A subgroup may use more channels and memory than in a build that inherited the first group's limits.
- Use the same build on all ranks. Keep host launch order consistent across ranks. Use `NCCL_FABRIC_SLOTS=2` for two slots. If participants offer different slots or incompatible allocation policies, independent initialization uses standalone resources. Use `NCCL_FABRIC_SHARE=0` for a control run. See [user-buffer tests](ub_reuse_bench.md) for NVLS and concurrent streams.

The two-slot `subfirst` check creates a subgroup on half of the GPUs, then checks that the first two world communicators use distinct slots and the third reuses one of them. The `ring-socket` check assigns distinct host IDs to two local ranks, registers both buffers and verifies that reusing the same Socket connector keeps GDR disabled. This exercises the NET path on one host. Hardware PXN validation requires an appropriate multi-node topology.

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

Use `NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET` to check the registry. With one slot, expected totals for `dp-first` are 2, 9, 9, 9 and 16. Reduce logging for timing. The `init` measurement excludes ID exchange and file barriers. First transfers include stream synchronization. Compare `gpu_since_app_bytes` after the fifth group's `first_large` for device-wide usage above the application baseline with all five groups alive. This includes CUDA lazy loading and other allocations.

### Connector reclamation with a resident TP group

Both controls default to zero. `NCCL_FABRIC_TRACK=1` records each communicator's
dependencies on physical connectors, including reuse, once per connector.
`NCCL_FABRIC_RECLAIM=1` also enables tracking and requests reclamation.
All members have to opt in at initialization. **Use the latter only when all
ranks finalize overlapping communicators in a consistent order across hosts.**
The opt-in mode adds a count exchange and, when needed, a proposal exchange
during collective finalize, including implicit finalize in `ncclCommDestroy`.
There is no cross-rank exchange in the final local free. Inconsistent shutdown
orders can block. Use the same build on every rank.

After streams and graph references drain, the two endpoints must agree on the
last user, channel, direction, connector index and transport. Direct interprocess
cuMem P2P and dedicated local-proxy NET connections are eligible. A shared
P2P header page is released at the last slice. Shared NET, PXN, CE, active
registrations and unconfirmed endpoints retain their existing lifetime.
Abort and forced detach pin affected edges until slot teardown. Connection
identities stay reserved in the host proxy pool until the service exits to
prevent stale requests from hitting a new connection. Recreating a released
edge pays setup costs again. No FIFO sizes or algorithm selection are changed.

With `NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,ALLOC`, match `FABRIC_USE` and
`FABRIC_DROP` to `P2P_LINK` or `NET_LINK` by local connector. Follow the proxy
connection to `NET_OWNER` for dedicated NET. Deduplicate shared pages by owner,
base and allocation lifetime, even across address reuse. Imports are mappings
of the owner's memory. `FABRIC_FINALIZE` reports the last host submission
sequence for this slot, which does not track graph replay or prove completion.
`tracked_bytes` samples the resident TP manager once, and is zero when TP is
absent. Device-wide memory and NCCL manager totals have different scopes.

Build from the repository root. Use one process per GPU and an even number of GPUs per host (at least four).

```sh
mkdir -p build/test/device_context
g++ -O2 -std=c++17 -pthread -Ibuild/include -I/usr/local/cuda/include \
  tests/device_context/fabric_reclaim.cc -Lbuild/lib -L/usr/local/cuda/lib64 \
  -lnccl -lcudart -o build/test/device_context/fabric_reclaim
export LD_LIBRARY_PATH="$PWD/build/lib:/usr/local/cuda/lib64:$LD_LIBRARY_PATH"
export NCCL_FABRIC_SHARE=1 NCCL_FABRIC_SLOTS=1 NCCL_ALGO=Ring NCCL_PROTO=Simple
export NCCL_NVLS_ENABLE=0 NCCL_MNNVL_ENABLE=0 NCCL_P2P_READ_ENABLE=0
export NCCL_PXN_DISABLE=1 NCCL_NET_SHARED_BUFFERS=0
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,P2P,NET,ALLOC
for reclaim in 0 1; do
  NCCL_FABRIC_RECLAIM="$reclaim" python3 tests/device_context/run_buffer_test.py \
    build/test/device_context/fabric_reclaim 8
done
```

On two hosts, set the same environment on both and launch the following command on each rank. Assign global ranks 0–7 to the first host and 8–15 to the second. Create a fresh shared directory before launch. Repeat with `NCCL_FABRIC_RECLAIM=0` in a separate directory for the control.

```sh
NCCL_FABRIC_RECLAIM=1 build/test/device_context/fabric_reclaim "$GLOBAL_RANK" 16 "$RUN_DIR" 8
```

Each TP group spans one contiguous half of a host. Independent communicators A and B both take one matching rank from each half, e.g. ranks 0 and 4 on one host or 0, 4, 8 and 12 on two hosts. Every transient Ring neighbor is outside TP. Check the logs for both communicators binding to the same fabric and for local P2P and, on two hosts, inter-host NET connections at index 0. This test uses dedicated collective connections. It does not exercise shared NET Send/Recv buffers.

Each cycle uses fresh IDs, destroys A first on cycles 1 and 3 and B first on cycle 2, and checks the surviving transient communicator and TP. After the last transient user exits it rechecks TP. Require `PASS rank N cycles=3 checks=19` on every rank. Each check compares all elements of a 4 MiB FP32 AllReduce with a changing input.

Every rank emits 15 `METRIC` rows. File barriers bracket each device-wide `cudaMemGetInfo` sample. Compare `a_live`, `both_live`, `after_first` and `after_last` with `tp_ready` for each cycle and across the two policies. Both destruction samples precede the next collective. Inspect the delta on the last release and the cost of recreating A in the next cycle. CUDA lazy loading, other allocations and memory pools can affect these figures, so there is no byte threshold.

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

For direct inter-process cuMem writes on one host, the sender allocates a 2 MiB page per peer and assigns a separate 4 KiB control header to each connection. The receiver imports the page once. Page addresses and slice indices stay fixed for the lifetime of the connections. P2P reads with a SIMPLE payload, same-process pointers, indirect transfers, CE copies, MNNVL and legacy IPC keep their original layouts. Use the same build on every rank.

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

For the enabled cuMem run with dedicated GDR on two hosts, save each rank's
log as `rankN.log` in the run directory. Check both the ownership transitions
and the return of tracked memory to the TP baseline with
`python3 tests/device_context/check_fabric_reclaim.py "$RUN_DIR" 16 2`.
For the single-host run use the directory printed by the launcher and pass
`8 1`. The checker expects the controlled topology and INFO subsystems above.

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
export NCCL_FABRIC_SHARE=1 NCCL_FABRIC_SLOTS=1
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
  on one stream, and `dual` uses two streams. Compare one and two fabric slots
  for dual streams. Each rank calls group A then group B in every round.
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

### Ordered NET SIMPLE receive pool

The optional receive pool shares one complete SIMPLE FIFO per ordered
Fabric producer and channel across different physical receive connections.
Enable `NCCL_NET_RECV_POOL=1` with `NCCL_FABRIC_SHARE=1`,
`NCCL_FABRIC_SLOTS=1` and `NCCL_ALGO=Ring`. Use one process per GPU,
ordered graph streams and host-progress GDR. Use `NCCL_PROTO=Simple` to
isolate the pooled traffic during a test. The option defaults to off.
Automatic algorithm selection deliberately retains dedicated storage because
a connector first opened for Ring can later be used by a multi-input graph.

Each binding registers the prepared FIFO with its own receive communicator.
The GPU address and step layout stay fixed. The proxy queues work in append
order, including graph replays. A null post retains its place without a DMA
lease. The next connection can post only after the GPU acknowledges the last
slice and the plugin consumes the receive completion. An aborted outstanding
post quarantines that page. Other Fabric slots have separate pools. User
registrations bypass the lease, and LL, LL128 and sends retain their storage.

Run the standalone queue test without CUDA.

```sh
c++ -std=c++14 -Isrc/fabric tests/device_context/test_net_recv_pool.cc -o /tmp/test_net_recv_pool
/tmp/test_net_recv_pool
```

For a device check build with `BUFFER_PLAN_TRACE=1` and write a separate
NCCL debug log per process with `NCCL_DEBUG=INFO`, `NCCL_DEBUG_SUBSYS=ALLOC`
and `NCCL_DEBUG_FILE="$RUN_DIR/nccl-%h-%p.log"`. Alternate two inter-node
Ring communicators with different incoming peers on the same channels.
Check outputs after eager launches, graph replays and destroying one comm.
Run the checker after the final communicator has been destroyed.

```sh
python3 tests/device_context/check_net_recv_pool.py --require-reuse "$RUN_DIR"/nccl-*.log
```

The checker counts a handoff only if the connection, peer and communicator
all change on the same allocation. Remove `--require-reuse` for an isolation
test with independent slots. Use a separate build without tracing for timing.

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

Use a regular build to enable accounting at runtime. It defaults to off.
Set these variables for each rank before launching the benchmark.

```sh
export NCCL_BUFFER_MANAGER=1
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=ALLOC
export NCCL_FABRIC_TRACK=1
```

One registry lives in each CUDA context. Only the allocating transport registers
device storage. Dedicated NET banks, shared NET pages, P2P send and receive
storage and packed P2P headers count once. Imported mappings add no bytes.
Protocol and control ranges describe parts of the same allocation. Sizes use
the mapped extent where available and fall back to the requested size. Counts
track ownership across suspend and resume. They exclude driver memory, NVLS,
user buffers and other resources outside these transports.

- `BUFFER_USAGE` samples the context totals during communicator teardown.
- `BUFFER_USER` associates a communicator with a locally owned allocation when
  the Fabric connector ledger drops that user. Enable Fabric sharing and either
  tracking or reclaim to obtain these lines. A shared page may serve many
  connectors without a one-to-one allocation ID. Missing lines do not imply
  that a communicator never used a buffer.
- `BUFFER_MANAGER` summarizes one context lifetime. `peakBytes` covers registered
  allocations. `peakLeaseBytes` covers only single-sub, dedicated, unregistered
  GDR SIMPLE receives at connector index zero. Their difference cannot measure
  waste. P2P and NET send storage currently have no online leases.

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
above to cross-check accepted receive counts and peak occupancy.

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

### Pre-mapped P2P Write SIMPLE pages (Stage 3.4 B)

Set `NCCL_P2P_SIMPLE_POOL=1` on all ranks to prepare receiver-owned SIMPLE
storage during communicator initialization. This option is off by default.
It implies `NCCL_P2P_SIMPLE_DEFER=1` for eligible connections outside the
pool. Existing runtime connection setup for the control area, LL and LL128
is unchanged.

After tuning, the receiver counts local direct interprocess cuMem P2P Write
Ring inputs at connector index zero. If Ring/SIMPLE is disabled across all
functions, it requests no storage. Within a Fabric slot, existing compatible
slices count toward this demand. Only the shortfall can grow the pool. Each
neighbour gets at most one new page per setup, with disjoint slices in channel
order. The receiver waits for the sender to import and acknowledge a page
before offering the corresponding layout at connection setup. No new device
protocol or per-step check is required.

The key includes the Fabric slot, physical peer, direction, channel and slice
size. The slot keeps a reference until its final teardown, including when
an individual connector gets reclaimed. An unrelated connection cannot use
a reserved slice even if it is currently idle. A later route requiring other
peers, a Tree-only edge or a failed reservation may therefore need additional
private storage. This limits preallocation, not total memory. Workloads that
never reach SIMPLE may pay for unused capacity.

To check the fully covered route, use the preceding benchmark with the
following settings on every process. Run a fresh set of ranks with at least
two local communicators and save all output in the same run directory.
Choose a large message that exercises SIMPLE on the test hardware.

```sh
export NCCL_P2P_SIMPLE_POOL=1 NCCL_FABRIC_SHARE=1 NCCL_FABRIC_SLOTS=1
export NCCL_ALGO=Ring NCCL_NVLS_ENABLE=0 NCCL_P2P_READ_ENABLE=0
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=ALLOC
export NCCL_BUFFER_MANAGER=1 NCCL_FABRIC_TRACK=1 NCCL_FABRIC_RECLAIM=0
build/p2p_protocol "$RUN_DIR" "$GLOBAL_RANK" "$NRANKS" "$LOCAL_SIZE" \
  local 2 0 0 128 > "$RUN_DIR/rank$GLOBAL_RANK.log" 2>&1
# Run once after every process exits
python3 tests/device_context/check_p2p_pool.py "$RUN_DIR"
```

The audit checks the initial import, slice correspondence, repeated use,
recreation and total SIMPLE bytes. Use the separate endpoint checker on a
trace build to check actual FIFO accesses. Measure latency with the normal
library and tracing disabled. Compare initialization, first small message,
first large message, steady state and footprint after the same work.

CPU-only checks from the source root

```sh
c++ -std=c++11 -Wall -Wextra -Isrc/fabric tests/device_context/test_p2p_pool.cc -o /tmp/test_p2p_pool
/tmp/test_p2p_pool
python3 tests/device_context/test_check_p2p_pool.py
```

### Building the optional Ring SIMPLE credit path

The default build keeps Stage 3.4 B's single-column device function table.
The pre-mapped pool remains available through `NCCL_P2P_SIMPLE_POOL=1`.
Receiver grants and cross-peer aliasing require a separate build. Setting
`NCCL_P2P_SIMPLE_GRANT=1` or `NCCL_P2P_SIMPLE_ALIAS=1` at runtime cannot
enable those features in the default library.

Run the CPU-only generator regression from the source root. Build the
experimental library using Make or configure CMake with `-DP2P_CREDITS=ON`.
Use the same build on every rank.

```sh
python3 tests/device_context/test_p2p_codegen.py
make -j32 src.build P2P_CREDITS=1 BUILDDIR="$PWD/build-credits"
make -j32 src.build P2P_CREDITS=1 BUFFER_PLAN_TRACE=1 BUILDDIR="$PWD/build-credits-trace"
```

The next two trace examples use the experimental trace library. For timing,
use `build-credits/lib` with tracing off. To measure the cost of compiling
the variants into the library, clear both runtime switches and compare
`build-credits/lib` with `build/lib` using the same pool setting.

### Receiver-issued credit for pooled P2P Write (Stage 3.4 C3)

This experiment measures the synchronization cost while different physical
connections still have disjoint SIMPLE slices. It does not reduce pool capacity
or allow two live connectors to alias the same bytes.

Set `NCCL_P2P_SIMPLE_POOL=1` and `NCCL_P2P_SIMPLE_GRANT=1` on every rank.
Both default to zero. The initial peer exchange negotiates grants per
communicator. If a rank opts out, grants are disabled for the entire group.
Use the same build with the pool enabled and the grant flag cleared as the
control for device code generation and host layout changes.

Each active, prepared Ring SIMPLE edge has a separate writable end in its
send header. The proxy clears a fresh control page once during setup, before
exporting its first slot. Zero means no initial credit. Before waiting for outgoing data,
the receive post thread publishes the first window. It advances the window
after each consumed slice at the existing post point. The value is
`min(consumed + NCCL_STEPS, workEnd)`, in absolute steps. It can never
authorize a slice of the next work.

Both endpoints start at the rounded connection step. Count full Ring
iterations including the final partial one. Per iteration, AllReduce
advances by 2 × (ranks − 1) chunks, AllGather and ReduceScatter by ranks − 1,
and active Broadcast and Reduce directions by one. Every chunk advances all
its slices, including empty ones. Inactive directions receive no grant.

The sender selects the credit pointer at connection load and adds one FIFO
depth to the private wait cursor. This cancels the implicit initial window
in the original `waitPeer` comparison and leaves the FIFO index unchanged.
The post thread still publishes the actual tail and saves the actual step.
The receiver restores the ordinary consumed head on exit for LL, LL128 and
non-granted users of the same connection. An early sender can stall waiting
for the receiver. No separate polling loop or CUDA allocation is required.

The experiment covers prepared Ring SIMPLE edges only. A direct user-buffer
transfer may bypass the FIFO. Other algorithms, unprepared connections and
point-to-point calls use their ordinary paths. Keep distinct physical edges
on separate slices, including when Ring and Tree use the same connector.
The limit alone does not authorize handing storage to a different connection.

In a trace build, each GPU event ends with the rounded start plus one, the
observed exclusive exit step, and the predicted end on receive or the last
observed credit on send. All three are zero for unguarded work.
The checker requires the limit to match the
exit step and compares the two endpoints' windows and FIFO ranges. It also
accepts older records without an advance prediction.

Run the CPU-only credit and trace checks from the repository root.

```sh
c++ -std=c++11 -Wall -Wextra -DNCCL_P2P_CREDITS=1 -Isrc/device tests/device_context/test_p2p_credit.cc -o /tmp/test_p2p_credit
/tmp/test_p2p_credit
python3 tests/device_context/test_check_p2p_endpoints.py
```

Use the preceding multi-rank launch with the following additions. Rebuild
`p2p_protocol` before using the optional rotating-root, AllGather and ReduceScatter checks. Use a fresh
directory per run and save logs outside the source tree.

```sh
export LD_LIBRARY_PATH="$PWD/build-credits-trace/lib:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
export NCCL_P2P_SIMPLE_POOL=1 NCCL_P2P_SIMPLE_GRANT=1
export NCCL_ALGO=Ring NCCL_PROTO=Simple NCCL_NVLS_ENABLE=0 NCCL_P2P_READ_ENABLE=0
export NCCL_BUFFER_PLAN_TRACE_DIR="$RUN_DIR/trace$GLOBAL_RANK"
mkdir -p "$NCCL_BUFFER_PLAN_TRACE_DIR"
build/p2p_protocol "$RUN_DIR" "$GLOBAL_RANK" "$NRANKS" "$LOCAL_SIZE" \
  local 2 0 0 8 --check-roots > "$RUN_DIR/rank$GLOBAL_RANK.log" 2>&1
# Once all ranks have exited
python3 tests/device_context/check_p2p_endpoints.py --require-grant "$RUN_DIR"/trace*
```

For timing, use the experimental build without tracing or the rotating-root check.
Measure automatic selection and forced Ring/SIMPLE separately. A workload with
no observed grants measures the unaffected path. Compare per-size GPU P50,
P99 and event-free bus bandwidth against the same binary with grants disabled,
the preceding pool version and upstream NCCL.

### Sharing a receiver slice across physical peers (Stage 3.4 D)

`NCCL_P2P_SIMPLE_ALIAS=1` opts into receiver-managed Ring/SIMPLE P2P Write
storage. This option defaults to zero. It implies pool and grant negotiation.
The experiment requires runtime connection setup, the dynamic peer registry,
CUDA memory handles, one in-process rank per clique and ordered graph streams
with graph mixing enabled. Use one process per GPU. All ranks must agree.
NCCL's usual launch ordering requirements still apply.

* During preparation, each eligible incoming channel in one Ring gets its own
  slice. Another communicator ordered by the same shared device stream can
  reuse those pages, including through a different peer or channel. Different
  fabric slots own independent pages. The receiver grows capacity by the
  missing number of slices of the required size. Pages and cached peer views
  remain resident until the slot is destroyed.
* The receiver sends page and offset information during setup. Each sender
  imports its view and confirms the offer before either endpoint uses it.
  The device channel stores the resulting addresses. The ordinary connector
  keeps its own steps and control words. Unguarded operations such as batched
  AllGatherV can still request an ordinary FIFO. Other protocols and NET
  buffers do not take slices from this pool.
* The next ordered receive publishes a bounded grant. The sender waits for
  that connection's credit. On shared paths a relaxed probe can indicate
  progress. Only a system-scope acquire load can authorize access. Ordinary
  Ring SIMPLE work selects a separate specialization at the work entry.
  The receiver stops posting once the final window has been granted.
  The ordinary NCCL stream dependencies order consecutive consumers. There
  is no per-operation host remap or host lease lookup. Each mapping is fixed
  for the life of its communicator. The optional buffer manager tracks the
  page and its slice layout. GPU grants do not issue host tickets.

Build and launch one process per local GPU with a fresh shared run directory.
These forced settings make the specific transport observable in a test.
Keep them separate from automatic selection measurements.

```sh
c++ -std=c++17 -O2 -pthread -Ibuild/include -I/usr/local/cuda/include \
  tests/device_context/p2p_alias.cc -Lbuild/lib -L/usr/local/cuda/lib64 \
  -lnccl -lcudart -o build/p2p_alias
export LD_LIBRARY_PATH="$PWD/build-credits-trace/lib:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
export NCCL_FABRIC_SHARE=1 NCCL_FABRIC_SLOTS=1 NCCL_P2P_SIMPLE_ALIAS=1
export NCCL_ALGO=Ring NCCL_PROTO=Simple NCCL_NVLS_ENABLE=0 NCCL_P2P_READ_ENABLE=0
export NCCL_BUFFER_MANAGER=1 NCCL_FABRIC_TRACK=1
export NCCL_BUFFER_PLAN_TRACE_DIR="$RUN_DIR/trace$RANK"
mkdir -p "$NCCL_BUFFER_PLAN_TRACE_DIR"
build/p2p_alias "$RUN_DIR" "$RANK" "$NRANKS" 8 24 > "$RUN_DIR/rank$RANK.log" 2>&1
# After all ranks exit in a BUFFER_PLAN_TRACE=1 build
python3 tests/device_context/check_p2p_alias.py "$RUN_DIR"/trace*
python3 tests/device_context/check_p2p_alias.py --self-test
```

Use at least three GPUs. Rank zero belongs to two groups with disjoint sets
of other members. Each burst checks all output elements before the next burst,
then one group is destroyed and the other runs again. Optional `--reverse`
reverses creation and destruction order. Append `--streams` to issue the
groups on separate application streams or `--graph` to replay captured bursts.
The strict checker pairs steps at both endpoints, then checks grant intervals
by receiver process, page ID and offset on the same GPU clock. It requires
multiple physical senders to have used at least one slice. Shared bytes count
observed reuse. Measure net savings separately with tracing disabled.

For a control run, set `NCCL_P2P_SIMPLE_ALIAS_DISJOINT=1` together with
`NCCL_P2P_SIMPLE_ALIAS=1`. Use a fresh run directory and pass `--disjoint`
to the checker. The receiver partitions pages by physical source while
retaining the same device path and credit protocol. The checker requires
multiple sources on at least one receive channel and rejects cross-source
reuse of a slice. The default is to share pages when aliasing is enabled.

For timing, run the untraced experimental build with `128 2 --bench` as the last arguments.
Rank zero measures adjacent GPU events over 1,024 alternating pairs per size
after 400 warmup pairs. A separate 256-pair batch uses events only at the
boundaries for bus bandwidth. Compare with the same test on upstream NCCL
and with the previous pool and grant switches enabled without aliasing.
Use `128 2 --paired --bench` to issue AABB instead of ABAB in each complete
block of four. The total work per group is unchanged. Repeat both orders
with and without disjoint pages to control for scheduling effects.

### Dynamic Ring receive placement (Stage 4.2-C)

Build with `P2P_CREDITS=1`. Enable the alias experiment above and set
`NCCL_P2P_SIMPLE_DYNAMIC=1` on all ranks. A missing opt-in retains the
negotiated fixed layout. The default build does not include this GPU path.

* Each negotiated page contains full SIMPLE FIFOs. Its generation and
  capacity are agreed before use. A device-local bitmap in the control slab
  records outstanding writes and reads. Pages with dynamic leases are kept
  apart from ordinary fixed pages.
* BufferPlan groups live receive channels by page. A common rotation within
  each page gives distinct indices to potentially simultaneous CTAs. Works
  on the same Ring channel execute in order. The captured kernel arguments
  contain placement, never permission. Replaying a graph reuses that layout.
* The receiver claims its bit and publishes the current aligned connection
  step, page generation and slice before releasing bounded credit. The send
  wait role resolves the offset after acquiring the first credit. The
  producer cannot pre-write beyond the end of the work. The receiver drops
  the bit after observing the final tail and completing local reads. Aborted
  work leaves its bit unavailable. An invalid ticket or conflicting lease
  is a device invariant violation and traps. There is no wait for pool space.
* Only ordered Ring SIMPLE P2P Write traffic uses this mechanism. Each
  fabric slot has its own pool. Other protocols, inter-node transfers and
  unguarded users keep their existing storage. Graphs must obey the same
  ordering requirements as the fixed alias experiment. Returning write
  permission does not unmap the page or return it to the CUDA allocator.

Run the layout test independently of CUDA.

```sh
c++ -std=c++14 -DNCCL_P2P_CREDITS=1 -Isrc/fabric \
  tests/device_context/test_buffer_placement.cc -o build/test_buffer_placement
build/test_buffer_placement
```

For a trace, repeat the preceding multi-source example with a fresh run
directory, the dynamic switch and `BUFFER_PLAN_TRACE=1`. Include repeated
eager submissions and multiple captures to observe different layouts.

```sh
python3 tests/device_context/check_p2p_alias.py --dynamic "$RUN_DIR"/trace*
```

The dynamic check requires both cross-source reuse and movement of a live
connection. A change between captured plans does not imply that one graph
node changes its placement on replay. Compare runs with the same group
membership and different storage policies without tracing for footprint
and timing. Trace `shared_bytes` counts locations visited by multiple sources
and does not measure allocation savings.

### SIMPLE sender credit and receiver data waits

Build with both `P2P_CREDITS=1` and `BUFFER_PLAN_TRACE=1`. Use the per-rank
trace settings above. Give each probe a fresh directory and specify one
message size in KiB, followed by the number of pairs to sample after 400
warmup pairs. Keep the rank zero log for the sample boundaries.

```sh
build/p2p_alias "$RUN_DIR" "$RANK" "$NRANKS" 4 128 --probe > "$RUN_DIR/rank$RANK.log" 2>&1
# After all ranks exit
python3 tests/device_context/summarize_p2p_waits.py "$RUN_DIR"
```

Each `wait-*` file joins a plan by communicator hash and local rank. A
`W` row references a zero-based `G` index and records checks, first cache
miss, first poll attempts, first wait in ns, later misses, later attempts
and cumulative later wait in ns. Timing starts on a stale cached counter
in `waitPeer`. It excludes the initial connection load. A single refresh
can suffice. Hits count as zero and empty slices can advance the window.
Only roles with a recorded data access emit a row.

The common rank belongs to both groups. A sender targeting it may wait
while the other group runs. Inspect the first and subsequent checks on
that edge separately from the receiver's tail waits. The roles can overlap
and share a warp. Compare operator latency only with tracing disabled.
Check the fraction of granted FIFO steps with `check_p2p_endpoints.py`.
An independent pool can fall back to ordinary credit on uncovered edges
even when `NCCL_P2P_SIMPLE_GRANT=1`.

### Fixed buffer plans

Build with the default credit settings. The plan records work protocols and
registration types even when there is no proxy endpoint, then validates each
fixed P2P SIMPLE slot on the first connector walk. Native and fixed channel
masks may overlap. The kernel consumes the original device peer table, and
graph captures retain the same communicator-owned addresses. Symmetric GIN
kernels instead capture their own DevComm resource handles. User kernels
issuing GIN operations directly keep their original window lifetimes.

Run the host checks from the repository root without a CUDA driver.

```sh
c++ -std=c++17 -O2 -Wall -Wextra -Isrc/fabric tests/device_context/test_virtual_buffer.cc -o /tmp/test_fixed_buffers
/tmp/test_fixed_buffers
```

For a diagnostic run set `NCCL_DEBUG=INFO` and `NCCL_DEBUG_SUBSYS=ALLOC,TUNING`.
With `NCCL_P2P_SIMPLE_POOL=1`, force Ring/Simple and P2P Write on eligible
peers to check for nonzero `fixed` in the BufferPlan lines. Repeat during
graph capture and check `graph=1`. A replay reuses the captured plan.
The counts describe references to available slots and do not measure
payload traffic, allocation count or memory savings.

On a GIN-capable system, run a symmetric-window ReduceScatter with
`NCCL_SYM_GIN_KERNELS_ENABLE=1` and
`NCCL_SYM_KERNEL=ReduceScatter:ReduceScatter_RailA2A_LsaLD`. Check for
both the scheduled kernel name and `route=gin-rail`. Validate the data in
eager and replay modes. Disable diagnostic logging before measuring latency.

## Context-level buffer preparation

The fixed P2P receive pool, credit-controlled P2P aliases and ordered NET
receive pages submit their compatible capacity and required number of
distinct SIMPLE FIFOs to the same CUDA context. An exact binding and a
range that needs the transport's ordering protocol are different inputs.
The context reserves the missing capacity before allocation. A failed
reservation leaves the original setup path available. The policy works
with `NCCL_BUFFER_MANAGER=0`. It does not transfer write authority,
register memory or allocate from the kernel launch path.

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
export NCCL_FABRIC_SHARE=1 NCCL_FABRIC_SLOTS=1 NCCL_RUNTIME_CONNECT=1
export NCCL_ALGO=Ring NCCL_PROTO=Simple NCCL_P2P_READ_ENABLE=0
export NCCL_P2P_SIMPLE_POOL=1 NCCL_NET_RECV_POOL=1 NCCL_BUFFER_MANAGER=0
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=ALLOC NCCL_DEBUG_FILE='prepare.%h.%p.log'
```

Run AllReduce on each communicator, replay CUDA graphs, destroy the first
communicator, verify the remaining ones and then destroy them. Check the
logs after context teardown.

```sh
python3 tests/device_context/check_buffer_prepare.py --mixed prepare.*.log
```

Use `--mixed` only when each process owns both kinds of pages. Each file
must contain one process's logs. The checker verifies that every allocation
is committed and freed or canceled, and that final counts agree. Bytes
are requested SIMPLE payload capacity. A missing range can still require
a dedicated allocation. Count dedicated banks, other protocols and allocator
rounding separately when reporting total GPU memory. Disable logging
before comparing performance.

### Communicators per CUDA context (4.4-B, part 1)

The internal registry records communicators before the first launch. A
resource ID identifies an actual shared resource instance within that
context. It does not indicate a buffer lease or give permission to write.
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
for share in 0 1; do
  NCCL_RAS_ENABLE=0 NCCL_FABRIC_TRACK=0 NCCL_FABRIC_RECLAIM=0 NCCL_BUFFER_MANAGER=0 \
    NCCL_FABRIC_SLOTS=1 NCCL_FABRIC_SHARE=$share NCCL_CUMEM_ENABLE=1 \
    NCCL_ALGO=Ring NCCL_PROTO=Simple NCCL_NVLS_ENABLE=0 \
    NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT build/bin/test_comm_registry_cuda
done
```

Each GPU sees exactly its own two communicators. The test checks the
actual binding, finalizes the newer communicator and destroys it first.
The older communicator retains its original IDs. Look for one
`CommRegistry: empty at context teardown` per context in each run.

### Physical allocation dependencies per CUDA context (4.4-B, part 2)

The GPU test also launches AllReduce on each communicator. Both must
appear as users before finalization. Only the older one may appear as a
user after the newer one has finalized, including when tracking and
reclaim are off. Check for `ResourceRegistry: empty at context teardown`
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
  Multiple ranges may have the same page ID. A candidate range does not
  prove that a GPU work item acquired or accessed it.
* `pageId == 0` on a dependency means the local backing is unknown.
  Coverage includes prepared P2P and NET receive pages and dedicated NET
  device banks. Remote mappings, other allocators and registrations are
  outside this total. An owner row can exist before a connector is bound
  or after its last user exits. A snapshot alone cannot authorize reuse
  or release.

## Integrated device buffer pool

The integration is opt-in. Set `NCCL_DEVICE_POOL=1` on all ranks to
activate plan bindings and ordered NET staging in a shared Fabric. Add
`P2P_CREDITS=1` at build time for the optional dynamic P2P Write kernels.
See [the two-node test](integrated/README.md) for an executable example.

- Whole-protocol coverage is the default. With an explicit `NCCL_PROTO`
  list, the union across functions and ranks plus SIMPLE is retained on
  eligible pooled NET views. Plugins and unmatched views keep all FIFOs.
  LL and LL128 never borrow another connection's flagged lines.
- Only direct GDR Ring connections with ordered local execution opt into
  the new NET queues. Each slot has separate pages per producer, channel,
  logical neighbor and direction. Other algorithms may reuse established
  connectors. Both endpoint positions and the negotiated protocol mask
  distinguish incompatible views. New views preserve older graph addresses.
- A request to send via the shared SIMPLE FIFO starts without advance
  credit. Proxy grants credit while the request owns a ticket, then returns
  the page after the final send completion. RX waits for GPU consumption
  and network completion. Direct registered buffers can bypass the queue.
  Aborted in-flight tickets block reuse until teardown.
- A capture retains its resolved layout. A replay obtains a fresh ticket
  at execution. Device API windows and offloaded operations keep their
  native lifetime rules. Unknown ranges are never treated as free.
  Physical reclamation at collective finalize remains separately opt-in
  with `NCCL_FABRIC_RECLAIM=1`. Set it only for collectively ordered teardown.

CPU checks from the repository root:

```bash
mkdir -p build/test/device_context
for name in device_pool plan_bindings; do
  c++ -std=c++17 -O2 -pthread -DNCCL_P2P_CREDITS \
    -Isrc/fabric -Isrc/include -Isrc/device \
    "tests/device_context/test_$name.cc" src/fabric/comm_registry.cc \
    src/fabric/resource_registry.cc src/fabric/buffer_manager.cc \
    -o "build/test/device_context/$name"
  "build/test/device_context/$name"
done
```
