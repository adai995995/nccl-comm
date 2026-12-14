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
python3 tests/device_context/run_correctness.py build/test/device_context/fabric_correctness 8 all
python3 tests/device_context/run_correctness.py build/test/device_context/fabric_correctness 8 subfirst
NCCL_FABRIC_SLOTS=2 python3 tests/device_context/run_correctness.py build/test/device_context/fabric_correctness 8 subfirst
python3 tests/device_context/run_correctness.py build/test/device_context/fabric_correctness 2 ring-socket
```

The internal tests above use the Makefile's default `CUDARTLIB=cudart_static`.
Match their CUDA runtime linkage to the NCCL build if changing that setting.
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
- A slot retains ordinary connections and step counters until its last user releases it. Recreating a subgroup can reuse those connections. There is no idle eviction. NVLS reuse requires matching membership, head mapping and compatible buffer geometry.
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
