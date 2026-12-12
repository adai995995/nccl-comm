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
  -Wl,--wrap=cudaEventCreateWithFlags -L/usr/local/cuda/lib64 \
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
NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT build/test/device_context/env_lifecycle
NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT build/test/device_context/context_lazy
python3 tests/device_context/run_multi.py build/test/device_context/multi_comm 8
python3 tests/device_context/run_concurrency.py build/test/device_context/fabric_concurrency 8 4k
python3 tests/device_context/run_concurrency.py build/test/device_context/fabric_concurrency 8 64
python3 tests/device_context/run_correctness.py build/test/device_context/fabric_correctness 8 all
python3 tests/device_context/run_correctness.py build/test/device_context/fabric_correctness 8 subfirst
```

The internal tests above use the Makefile's default `CUDARTLIB=cudart_static`.
Match their CUDA runtime linkage to the NCCL build if changing that setting.
The driver stub directory is used only at link time; execution uses the installed
NVIDIA driver, so do not add the stub directory to `LD_LIBRARY_PATH`.

The lifecycle test injects a CUDA event creation failure after stream creation,
then checks retry, concurrent first initialization, per-context kernel tables,
and last-reference teardown/recreation. An expected CUDA allocation warning is
printed by this deliberate failure.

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
- AllGather1 carries endpoint offers. Connections use the destination listener's address and magic. The service assigns local queue slots to producers. NET setup exchanges the sender's tag so processes can enumerate peers in different orders. Shared NET P2P buffers grow in groups of four channels.
- A slot retains ordinary connections and step counters until its last user releases it. Recreating a subgroup can reuse those connections. There is no idle eviction. NVLS reuse requires matching membership, head mapping and compatible buffer geometry.
- Independent groups choose their own channel counts. A subgroup may use more channels and memory than in a build that inherited the first group's limits.
- Use the same build on all ranks. Keep host launch order consistent across ranks. Use `NCCL_FABRIC_SLOTS=2` for two slots. If participants offer different slots or incompatible allocation policies, independent initialization uses standalone resources. Use `NCCL_FABRIC_SHARE=0` for a control run. See [user-buffer tests](ub_reuse_bench.md) for NVLS and concurrent streams.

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
