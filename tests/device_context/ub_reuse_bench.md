# DeviceFabric reuse and NVLS user-buffer regression

`ub_reuse_bench.cc` checks two independent communicators with identical membership,
using one process per GPU. It uses public NCCL/CUDA APIs and validates every element
of each reported AllReduce result.

## Build and invocation

Set `NCCL_BUILD_DIR` and `CUDA_DIR` to the NCCL build and CUDA toolkit directories:

```sh
g++ -O2 -std=c++17 -pthread ub_reuse_bench.cc \
  -I"$NCCL_BUILD_DIR/include" -I"$CUDA_DIR/include" \
  -L"$NCCL_BUILD_DIR/lib" -lnccl -L"$CUDA_DIR/lib64" -lcudart -ldl \
  -o ub_reuse_bench

export LD_LIBRARY_PATH="$NCCL_BUILD_DIR/lib:$CUDA_DIR/lib64"
./ub_reuse_bench RANK NRANKS SHARED_RUN_DIR MODE [MiB=64] [iters=10]
```

For two nodes with eight GPUs each, run ranks `0..7` on the first node and `8..15`
on the second, with `NRANKS=16`. Each process selects device `rank % 8`; expose all
eight GPUs in the same local order. Both nodes must use the same **fresh, existing
directory on a shared filesystem**. Unique IDs and timed phase barriers use that
directory. Do not reuse it between trials or run variants in it concurrently.
Start the two sets of workers promptly: each worker has a 110-second watchdog.

## Three modes

| Mode | Behavior | Intended check |
|---|---|---|
| `memory` | Allocate all four application buffers with `cudaMalloc` before communicator creation; initialize and warm A, then B; alternate A/B | Incremental memory from a second, actually used communicator |
| `registered` | Use `ncclMemAlloc` and register separate send/receive buffers with each communicator; use A/B sequentially | NVLS user-buffer registration and correct communication |
| `concurrent` | Use registered buffers; warm both communicators; launch A then B on separate streams in the same order on every rank | Correct dual-slot operation and paired execution timing |

For `memory`, leave algorithm selection at its default. Unset `NCCL_FABRIC_SLOTS`
when checking the default policy; set it only for an explicit slot-count control.

For `registered` and `concurrent`, select `NCCL_ALGO=NVLSTree` on a supported
multi-node NVLS system and use `NCCL_LOCAL_REGISTER=1`. Leave
`NCCL_NVLS_UB_SIZE` unset to test automatic enabling: a positive override would
mask the default-policy regression. For the dual-slot concurrent check, also set
`NCCL_FABRIC_SLOTS=2` and `NCCL_LAUNCH_ORDER_IMPLICIT=1`. All ranks must use the same
configuration. This test does not reverse communicator submission order across
ranks.

Use `NCCL_DEBUG=INFO` and `NCCL_DEBUG_SUBSYS=INIT,REG` for registration evidence.
Check the existing `NVLS UB registered` / `NVLS UB fell back for` records; a successful
`ncclCommRegister` call alone does not prove that an operation used registered
NVLS buffers. Use a separate run with reduced logging for performance comparisons.

## Reading results

The program emits `META` records, `METRIC` JSON records, and a final
`PASS rank=N mode=...`. Require successful exit and PASS from every rank.

- `gpu_used_bytes` is the device-wide `cudaMemGetInfo` measurement; keep other GPU
  jobs stopped. Compare `after_B_use - after_A_use` for the second communicator's
  warmed increment. Confirm the value remains stable at `after_alternating`.
  Application buffers are already present at both checkpoints. Initialization-only
  snapshots do not capture deferred communication allocations.
- `rss_bytes` is the process RSS. Compare identical checkpoints and account for
  host allocator/runtime caching when interpreting destruction measurements.
- `cuda_ms`, `host_submit_ms`, and `wall_ms` are per iteration. CUDA event timing
  includes host launch gaps between the recorded start and end; it is not isolated
  kernel execution time. Phase file barriers and result validation are outside the
  timed interval. Communicator initialization timing includes unique-ID delivery.
- The `pair` phase measures a completed A/B pair. Comparing it with `solo_A` and
  `solo_B` is an overlap estimate, not proof of simultaneous kernel execution;
  such proof requires a GPU execution timeline.

Compare baseline, previous, and fixed builds in separate fresh processes and
directories, retaining the loaded-library path in each META record. Report memory
increments per rank and timing maxima across ranks before aggregating repeat runs.
