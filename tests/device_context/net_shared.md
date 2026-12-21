# NET shared buffer allocation and latency checks

Use idle Linux GPUs with a normal NCCL build. This test creates independent
communicators, allocates the test tensors before measuring memory, and checks
every output element after the first transfer, the steady loop and each burst.
It measures serial handoff across communicators. It does not force competing
kernels to share a FIFO.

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

## Timing and accounting

Repeat with `NCCL_DEBUG=WARN` and no allocation logging for timing. Alternate
both versions on the same machines. Use independent fresh processes to sample
first use. Keep the same number of active communicators, peer mapping, stream
order and message size. The arguments after the operation name are KiB per
rank, warmup count, steady count, control address, control port and burst length.
Warmup and steady counts span all local domains. Set the burst length to zero
to skip the bandwidth phase.

- `init` measures each communicator after the unique ID exchange.
- `first` includes any connection work triggered by the initial operation.
- `steady` rotates across domains and synchronizes the selected stream per
  operation. The control socket is idle throughout this loop. Summarize the
  slower endpoint of each pair or slowest member of each collective per
  iteration before computing percentiles.
- `burst` queues the requested number of operations on a single stream and
  synchronizes once. Per-rank algorithm bandwidth in GB/s is
  `KiB * 1024 * burst / (1000 * wall_us)`. Send/Recv uses one direction per
  GPU, while both directions run concurrently. Use the slowest participant.
- `wall_us` spans the host call through stream completion. `submit_us` measures
  submission only. CUDA event time can include host dispatch gaps. The memory
  delta is relative to the state after application buffers are ready. The
  steady rows share one post-loop snapshot. No logging or memory query runs
  inside the steady loop.
