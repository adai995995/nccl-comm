# Measuring concurrent FIFO demand

Use a diagnostic build on idle Linux GPUs. The regular build has no footprint
instrumentation. The test reports live allocations and conservative access
windows for independent communicators, without introducing new shared storage.

## Reproduce

Build the test and library in a clean tree. Select the corresponding SM for the GPUs.

```sh
export CUDA_HOME=/usr/local/cuda
make -j16 src.build BUFFER_FOOTPRINT_TRACE=1 NVCC_GENCODE='-gencode=arch=compute_90,code=sm_90'
t=tests/device_context
"$CUDA_HOME/bin/nvcc" -std=c++17 -arch=sm_90 -O2 -Ibuild/include \
  "$t/footprint.cc" "$t/calibrate.cu" -Lbuild/lib -lnccl -o build/footprint
export LD_LIBRARY_PATH="$PWD/build/lib:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export NCCL_DEBUG=WARN NCCL_RAS_ENABLE=0 NCCL_DEVICE_POOL=1 NCCL_BUFFER_MANAGER=0
umask 077
d=$(mktemp -d)
for mode in alt group graph-alt graph
do
  python3 "$t/run_footprint.py" "$d/$mode" --binary build/footprint --local 8 \
    --worlds 4 --half --mode "$mode" --op allreduce --kib 8192 --iters 5
done
python3 "$t/analyze_footprint.py" -o "$d/per_gpu.csv" "$d"/{alt,group,graph-alt,graph}
python3 -B "$t/test_analyze_footprint.py"
```

For two nodes, run the launcher once per node with a fresh shared directory,
`--nodes 2`, and `--node 0` or `--node 1`. Use identical settings and visible GPU
order. Run the analyzer once after all ranks exit. Keep the directory private.
It contains transient bootstrap IDs, PID metadata and process logs.

Each process allocates its input and output before the baseline, builds all
communicators, activates them serially and verifies every output element after
every batch. Each domain has a separate nonblocking stream. The optional half
groups split global ranks into two contiguous sets. Each rank joins one of them.
The size controls the **output** per rank, including for AllGather.

- `alt` and `graph-alt` wait for all ranks between domains.
- `group` submits independent streams with NCCL group calls. `graph` replays
  one previously captured graph per stream. Add `--width 2` for pairs with a
  barrier between waves. The observed number of overlapping domains may differ
  from the submitted width.
- To compare allocation policies, run fresh processes with NVLS disabled and
  cuMem off or on. Leave both unset for automatic path selection. Repeat with a
  separate normal build to measure the device memory delta without trace overhead.
  Use its rank CSVs directly. The trace analyzer requires diagnostic files.

## Reading the CSV

All byte columns are per GPU. The interval analysis covers the measured batches,
excluding serial first activation. Snapshots include device-wide changes since
the application buffers were allocated. Sampling and file barriers perturb
timing. Do not use these tests to benchmark latency.

| Field | Meaning |
|---|---|
| `init`, `steady` | Device memory delta after the last init and maximum at batch boundaries |
| `owned` | Tracked local allocations including alignment, control and unexposed NET banks. Legacy allocations use requested extents |
| `trace_bytes`, `residual` | Requested device trace storage and the remaining unattributed delta, including possible rounding |
| `peak_domains` | Maximum overlap of CTA execution intervals from distinct communicators |
| `ALL.allocated` | Total protocol FIFO capacity excluding control, padding and unexposed banks |
| `ALL.touched` | Distinct FIFO capacities with observed use |
| `ALL.peak` | Maximum sum of simultaneously active physical FIFO capacities |
| `ALL.class_peak` | Sum of peaks per transport, protocol, layout, direction and size, padded by calibration uncertainty |
| `ALL.reuse_model` | Touched capacity minus the class budget, a hypothetical opportunity within this workload |
| `ALL.unused` | FIFO capacity with no observed use in these batches |
| `NET.reserve.allocated` | NET shared banks created before publication to a connector |

One operation per communicator per batch lets the reader merge the local and
peer observations of a physical FIFO into a single window. This includes gaps
between accesses. LL and LL128 events enclose primitives with data or flag
cleanup. SIMPLE events start at the first nonempty selected address, after
the corresponding wait. Direct-only transfers are excluded. Dedicated NET
windows also cover proxy posting through completion. NVLS multicast views
refer back to the local members' unicast segments. Each node calibrates GPU
clocks against its own monotonic host clock before and after the run.

These are whole FIFO capacity estimates. They do not measure individual bytes,
guarantee an idle writer has relinquished credit, or establish safe reassignment
between graphs or ranks. An application may later activate another protocol.
Use independent standard communicators and local P2P, NVLS or dedicated GDR
connectors. Imported or offloaded network paths, shared proxy banks in active use,
indirect peers and arbitrary application timelines are outside this experiment.
The reader rejects missing records, unmatched device and proxy observations,
overlapping slices and unsupported accesses it cannot attribute.
