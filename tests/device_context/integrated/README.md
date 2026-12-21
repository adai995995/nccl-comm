# Two-node device pool regression

This test runs one process per GPU on two Linux CUDA nodes. Every GPU belongs
to several communicators. Each group rotates the remote block of peers while
retaining the local block. The example puts each GPU in two eight-rank groups
with different remote blocks. NCCL chooses the algorithms and protocols. No MPI launcher is needed.

## Build

Use the same NCCL build and CUDA toolkit on both nodes. Set `CUDA_HOME` to
the toolkit prefix and `NCCL_HOME` to the built NCCL prefix containing
`include/nccl.h` and `lib/libnccl.so`. From the repository root on each node,
or once on a shared build mount, run the following in Bash.

```bash
set -eu
: "${CUDA_HOME:?}" "${NCCL_HOME:?}"
export LD_LIBRARY_PATH="$NCCL_HOME/lib:$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
mkdir -p build/test/integrated
g++ -O3 -std=c++17 -Wall -Wextra -pthread \
  -I"$NCCL_HOME/include" -I"$CUDA_HOME/include" \
  tests/device_context/integrated/bench.cc \
  -L"$NCCL_HOME/lib" -L"$CUDA_HOME/lib64" -lnccl -lcudart \
  -o build/test/integrated/bench
ldd build/test/integrated/bench | grep -E 'libnccl|libcudart'
```

## Launch

Use exclusively available GPUs, synchronized host clocks and a fresh, private
directory on a shared filesystem supporting atomic rename. On node 0, set
`SHARED_ROOT` to the shared directory and run this once.

```bash
umask 077
export RUN="$(mktemp -d "${SHARED_ROOT:?}/nccl-test.XXXXXXXX")"
printf 'RUN=%s\n' "$RUN"
export NODE=0
```

Set `NODE=1` on the other node and export the **same** `RUN` there. Both
nodes need the same `LD_LIBRARY_PATH` setup as during compilation. Select
`NCCL_SOCKET_IFNAME` and `NCCL_IB_HCA` for your network if necessary.
Run this block from the repository root on both nodes within 210 seconds.

```bash
set -eu
umask 077
: "${RUN:?}" "${NODE:?}"
[[ $NODE == 0 || $NODE == 1 ]]
mkdir "$RUN/node-$NODE"
export GROUP_WIDTH=4 GROUP_REVERSE=0 GROUP_MIXED=1 GROUP_OPS=1
export NCCL_DEVICE_POOL=1
export NCCL_RUNTIME_CONNECT=1 NCCL_CUMEM_ENABLE=1
export NCCL_GRAPH_MIXING_SUPPORT=1 NCCL_GRAPH_STREAM_ORDERING=1
export NCCL_PXN_DISABLE=1 NCCL_DEBUG=WARN
unset NCCL_ALGO NCCL_PROTO NCCL_NVLS_ENABLE NCCL_P2P_READ_ENABLE
unset NCCL_NET_SHARED_BUFFERS NCCL_MIN_NCHANNELS NCCL_MAX_NCHANNELS
unset NCCL_P2P_SIMPLE_DEFER
exe=${EXE:-build/test/integrated/bench}
local_gpus=8
pids=()
for ((gpu=0; gpu<local_gpus; ++gpu)); do
  rank=$((NODE * local_gpus + gpu))
  NCCL_DEBUG_FILE="$RUN/nccl$rank.log" \
    "$exe" "$RUN" "$rank" "$((2 * local_gpus))" "$local_gpus" \
    2 16 128 both 2 0 1 0 4 8192 >"$RUN/rank$rank.log" 2>&1 &
  pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
test "$rc" = 0
```

Once both shells succeed, verify all ranks from either node. This checks the
stages selected by the example, including replay after communicator replacement.

```bash
set -eu
for ((r=0; r<16; ++r)); do
  log="$RUN/rank$r.log"
  grep -qx "PASS rank $r" "$log"
  for stage in eager graph survivor reinit mixed_group broadcast reduce allgather reducescatter sendrecv mixed_replay destroy; do
    grep -q "\"stage\":\"$stage\"" "$log"
  done
done
echo "All ranks and stages passed"
```

## What gets checked

- The first call, each validation round, the warmup batch, the timed batch
  and the throughput batch copy **every output element** back for verification.
  Validation rounds change the inputs. The timed inner loop reuses its input
  and checks its final output outside the interval. Reduce checks only the root.
- With `GROUP_MIXED=1`, the test captures a graph on communicator B, destroys
  A, replays B, then re-creates A with a new unique ID. The old executable on
  B remains live across grouped collectives, Send/Recv and three rounds of
  replay interleaved with eager calls. Use at least two groups for this check.
- A CUDA or NCCL failure prints `FAIL`. A data mismatch prints `BAD` with the
  rank, communicator, element and observed and expected values. Either exits
  nonzero. A stalled phase is bounded by a 240-second process alarm.

The positional arguments follow this order.

```text
bench DIR RANK NRANKS LOCAL GROUPS WARM ITERS MODE CHECKS GROUPED SHIFT SYNC KiB ...
```

`LOCAL` is 2–8 GPUs per node. `GROUP_WIDTH` divides `LOCAL` and each
communicator has twice that width. `SHIFT` is a block rotation in
`[0, LOCAL / GROUP_WIDTH)`. Use zero for unchanged peers. `MODE` is
`eager`, `graph` or `both`. `GROUPED=1` adds a second AllReduce per call.
`SYNC=1` synchronizes each submission. `GROUP_REVERSE=1` reverses creation.
`GROUP_OPS=2` omits Send/Recv and `GROUP_OPS=0` skips the extra operation
suite. `GROUP_MIXED=0` skips the rebuild and mixed replay phases. Adjust
the stage checks when changing these options.

Use a fresh `RUN` for each variant. To isolate Ring SIMPLE traffic across
four domains, change `GROUP_WIDTH` to 2, `GROUP_MIXED` to 0 and the
positional `GROUPS` to 4. After the `unset` commands above, export
`NCCL_ALGO=Ring`, `NCCL_PROTO=Simple`, `NCCL_MIN_NCHANNELS=4`,
`NCCL_MAX_NCHANNELS=4`, `NCCL_NVLS_ENABLE=0`,
`NCCL_NET_SHARED_BUFFERS=0` and `NCCL_P2P_READ_ENABLE=0` on both nodes.
Check `eager`, `graph`, `survivor` and `destroy` for that variant. For a
control without optional NET staging set `NCCL_DEVICE_POOL=0`. Eligible
P2P control pages remain active. Use the same workload and verify linkage
when changing NCCL builds.

## Output and optional diagnostic build

Each `METRIC` line is JSON after the prefix. `gpu` holds CUDA event durations
in microseconds and `cpu` measures host submission. Compare matching iterations
across ranks before computing percentiles. `batch` contains the time for all
groups in the throughput run. `gpu_since_app_bytes` is the change in device
memory use since allocating test buffers and events. It can include runtime
overhead. A passing test alone does not establish physical page sharing.

For registry snapshots, use a separate test-only build of this checkout with
`tests/device_context/comm_registry_probe.cc` compiled into the shared library.
In a disposable source copy, copy that file into `src/fabric/` before
`make src.build`. The Makefile picks it up there. Set `NCCL_HOME` and
`LD_LIBRARY_PATH` to that build and compile the executable as above with
`-DRESOURCE_TEST`, adding `-ldl` after the libraries and naming the executable
`build/test/integrated/probe`. The source includes `resources.cc` directly.
Set `EXE=build/test/integrated/probe` and `NCCL_RAS_ENABLE=0` on both nodes.
Keep the diagnostic symbols out of production builds.

The probe uses the same snapshot headers as the library. Build both from
the same checkout. It verifies capacity handling, distinct control resource
IDs and survivor stability. Each `resource_snapshot` includes `domains`
entries of the form `[group, localId, resourceId]`. Use the field order in
`resources.cc` for allocation rows. Count each owner row with `connectionId == 0` once. A page can have multiple disjoint ranges. Its ID alone does
not establish which payload bytes an operation accessed.

## Device pool and coverage

The context owns the page directory. Each ordinary communicator owns its
proxy and connection progress. `NCCL_DEVICE_POOL=1` enables plan bindings
and optional SIMPLE FIFO placement on eligible local-proxy GDR Ring paths.
Each such FIFO has its own control state and data range. Connections keep
their native protocol capacities. User registrations can bypass staging.

A NET SIMPLE page becomes eligible for reuse after the old connection has
closed and its memory registration has been removed. A new connection in
the same CUDA context can take an idle page of matching direction and size.
It registers that backing again. The final communicator teardown releases
the cache. Compare `first_destroy`, `survivor`, `reinit` and `destroy` while
keeping another communicator alive. Use `GROUP_MIXED=1` to include recreation.

For a diagnostic run use a fresh run directory. Replace `NCCL_DEBUG=WARN`
in the launch example with `NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=ALL`.
After both nodes finish, run this from the repository root.

```bash
python3 tests/device_context/integrated/check_plan.py "$RUN" --ranks 16
```

The checker validates per-rank completion, plan identity and edge counts.
For each reported `NET_PAGE` it checks that a return precedes reuse of the
same ID, direction and size, and that no page is active at context teardown.
A zero reuse count can mean the workload bypassed eligible NET staging.
Check the reported allocation count before drawing conclusions.
A graph capture records a plan once. Replays use the existing connections.
Plan counts do not establish physical page reuse or measure payload traffic.
Keep logging off for latency measurements.
