# Communicator progress and context-owned memory

Each ordinary communicator created by `ncclCommInitRank` owns its execution
streams, connector tables and proxy service. This applies even if another
communicator has exactly the same ranks. Explicit parent/child resource
sharing, such as `ncclCommSplit` with `splitShare=1`, retains its original
semantics. The application still follows NCCL's communicator ordering rules.

```mermaid
flowchart TD
  A[Comm A] --> EA[Streams and events A]
  A --> CA[Connectors and proxy A]
  B[Comm B] --> EB[Streams and events B]
  B --> CB[Connectors and proxy B]
  CA -->|private view A| P[CUDA context page pool]
  CB -->|private view B| P
  P --> H[P2P pages with separate control ranges]
  P --> N[Idle NET SIMPLE pages]
```

## Ownership and lifetime

| Owner | State | Lifetime |
|---|---|---|
| Ordinary communicator | Internal streams and events, rank tables, connectors, peer addresses, proxy threads, operation counters, queues and registrations | Until communicator teardown completes |
| Connector | FIFO view, outstanding credits, head, tail, step, NIC handles | Stable while connected, including captured work |
| CUDA context | Device facts reference, kernel setup, control slabs, page directory, allocation and dependency records | From first attachment to last release in one process and library instance |

1. `commAlloc` attaches the communicator to the CUDA context. Bootstrap
   exchanges the addresses for this communicator. No slot vote, service
   replacement or launch-time rebuild occurs. Topology caching and explicit
   split compilation remain independent of the transport.
2. On connection setup the transport acquires storage and publishes a stable
   pointer. The plan records the selected range when enabled. The pool lock
   protects ownership changes outside the steady-state submission path.
3. A successful NET close first deregisters memory and closes the network
   connection. Only then can the page return to the idle list. A later
   connector may reuse the bytes with its own registration. Abort, failed
   setup and known proxy errors bypass the cache. Draining the last context
   reference frees the idle pages before destroying the registries.
4. P2P control pages use peer identity to select the export. Each connection
   uses a separate range. The last reference releases the page. P2P payload,
   LL/LL128 flag lines and NVLS multicast resources retain their transport
   ownership. User registrations stay local to the communicator.

## Scope and costs

`NCCL_DEVICE_POOL=1` enables plan binding and eligible NET SIMPLE pages.
This path covers runtime-connected Ring index-zero host-driven GDR connectors
with a local proxy on the same device, one rank per process and no MNNVL.
A free page must match direction and capacity. Live peers cannot write into
the same range. The pool grows on misses at connection setup and retains
idle pages until context teardown. A cold connection can still pay allocation
and registration costs. A kernel finishing or a stream reporting idle cannot
transfer remote write permission.

Control slabs and eligible cross-process cuMem P2P write headers use context
storage independently of NET pooling. `NCCL_BUFFER_MANAGER=1` enables
additional tracking for diagnostic runs. The old Fabric slot controls,
P2P credit kernels and ordered NET queue worker have been removed. The
hardware NVLink fabric and the topology atlas are unrelated to those controls.

## Validation

See the [correctness checks](../../tests/device_context/README.md) and
[multi-communicator benchmark](../../tests/device_context/elastic/README.md).
Compare independent streams in both grouped and separate submissions. Use
separate CUPTI runs for overlap, including graph replay. Report latency
percentiles from uninstrumented runs. Compare memory after initialization,
first communication and steady execution separately.

For repeated destruction tests keep a local communicator alive while creating
and destroying two network communicators in alternating orders. Verify
the survivor's results after each destruction. In allocation logs check
`NET_PAGE` events by context and page ID. Every reuse must follow a return
with the same size and direction. At context teardown check that preparation
and lease counts balance and resident bytes reach zero.

## Reference measurements

Two eight-GPU nodes, one process per GPU, four independent 16-rank
communicators, one nonblocking stream per communicator, FP32 AllReduce
with 8 MiB per rank and automatic algorithm selection. The stock build
was `ad2d192c`. The previous build was `a96f0712` with a single Fabric
slot and the legacy elastic setting enabled. Both custom builds used
`NCCL_DEVICE_POOL=1`. All builds used runtime connection setup.

| Build | Four initializations (s) | After init (MiB/GPU) | After communication (MiB/GPU) | Serial P50 / P99 (us) | Four grouped / separate streams (GB/s) |
|---|---:|---:|---:|---:|---:|
| Stock | 9.496 | 1,264 | 6,108 | 171.2 / 255.6 | 221.79 / 257.48 |
| 4.6 | 4.430 | 220 | 5,064 | 210.5 / 868.5 | 131.38 / 144.52 |
| 4.7 | 4.433 | 202 | 5,046 | 173.7 / 482.7 | 220.74 / 250.78 |

Entries are medians of three runs. Each run used 400 warmups and either
512 or 2,048 timed rounds. Latency percentiles use the slowest rank for
each serial operation. A separate 256-round loop measured aggregate
AllReduce bus bandwidth per GPU. CUPTI runs confirmed a peak of four
overlapping communication kernels on every GPU for both separate eager
submissions and independent graph replay. Stock and 4.6 also reached
four overlapping kernels.

All builds added 4,844 MiB per GPU between initialization and first
communication. The memory difference in this workload was already
present at initialization. Tail latency varied across runs. The new
build's serial P99 was higher than stock in two of the three runs.

In a separate three-cycle teardown test, 16 processes allocated 128
NET SIMPLE pages, reused them 256 times and returned them 384 times.
All 128 pages were freed on final context release. This measures reuse
across connection lifetimes. The four live communicators above still
required distinct data ranges.
