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
  P --> N[NET SIMPLE slabs per direction]
  N --> V[Registered views per compatible NIC]
```

## Ownership and lifetime

| Owner | State | Lifetime |
|---|---|---|
| Ordinary communicator | Internal streams and events, rank tables, connectors, peer addresses, proxy threads, operation counters, queues and user registrations | Until communicator teardown completes |
| Connector | FIFO view, outstanding credits, head, tail, step, private NIC handles | Stable while connected, including captured work |
| CUDA context | Device facts reference, kernel setup, control slabs, page directory, allocation and dependency records | From first attachment to last release in one process and library instance |

1. `commAlloc` attaches the communicator to the CUDA context. Bootstrap
   exchanges the addresses for this communicator. No slot vote, service
   replacement or launch-time rebuild occurs. Topology caching and explicit
   split compilation remain independent of the transport.
2. The transport publishes a fixed pointer or a stable arena base at setup.
   The plan records the range or demand per direction. The proxy leases
   a slot at execution, including on each graph replay.
3. For the idle connection cache, NET close deregisters memory and closes the network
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
Dedicated index-zero connections can use execution-scoped FIFOs with runtime
connection setup, cuMem, a host-driven GDR connection, a local proxy on the
same GPU, one rank per process and no MNNVL. A registered user transfer
skips staging. The pool keeps the high-water capacity until context teardown.

Sending additionally requires the built-in IB provider with global registrations.
Set `NCCL_NET_SEND_POOL=0` to retain the fixed send path and the receive pool.
Ineligible send connections use the existing bank or the eligible idle Ring
page cache. The native multiplexed network P2P path keeps its own scheduling.

Control slabs and eligible cross-process cuMem P2P write headers use context
storage independently of NET pooling. `NCCL_BUFFER_MANAGER=1` enables
additional tracking for diagnostic runs. The old Fabric slot controls,
P2P credit kernels and ordered NET queue worker have been removed. The
hardware NVLink fabric and the topology atlas are unrelated to those controls.

## Asynchronous FIFO preparation

The built-in IB provider advertises global registrations. For this provider
a CUDA context owns separate send and receive arenas per FIFO size and GDR/export mode. A slab is a
single mapped physical allocation containing independent FIFO slots. A
registration view covers the slab on one compatible IB device. Other plugins
continue to register each receive slot per endpoint on their existing progress path.

```mermaid
flowchart LR
  Plan[BufferPlan per-work peak] --> W[Context worker]
  W --> M[Allocate and map slab]
  M --> R[Register on compatible NIC]
  R --> V[Publish ready view]
  Q[Proxy progress] --> S{Free registered slot?}
  V --> S
  S -->|receive| I[Post receive with offset and MR]
  S -->|send| T[Write offsets and grant send credit]
  T --> G[GPU fills FIFO]
  G --> D[Send and test all NIC requests]
  D --> F
  S -->|no| W
  I --> A[NIC consumed and GPU acknowledged]
  A --> F[Release slot generation]
```

- **Planning.** Take the largest observed single-work demand within each
  arena. A higher floor wakes the worker. With a single compatible NIC it
  can also prepare the MR. Several NICs defer registration until an actual
  request identifies the device. Planning never takes a lease.
- **Execution.** Try the last slot, then free slots in any registered view
  for that device. A miss queues at most one request per dedicated connector.
  Progress polls it before the first send credit or receive post and can serve other work
  meanwhile. The request stays in the progress phase so it cannot advance
  the connector step twice. Graph replay follows the same path.
- **Capacity.** The worker rechecks availability before growing. Batch sizes
  follow pending demand, rounded to a quarter, half or full single-work
  peak and limited by the next peak boundary and live connector count.
  The pressure path retries one FIFO if the batch fails. A quarantined
  slot can require a replacement even at the live connector limit.
  Activation of more communicators alone never reserves one slab per Comm.
  A sudden increase can still wait for a new mapping and registration.
- **Lifetime.** A lease covers one slot, including all its protocol steps.
  Only the original completion checks retire it. The worker holds a live
  endpoint during registration. Closing an endpoint drains its queued work.
  An unposted result can be returned. Interrupted posted work remains
  quarantined. The last compatible endpoint deregisters the views before
  closing its network connection. The worker joins before context teardown
  unmaps any slab.

## Send credit and completion

A send lease covers one full SIMPLE FIFO. All offsets are relative to the
stable base, including PAT's lookahead steps. The proxy writes the offsets
and orders them before publishing credit. No additional remote permission
message is sent. The peer still posts its receive through the normal NET
protocol. The sender's credit governs local staging only.

```mermaid
sequenceDiagram
  participant GPU as Sender GPU
  participant P as Sender proxy
  participant Pool as Context TX pool
  participant IB as IB transport
  P->>Pool: Try a registered slot
  Pool-->>P: Offset, generation, MR
  P->>GPU: Publish offsets then advance head
  GPU->>P: Payload ready, size and tail
  P->>IB: isend using the matching MR
  IB-->>P: test completes for every slice
  P->>Pool: Retire the same generation
```

The sender starts with zero credit. For a posted prefix of the operation,
the proxy writes `head = base + posted - NCCL_STEPS`. The GPU's existing
`head + NCCL_STEPS` check can only reach the end of that prefix. The proxy
clears completed entries before it posts additional steps. It never returns
an open window at completion. LL, LL128 and direct user sends on the same
connector obey this limit too, even though they keep their own payload
storage. Otherwise a protocol switch could allow a later SIMPLE sender
to overwrite a reassigned slot. A resource miss can delay the first GPU
write. The fast path needs no new stream event or host barrier.

See the [network pool benchmark](../../tests/device_context/net_shared.md)
for fixed-width measurements, graph replay and a live concurrency ramp.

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

## Historical 4.7 reference measurements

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
