# Context-owned communication buffers

The default policy allocates eligible protocol buffers on demand and keeps
each one private to its connector through teardown. Ordinary communicators
keep independent execution streams, connectors, counters, head/tail credits,
bootstrap and proxy queues. Explicit parent/child resource sharing keeps its
existing semantics. Application ordering rules still apply. The pool exists
within one process, library instance and CUDA context.

## Default path

The native tuner selects algorithms, channels and protocols. Ring and Tree
preconnect use the union of the protocols requested in a group. A bit in the
missing mask schedules another preconnect on first demand. Already installed
pointers stay in place, including addresses referenced by a CUDA graph.

| Endpoint | First setup | Later demand |
|---|---|---|
| Direct interprocess cuMem P2P, index zero | Allocate the required receiver protocols. Read mode keeps sender SIMPLE. | The receiver adds disjoint slices and the sender imports the missing payload. |
| Dedicated NET GDR, index zero, local same-device host proxy | Keep LL and LL128. Omit SIMPLE when no scheduled operation needs it. | Bind one exclusive page and register it once through the local proxy. |
| PXN send, shared point-to-point NET queues, NIC offload and unsupported layouts | Use the original transport layout. | Keep existing ownership rules. |

For NET, the sender and receiver upgrade independently. The transport setup
stream publishes only `buffs[SIMPLE]` after successful registration. No new
bootstrap exchange is needed for a NET upgrade. The proxy owns the MR until
connection teardown and deregisters it before freeing the page. The FIFO
uses normal credits. Capture can pay the first-use cost, but replay uses
the installed pointer without per-operation allocation or handoff.

Use `NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=ALLOC` to compare `NET_SIMPLE event=defer`
and `event=bind`. A connection may never need a deferred page. A later SIMPLE
operation can incur allocation and registration latency. The reservation
unit is a connector for the selected algorithm, so unused channels within
that algorithm may still have backing.

## Optional operation leases

`NCCL_DEVICE_POOL=1` enables the experimental sharing path below. Its
operation leases and credit handoffs are disabled by default.

1. **Allocate on first demand.** The native tuner selects algorithm, protocol
   and channels. Connector setup may omit unused payloads. A later protocol
   can add a missing pointer without moving existing graph-visible addresses.
2. **Reuse physical ranges.** A stable virtual base may have many transport
   views. A registration describes access to some bytes. Only a live lease
   authorizes their use. One extent is accounted for once even when multiple
   NICs, directions and protocols can use it.
3. **Grow on actual overlap.** One scheduled work supplies an initial capacity
   hint. Outstanding writers and readers determine subsequent demand. No
   capacity multiplier is derived from the communicator or stream count.

```mermaid
flowchart TB
    A[Comm A / native plan] --> D[BufferPlan]
    B[Comm B / native plan] --> D
    D -->|bytes for the selected edges| W[Context preparation worker]
    W -->|map slabs and prepare compatible views| P[Physical storage in ContextEnv]
    A --> VA[Connector A / virtual buffer]
    B --> VB[Connector B / virtual buffer]
    VA -->|proxy or pinned view| L[Exclusive range lease]
    VB -->|proxy or pinned view| L
    L <-->|claim and retire by generation| P
```

## Ownership by access contract

| Access | Backing | Safe handoff |
|---|---|---|
| Built-in IB GDR, dedicated local proxy, index zero, global MR | SIMPLE and LL128 send/receive, LL receive | Operation lease. Final NIC read on TX, completed receive and GPU consumption on RX |
| P2P CUDA copy engine | Local SIMPLE staging | Operation lease through the final D2D event. The remote destination stays private |
| NVLS multicast | Unicast backing of the data partition | Pinned while bound. The last owner must drain and successfully unbind before reuse |
| Direct interprocess cuMem P2P, Ring/Tree index zero | Fixed private payload, deferred receiver planes | The peer can write without consulting the local proxy. Keep addresses stable until teardown. Read mode retains sender SIMPLE |
| Host-polled LL send, user registrations, GIN and symmetric windows, NVLS credits, other direct and unsupported transports | Existing storage | Follow the existing transport lifetime |

A pinned NVLS range can later become NET or copy-engine storage and vice
versa. Two live multicast bindings cannot use the same range merely because
their kernels appear to alternate. Bindings require compatible granularity
and a contiguous physical handle. Direct P2P keeps native offload tracking.
The P2P control allocator uses separate counters for each connector.

## From plan to physical memory

- `src/fabric/virtual_buffer.h` represents a fixed view or an arena base and a
  logical length. `src/fabric/buffer_plan.cc` records actual edges during the
  scheduler walk. The demand per arena sums send and receive FIFO bytes in
  one work and takes the largest work in the plan. A registered bypass skips
  the staging FIFO. A captured plan never retains an execution ticket.
- `src/fabric/buffer_pool.cc` reserves virtual address space only. The
  context worker attaches to the existing CUDA context. It creates physical
  handles, maps new extents, sets access and prepares MRs for requested
  domains. Each domain keeps its network device, GDR/DMA-BUF mode, direction
  and endpoint lifetime. A repeated request for the same view reuses its MR.
  Providers with endpoint-local registrations retain a separate SIMPLE RX
  path. On unsupported configurations the transport can keep native storage.
- `src/fabric/physical_buffer.h` arbitrates exclusive ranges in 64 KiB units.
  One logical FIFO remains intact, including all its steps. CUDA allocations
  round to device granularity. A failed multiword claim rolls back its own
  prefix. A generation rejects duplicate or stale releases. The preferred
  offset is a hint and must be claimed again for each operation.
- A miss queues a request and allows the proxy to progress unrelated work.
  The worker retries existing storage before growing. Growth is batched by
  the observed queue and work size, with a single-FIFO retry. Pinned storage
  is excluded from available capacity. A cold miss can still stall a GPU
  waiting for credit. There is no guarantee that a short plan hides first
  mapping or registration latency. Warm hits require neither operation.
- Returned ranges stay resident until the last context reference exits.
  There is no proactive shrink. Memory retained by the pool and memory
  currently leased are separate quantities. Outstanding published writes
  on failed teardown remain quarantined until context cleanup.

## Publication and completion

```mermaid
sequenceDiagram
    participant P as Local proxy
    participant C as Context pool
    participant G as Local GPU
    participant N as NIC
    P->>C: Claim a registered range
    C-->>P: Offset, generation, MR
    P->>G: Publish offsets before granting credit
    G-->>P: Data ready
    P->>N: Send from the leased range
    N-->>P: Final completion
    P->>C: Return the same generation
```

**NET send.** Initial credit is zero. Publishing
`head = base + posted - NCCL_STEPS` prevents GPU stores beyond a granted
prefix. The bound applies even when a protocol uses private storage or a
user registration. LL128 resolves the offset at the first granted send.
The proxy retires the range after the last network completion.

**NET receive.** SIMPLE uses per-step offsets and the normal completion
tail. LL and LL128 use inline flags, so bytes left by another writer could
look ready. For these two protocols the proxy announces an operation through
the local tail. The first consumer invalidates flag lines in the steps this
operation can touch, then publishes a local acknowledgment before the first
NIC post. Invalid flags use the step slot index. A valid flag is congruent
to the next slot modulo the step count, including at 32-bit wrap. Subsequent
steps poll inline flags. This adds local synchronization and writes without
a new inter-rank message. Physical reuse requires the network completion,
GPU head and applicable receive-consumed callback.

**CUDA Graph.** Capture records stable bases or fixed pointers. The existing
proxy replay path obtains a fresh generation on every launch. A replay can
grow the pool even without another CPU plan. Registered transfers may bypass
staging entirely. Direct P2P upgrades publish only the missing protocol
pointers, never a replacement connection or its counters.

## Controls and validation

To run the experimental pool on an eligible build, set
`NCCL_DEVICE_POOL=1 NCCL_RUNTIME_CONNECT=1` consistently across ranks.
`NCCL_NET_SEND_POOL=0` disables pooled sends.
`NCCL_NET_PROTOCOL_DEFER=0` keeps the LL family on private storage.
Leaving `NCCL_P2P_SIMPLE_DEFER` unset defers all eligible P2P receiver
protocols with or without the pool. Explicit 1 restricts deferral to SIMPLE.
The private NET path uses the SIMPLE bit of the same negotiated mask.
Explicit 0 or disabling runtime connection setup disables both private
deferrals. The existing peer exchange intersects the supported masks.
The NET pool switches affect only the experimental path.

Use [the launch and audit instructions](../../tests/device_context/net_shared.md).
Run uninstrumented timing against an unmodified upstream build of the same
revision. Report first use, first overlap, steady latency, tail, burst
bandwidth and total device memory separately. A marked steady interval can
check whether growth or registration still occurred. A successful allocator
trace alone cannot establish GPU execution overlap or application speedup.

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
