# Graid L1 backend implementation

The `graid` backend connects LMCache's existing L1 GDS contracts to the native
Graid slab API. The Python adapter is
[`graid.py`](../../../../../lmcache/v1/gpu_connector/gds_backends/graid.py).
`GDSBackend`, `GDSHandle`, `Submission`, and `GDSContext` retain their existing
interfaces and implementation. Filesystem layout, GPU packing, parity,
stream ordering, AIO scheduling, and DMA retirement belong to `libgraid_gds.so`.

[Configuration](#supported-configuration) · [Workspace and request flow](#lookup-preparation-and-workspace-leases) · [GPU ordering](#gpu-ordering-and-native-admission) · [One-H100 results](#one-h100-benchmark-results) · [Historical appendix](graid-appendix.md)

## Supported configuration

Use a CUDA PyTorch build, an XFS directory on a Graid RAID5 or RAID6 virtual
drive with **4 KiB strips**, and direct IO. The native geometry check requires
producer-only write support; other RAID levels and strip sizes are rejected.
The current ABI 2 adapter has hardware results on RAID5. Earlier driver-level
RAID6 P/Q tests do not qualify the full ABI 2 integration on RAID6.

The Python adapter requires **L1 ABI 2**. Ordinary CUDA allocations are imported
by the matching Graid core using **IPC version 4**, including the CUDA IPC
handle and DMA-BUF descriptor. Install a matching shared library, core, and
kernel driver; the older library's `graid_gds_*` API alone does not satisfy this
adapter.

The Graid core needs `GRAID_GDS_EXPERIMENTAL_FULL_STRIPE_PARITY=1` for
producer parity. Same-node peer writes also require
`GRAID_GDS_EXPERIMENTAL_PEER_WRITE=1`. The following single-GPU example uses
the measured 48-worker configuration. Adjust the directory for your VD.

```bash
CUDA_DEVICE_MAX_CONNECTIONS=32 GRAID_GDS_WORKERS=48 GRAID_GDS_DG_AFFINITY=1 \
  lmcache server --chunk-size 784 --eviction-policy LRU \
    --l1-size-gb 160 --gds-l1-backend graid --gds-l1-use-direct-io \
    --gds-l1-path /mnt/graid/lmcache-worker-0 \
    --gds-l1-workspace-size-gb 4 --gds-l1-lookup-prefetch
```

Use separate slab directories for independent processes. Native setup opens
`<path>/lmcache_gds_slab.bin` exclusively and resets its contents. This is a
runtime cache, not a persistent cache-recovery format. Native code creates and
allocates the file, validates XFS extents, discovers RAID geometry, and maps the
requested logical capacity onto physically complete data stripes. Padding and
extent alignment can make physical allocation larger than `--l1-size-gb`.

The planner trims each FIEMAP extent to complete physical data stripes before
coalescing compatible spans. Physical contiguity alone is insufficient: XFS can
split direct IO at an extent boundary, so a non-stripe boundary must stay outside
the usable layout. This may leave unused bytes at either side of that boundary.

Set `CUDA_DEVICE_MAX_CONNECTIONS=32` before CUDA initialization in the qualified
H100/MPS configuration. The stream probe found that CUDA connection assignment
can serialize independent operation streams while completion signals are
withheld. This setting does not control Linux AIO admission.

## LOOKUP preparation and workspace leases

LMCache MP owns the shared GPU workspace. The native library owns physical
I/O, producer scratch and completion signals. A workspace is a per-device
budget shared across cache contexts. MP registers lanes as they grow. Each
lane has a CUDA allocation and a stream. Multiple objects can occupy disjoint
ranges of a lane. Registration alone never authorizes overwriting a range.

| MP options | Buffer owner and read behavior |
|---|---|
| Neither workspace option | The original foreground buffers remain in use. Graid can supply its private rank-local LOOKUP pool. |
| `--gds-l1-workspace-size-gb 4` | MP shares 4 GiB on each device for foreground transfers. LOOKUP does no speculative I/O. |
| Add `--gds-l1-lookup-prefetch` | MP reserves eligible full objects at LOOKUP and hands the same ranges to RETRIEVE. |

The prefetch flag requires a configured workspace. Its budget includes the
foreground reservation for each context. The slab capacity, producer banks,
controller staging, CUDA metadata and driver BAR1 resources are separate.
The private `GRAID_GDS_LOOKUP_WORKSPACE_MIB` override applies only to the
legacy pool. No method was added to the common L1 GDS backend interface.

```text
STORE     gather KV into MP range -> GPU pack and parity -> AIO -> validate -> publish
LOOKUP    retain hit -> reserve ranges -> pin objects -> enqueue reads -> return hit
RETRIEVE  claim same ranges -> wait for read events -> scatter -> consumer fence -> reuse
          missing or partial objects -> foreground read and scatter batches
```

1. **STORE** gathers on the consumer stream. The lane stream waits for
   gather. Native code packs complete stripes on the producer GPU. MP
   validates completion before publishing a hit.
2. **LOOKUP** matches the request generation, retained allocation owners and
   rank placement. Unknown placement skips preparation. MP reserves eligible
   ranges across participating devices before pinning objects and submitting
   reads. Under temporary pressure it releases provisional reservations and
   reports pending. A later poll retries the same hit until cancellation or
   expiry. Expired pending hits return zero.
3. **Oversized requests** keep their hit length. MP warns the operator to
   increase `--gds-l1-workspace-size-gb`, prepares the prefix that fits and
   streams the rest through reserved foreground slots. This also guarantees
   progress when persistent registration pressure limits usable capacity.
4. **RETRIEVE** waits for prepared data and scatters from the original DMA
   destination. MP retains claimed ranges through the final scatter event.
   Cancellation drains submitted reads before releasing their pins. A native
   receipt alone cannot prove that the consumer has finished.

For an exclusive range MP marks the exact interval and stream during submission.
The adapter may select `graid_l1_read_leased_async` to skip the historical
reuse wait. Live overlap checks, conflicting-write dependencies, DMA leases
and terminal fences remain. Ordinary foreground slots use stream ordering.

See [MP workspace admission](../../multiprocess/gds-workspace.md) for
lane sizing and foreground reservations. [Legacy native preparation](graid-lookup-prefetch.md)
uses the private `graid_l1_prefetch_*` exports when the shared budget is absent.

## GPU registration and producer scratch

The library borrows ordinary CUDA allocations. A pin covers at most 1 GiB.
Multiple registered segments can share a pin. A 4 GiB workspace can span
several allocations. Producer scratch grows on demand in 256 MiB banks,
so registering read capacity does not reserve matching write windows.
A first STORE can still encounter allocation or registration pressure.

## Byte-sized payloads and full-stripe padding

The common GDS interface and Python adapter continue to pass the original byte
length and logical slab/buffer offsets. Qwen QSA can produce a final segment of
8,906,752 bytes, which ends halfway through a 4 KiB page. The native library
accepts this range and expands physical writes to complete RAID data stripes.
It zeroes unwritten padding and preserves existing neighboring bytes under its
read/modify/write lease before calculating producer P/PQ. Caller allocations
and logical offsets do not grow, and receipts report the original payload length.

Aligned reads keep direct SSD DMA. Segments with an unaligned endpoint or GPU
buffer offset read page-aligned data into leased native GPU scratch and copy only
the requested byte slice. This also preserves guards outside the caller's slice.
Peer ranks use controller staging for these segments; healthy aligned peer
reads retain their direct path. Native scratch, registrations, metadata and DMA
leases remain owned through storage completion and the final GPU consumer.

Writes copy the caller's bytes into **SO-owned GPU producer windows on the
source GPU**. CUDA computes P for RAID5 or P/Q for RAID6 in those windows. SSDs
then DMA data and parity directly from the producer windows. The input tensor
is therefore not the producer DMA source; the GPU packing copy is an explicit
cost of the write path.

For a partial stripe, the backend locks the affected logical stripe range,
reads previously written neighboring bytes, merges the caller's bytes on GPU,
and computes parity for a complete-stripe write. Disjoint ranges can progress
concurrently. A compact extent-run layout and written-interval map avoid a
metadata entry per physical stripe. Unwritten logical bytes are zeroed by GPU
work; the backend avoids asking XFS to CPU-zero an unwritten GPU destination.

## Batched producer preparation

Write admission reserves slots from reusable producer banks on the source GPU.
For groups of up to 16 full-stripe children, one grid copies the payload and
calculates RAID5 P or RAID6 P/Q from the same loads. Each group has one readiness
event/completion signal and distributes AIO shards across native workers. Write
syscalls submit one IOCB at a time: a multi-IOCB block plug could merge different
producer windows into a request spanning incompatible parity descriptors.
Read-only vectors retain bulk submission. The group width and syscall width do
not limit admitted requests or outstanding AIO depth.

Partial head/tail stripes retain their neighbor-read, merge and parity path.
All input events precede caller-stream completion waits. Batch errors retain the
existing DMA quarantine rules; slots and source registrations remain owned until
accepted SSD I/O and all GPU consumers retire. The Python adapter and common
GDS interface are unchanged. This optimization requires only a matching native
SO, with no Linux/Graid core ABI change.

### Independent write-region groups

The CUDA object-group transfer uses an optional Graid-private write scope. The
common `GDSBackend`, `GDSHandle`, `Submission` and `GDSContext` interfaces stay
unchanged. Ordinary standalone writes retain their terminal stream fences.
Within the scope, each full-stripe write waits for caller source readiness and
packs into native-owned producer slots. Its caller-stream fence covers every
producer batch's final source-read event, allowing the next region or gather to
proceed while SSD writes remain pending. Scope exit installs every member's
storage/GPU terminal fence before LMCache records completion or validates
receipts. Reusing the staging source is safe only after all source-copy events.

The native stream owns the open scope. A synchronized aggregate result covers
all member writes, including out-of-order completion and an empty group; later
reads depend on that aggregate. Admission and begin/end are serialized on the
registered stream. Open scopes prevent stream unregister. Failed setup, fencing or
uncertain DMA retains native owners and reports failure. Partial-stripe writes
flush earlier group fences and retain their ordinary RMW ordering and terminal
fences. Full/full write overlap is arbitrated by the Graid driver; software
range leases remain for userspace RMW transactions and reads, not as a second
full-stripe write lock.

## Direct reads and reconstruction

Healthy reads target the registered **LMCache workspace**, on either the
controller or peer GPU. Independent calls on the same CUDA stream can issue
SSD DMA concurrently, without a payload read-ahead window or a healthy-read
copyback. The common GDS interfaces and Python submission layer are unchanged.

The caller reserves each destination before submission: it must already be
available for DMA, and no earlier GPU kernel or external operation may access
that range until transfer completion. An earlier consumer of A does not prevent
DMA into an independent B. Native code cannot infer arbitrary CUDA kernels'
memory accesses; work that makes B available must complete before submitting B.
A future writer hidden behind a caller event is not an independent read source.

```text
Caller stream: read(A) -> consume(A) -> read(B) -> consume(B)
SSD DMA:       -> workspace A
               -> workspace B       (independent reads overlap)
Completion:    each later consumer waits for its read's terminal event
```

Native admission retains the registered workspace and destination-range
ownership before publishing work. Conflicting native destination ranges are
ordered through storage and final GPU retirement. Graid also remembers the
union of previously read byte ranges for the lifetime of each allocation.
Before overwriting a reused range, standalone reads wait for the caller-stream
event captured at submission. This fences queued LMCache scatter even if the
previous native read has already retired.

For a [shared MP workspace](../../multiprocess/gds-workspace.md), the caller
already verified prior consumer completion before leasing the destination.
Only the optional `graid_l1_read_leased_async` skips the historical reuse
check. It still records history for later ordinary reads, checks live overlaps,
waits for conflicting writes, and installs all DMA and consumer fences.
Older libraries and reserved foreground slots retain ordinary stream ordering.

Without a shared pool, MP RETRIEVE opens a private Graid read scope
through the enqueue of one batch's scatter. Its disjoint staging destinations
share the input event captured by the first read, ahead of every read-completion
wait in the batch. Once earlier work on the stream, including the prior
scatter, releases the slots, their SSD reads can overlap. Each read still
installs its own completion wait before scatter. The next batch captures a new
input boundary behind that scatter. The caller retains exclusive ownership of
these slots and orders reuse on the same registered stream. Older Graid
libraries use ordinary per-read ordering. The common L1 GDS interface and
workspace size are unchanged.
Earlier admitted conflicting native writes remain dependencies. Known
predecessor failure propagates before new read DMA. Uncertainty quarantines
requests and retains DMA resources.

Fully written, aligned reads into registered GPU workspaces complete through
the DMA visibility fence without a post-read CUDA kernel. The native library
uses the ordered AIO extents to zero only unwritten gaps in the requested
slice. For staged reads it copies only the written bytes of that slice.
A pooled CUDA event holds the consumer fence until these operations finish.
The CPU handles extent metadata and never touches KV payload bytes.

Storage completion, required DMA
visibility, and the terminal GPU event all precede workspace reuse. Dropping a
receipt does not release these owners.

Stable-degraded peer reads retain a registered controller-GPU staging window:
Graid reconstructs there and copies final bytes into the peer workspace.
Controller-local degraded reads reconstruct directly into the caller workspace.
A changed generation fails closed. An uncertain in-flight peer read stays quarantined.
Pools grow with available resources; no fixed native read-count cap is added.

## Ownership and completion

Construction and backend discovery do not load the native library. First use
loads it lazily and checks its ABI before opening a session. Each Python backend
owns one native session. Python contains no IO worker or executor pool.

Independent streams can enter the native library concurrently through the same
slab handle. The Python adapter does not serialize submissions. The caller must
serialize handle close with API use and complete IO before close, as required by
the common GDS lifetime contract. Native admission retains accepted requests and
their registrations before GPU preparation begins; resource retirement waits for
both storage and GPU completion.

| Resource | Ownership and release rule |
| --- | --- |
| Native session | A global Python owner retains it until native close succeeds. |
| CUDA tensor | Retained before native registration; released after successful unregister. Failed admission retains the tensor until unregister or successful session close. |
| Slab | Python allocates its owning handle and tracking entry before native open. Failed close preserves the pointer for retry. |
| Stream | The raw CUDA stream is borrowed, including the default stream's null handle. Registration does not destroy or take GPU ownership of it. |
| Request | Python allocates the receipt before native admission. The receipt holds only its atomic result; native storage/GPU retirement retains the operation and its leases independently. |
| Completion page | Native context owners share pages. The last owner can remove them only after every word and page reference returns; uncertain consumers retain the context. |

Python converts negative native status to `OSError` with the original errno.
An absent ABI, an unexpected positive status, or native success with a null
session/slab/request raises `RuntimeError`. CPU and HIP environments and disabled
direct IO fail setup before storage IO.

`Submission.bytes_done` reads the native atomic result: zero while pending,
logical bytes on success, negative errno on a terminal error, or `INT64_MIN`
when DMA/GPU retirement is uncertain. A terminal byte count does not replace
observing completion of the caller's GPU stream. The unchanged
`GDSCompletion.validate()` checks the receipt after stream completion.

Drained slab close releases its file lock and status/file descriptors even
while completed receipts remain alive. The same slab path can therefore reopen
without invalidating old receipt results.

Cleanup preserves progress across retries: successful unregister is not
repeated after a later allocation-release failure, and successful engine/reaper
shutdown is not repeated after a later driver-close failure. Unproven DMA keeps
its mappings, buffers, scratch, result storage, and CUDA dependency objects
quarantined. A timeout does not establish safe release.

## GPU ordering and native admission

Native resources are reused after retirement. A context-local operation bundle
contains its CUDA work stream, input/terminal events, phase-ready events, and
completion words. Checkout records a fresh input dependency; each active phase
advances its signal epoch; only a sealed operation whose active phases have all finished and whose
terminal GPU event completed can return its bundle. Uncertain or incomplete
consumers retain their bundles. Setup prewarms bundles from registered window
capacity; misses grow the pool as resources allow without imposing an IO cap.
Controller staging slots also retain their zero-ready event until drained pool
cleanup, rather than allocate an event for each peer request.

The AIO engine reuses private request records, list nodes, IOCB arrays, and pointer
vector capacity only after accepted storage commands and GPU consumers retire.
Old callbacks and lease references are cleared outside the scheduler mutex before
reuse. Public receipts hold only their original atomic result objects and are
never reset by pool reuse. Keeping a completed receipt does not retain retired
CUDA bundles; dropping a receipt early does not cancel the native session and
engine's DMA ownership. The common GDS interface and Python adapter do not change.

```text
Caller stream: preceding work -> input event -> wait operation_done -> consumer
                                         |
Native work stream: wait input -> prepare -> storage-ready event
                                              -> wait storage-complete
                                              -> postprocess -> operation_done
```

All child input events are captured before any child installs its wait on the
caller stream. This allows multiple windows of one operation to become ready
without serializing them behind an earlier child's storage wait. Operations on
the same caller stream preserve caller-visible order. Independent reserved
workspace read DMA can overlap across calls. Final read completion and write
preparation preserve caller-visible ordering. Different streams can progress
independently.

Session admission protects registration lookup, window reservation, and request
ownership installation. It releases that lock before CUDA event/stream creation,
packing, parity launches, and scheduler enqueue. A per-registered-stream mutex
orders input capture through installation of the caller fence: source-copy
completion inside a private write group, terminal completion otherwise. Group
exit installs all deferred storage terminal waits before returning.
CUDA command construction through publication is serialized per involved GPU:
parallel construction on one H100 stalled inside CUDA stream/event creation in
the MPS qualification run. Peer reads and partial peer writes also guard the
controller GPU; full-stripe peer writes guard only the producer GPU. These guards
are acquired outside session admission and do not wait for storage completion.
Independent GPU preparation and admitted AIO can overlap. Preparing requests
already count as pending owners, so unregister and close cannot release their
buffers early.

`GRAID_GDS_WORKERS` defaults to **8** native submit workers. A native reactor
collects storage completions and advances GPU events. Invalid or nonpositive
worker counts fail session setup. Configure the value before starting the MP
server; changing it requires a restart.

The LMCache GPU-affinity worker calls the Python adapter and enters the SO on
that same CPU thread. `ctypes.CDLL` releases the GIL during native calls. The
native entry point installs CUDA dependencies and queues work, then returns a
pending receipt. Each native session creates the configured submission workers,
one AIO reactor, and one retirement thread. Submission workers call `io_submit`
without waiting for individual IO completions; the reactor collects completions
and advances phases. The retirement thread returns slots only after the final
GPU event. The MP STORE handler waits for transfer validation and object commit
before returning its RPC response; this does not make `write_async` synchronous.

Admission reserves request metadata, IOCB arrays, completion dependencies, and
required GPU windows before publishing the operation. Linux AIO contexts grow as
resources permit; each context has finite depth, but aggregate admission is not
fixed to one context, 22 reads, four batches, or the worker count. Partial
accepted prefixes are submitted once, and `EAGAIN` retains unsubmitted work for
retry. Read pieces are at most 8 MiB and also split at layout/registration
boundaries.

Dynamic phase preparation runs after its native readiness and range-lease checks,
outside the scheduler mutex. Writes require GPU preparation readiness;
direct-read admission uses CPU ownership and range leases. Its transfer metadata
has a reserved upper bound. A phase can select zero transfers, for example when no neighboring bytes were written
or an earlier stage failed. Known preparation failures report terminal errors
without submitting IO; unknown GPU failures trigger quarantine notification.

### DG queue affinity on one H100

Set `GRAID_GDS_DG_AFFINITY=1` to pin each native AIO submitter to a CPU
representing a different blk-mq queue of the first slab device. The library
intersects the inherited worker masks with the device's queue CPU lists.
If too few distinct queues are available, it warns and leaves workers unpinned.
The reactor and retirement thread keep their original affinity. The default
is off.

### Per-worker submission queues

The reactor assigns each ready AIO operation to one submitter in round-robin
order. A FIFO transition from empty to nonempty wakes that worker. The reactor
and close waiter have separate notifications. The request owns its queue link
and stays busy until the worker relinquishes it. Workers share context selection
and completion accounting under the engine mutex, which is released for
`io_submit`. Short submissions retry on the same worker. Each worker can
have many accepted operations outstanding. Distribution is by operation count,
so different sizes and retries can still cause uneven DG queue pressure.

Each submitter can have multiple outstanding requests. If the eligible SRAID queue
runs out of request slots or member command IDs before publication, the
driver can route the request to the GPU queue. Both healthy routes retain
the same registered DMA destination. More pinned workers can increase
queue pressure without improving latency.

## Validation and limits

The [initial qualification plan](graid-implementation-plan.md) records the earlier test matrix. Focused CPU checks
can run without loading Graid or CUDA drivers:

```bash
python -m pytest --confcutdir=tests/v1 -q \
  tests/v1/gpu_connector/gds_backends/ \
  tests/v1/gpu_connector/test_gds_context.py
```

The adapter's mocked-native tests cover lazy setup, ABI failures, raw stream and
byte-offset forwarding, asynchronous receipts, failure retention, cleanup
retries, null native outputs, and allocation failures before native admission.
Native tests cover extent layout, prepared IO, partial AIO acceptance, admission
beyond context depth, dynamic phases, quarantine notification, and lifecycle
retries. Address, undefined-behavior, leak, and thread sanitizers pass for the
native AIO contract suite. Hardware correctness is established separately from
these injected tests.

### Opt-in two-H100 integration regression

`test_graid_hardware.py` preserves the real `GDSContext` regression in the
repository. It skips by default without importing torch or initializing CUDA.
An enabled run requires exactly two explicitly authorized H100 UUIDs, verified
with NVML before the GPU child starts. It rejects other devices, including A2.
It uses four streams and a 160 MiB allocation on each H100, exercises transfers
across 16 MiB registration boundaries, verifies partial-write neighbors in both
peer directions, and reopens the same slab path across three cycles. All 99
receipts remain alive and validate after the final close.

First select the authorized H100s in `CUDA_VISIBLE_DEVICES` and preserve the
existing `CUDA_MPS_PIPE_DIRECTORY`, `CUDA_MPS_PROTOCOL_VERSION`, and
`CUDA_MPS_SM_PARTITION`. Select the matching ABI 2 shared library through the
normal loader environment. The test does not configure services, MPS, arrays,
or device visibility. With those prerequisites already set:

```bash
export CUDA_DEVICE_MAX_CONNECTIONS=32
export LMCACHE_GRAID_GPU_UUIDS="$CUDA_VISIBLE_DEVICES"
export LMCACHE_GRAID_TEST_ROOT=/mnt/graid/.lmcache-hardware-tests
mkdir -p "$LMCACHE_GRAID_TEST_ROOT"
graid_test_tmp=$(mktemp -d "$LMCACHE_GRAID_TEST_ROOT/pytest.XXXXXX")
LMCACHE_GRAID_HARDWARE=1 python -m pytest --confcutdir=tests/v1 -q -s \
  --basetemp "$graid_test_tmp" \
  tests/v1/gpu_connector/gds_backends/test_graid_hardware.py
```

The test owns one fresh slab directory beneath pytest's temporary directory
on the Graid filesystem and reopens its own slab file for three cycles.
Pre-existing user slabs are not opened or truncated. Keep a failed run's
files until its DMA state is understood. This is a correctness regression,
not a performance comparison or a raw-media parity check.

## One H100 benchmark results

These 2026-12-15 runs used one controller H100 with MPS, a five-member RAID5
on XFS, and a 4 GiB transfer budget per backend. Native GDS used the shared
GPU workspace, LOOKUP prefetch and 48 pinned submitters. Disk-only
`fs_native` used 4 GiB of host RAM, direct I/O and both `skip_l1` policies.
The two tests measure different workloads and clocks.
[Aggregate measurements](benchmarks/graid-h100-20261215.json) include
route counts, VD counters and EvalScope summaries.

### Synthetic KV with 48 workers

LMCache MP restored 64 requests of 588 MiB each at each client concurrency.
Each case read 37,632 MiB from the VD. Combined time spans the client's
LOOKUP through RETRIEVE, including coordination between phases. Phase means
therefore need not sum to the combined mean. Throughput divides payload by
the sum of elapsed wave times. Mean VD depth uses weighted block I/O time
over the observation windows. Route counts measure VD submissions.

| C | Backend | LOOKUP ms | RETRIEVE ms | Combined ms | GiB/s | Mean VD depth | SRAID / GPU |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | Graid | 13.377 | 26.293 | 40.102 | 14.319 | 161.12 | 33,217 / 0 |
| 1 | fs_native | 18.636 | 23.697 | 42.585 | 13.484 | 59.50 | 30,863 / 6,962 |
| 4 | Graid | 67.227 | 77.062 | 144.673 | 15.687 | 638.04 | 30,566 / 2,683 |
| 4 | fs_native | 58.671 | 57.140 | 116.147 | 15.393 | 200.40 | 28,545 / 9,137 |

At C1 Graid saved 2.48 ms on average. At C4 it delivered 1.9% more
aggregate throughput while individual requests took 28.53 ms longer on
average. Higher outstanding I/O did not guarantee lower request latency.

### Why test 48 workers?

A separate C4 sweep used the same 588 MiB synthetic object set per request.
Each configuration ran twice in opposite orders, with 64 verified requests
per run. Counts sum both runs. Latency and throughput are averages.

| Workers | DG depth fallbacks | First member command CID misses | GPU fallback | Combined ms | GiB/s |
|---:|---:|---:|---:|---:|---:|
| 32 | 9,017 | 0 | 13.56% | 145.56 | 15.59 |
| 48 | 6,126 | 0 | 9.21% | 142.20 | 15.94 |
| 64 | 93 | 2,340 | 3.66% | 144.56 | 15.69 |

At 48 workers the test saw no member command ID (CID) misses. At 64,
PD3 and PD4 accounted for 1,651 and 689 misses respectively. Fewer
fallbacks did not improve throughput beyond 48 in this sweep. These
measurements explain the test setting. The default remains eight unpinned
workers. The original comparison is in
`/root/mp-gds-fJmCZJ/cid-48-c4/comparison.csv` on the test node.

### Qwen3.8-27B BF16 on vLLM

EvalScope sent the same 64 streamed prompts at C4 for cold and replay
passes after separate warmups. TP was 1, MTP was off, the batch limit was
8,192 tokens and MP used 784-token chunks. Inputs averaged 16,568 tokens.
All four passes completed 64/64 requests with 128 output tokens each.
vLLM prefix caching stayed enabled for aligned Mamba caching. The harness
cleared it before each pass and measured zero local prefix hits.

| Backend | Pass | Mean TTFT ms | p95 TTFT ms | Mean MP restore ms | Output tok/s | Mean VD depth |
|---|---|---:|---:|---:|---:|---:|
| Graid | Cold | 6,868.04 | 8,529.82 | — | 37.77 | 0.34 |
| fs_native | Cold | 6,897.51 | 9,022.85 | — | 37.83 | 2.78 |
| Graid | Replay | 407.06 | 536.67 | 128.50 | 105.26 | 29.04 |
| fs_native | Replay | 463.39 | 535.16 | 100.10 | 105.10 | 9.53 |

TTFT uses EvalScope's client first-chunk time. The p95 is the 61st
ordered observation of 64. MP restore spans the inferred start of prefetch
through the logged RETRIEVE completion. Those intervals overlap other work.
The Graid replay averaged **56.33 ms lower TTFT (12.2%)** despite a longer
MP interval. Its p95 was 1.51 ms higher. One paired run cannot establish a
tail-latency advantage or isolate a scheduler effect.

Cold passes had zero external hits. Each replay restored 16,464 tokens per
request (1,053,696 total) and read 73.5 GiB from the VD. Each disk-only
lookup reported 0 L1 and 22 L2 hits. The measured native run used a 160 GiB
slab. An earlier 96 GiB trial failed the complete restore check and is
excluded. The MP GPU budget stayed at 4 GiB.

The saved runs are `matched48-CfecHK` and `q27-eval-C64wt1lr3` under
`/root/mp-gds-fJmCZJ` on the test node. The checked-in summary excludes
prompts, model responses and machine identifiers.
