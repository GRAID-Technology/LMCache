# Graid native reads during MP LOOKUP

This document describes the legacy native pool used when no shared GPU budget
is set. With `--gds-l1-workspace-size-gb`, the
[shared MP workspace](../../multiprocess/gds-workspace.md) replaces that pool.
Add `--gds-l1-lookup-prefetch` to enable early reads in this mode.

The original MP preparation API starts native reads at LOOKUP and hands the same
GPU allocation to RETRIEVE. The common `GDSBackend`, `GDSHandle`, `Submission`
and `GDSContext` interfaces and implementations remain unchanged. Native AIO,
workspace allocation, CUDA ordering and physical retirement stay in
`libgraid_gds.so`; Python binds the ABI and tracks MP object ownership.

## Why MP participates

LOOKUP knows the retained keys, allocation owners and lookup generation. A GDS
backend cannot infer those from a later `read_async` call. Starting IO in the
ordinary shared transfer buffer would overwrite another STORE or RETRIEVE.
MP therefore acquires object IO pins and requests a separate native workspace
lease. The optional observability EventBus never controls DMA ownership.

The new service is backend agnostic. CUDA adapts slab objects to the optional
concrete Graid pool factory; unsupported backends and host objects keep their
ordinary transfer path. No generic GDS CLI flags or interface methods are added.

## MP API

`lmcache/v1/multiprocess/read_preparation.py` defines:

| Surface | Contract |
| --- | --- |
| `ReadPreparationSpec` | Request ID, lookup generation, model/world, final retained full-chunk keys, exact L1 owners and original monotonic deadline. |
| `ReadPreparationService.register_target(...)` | Register an optional platform workspace provider; this submits no IO. |
| `bind_rank(instance_id, rank)` | Bind the explicit STORE/RETRIEVE wire KV rank to its registered GPU. |
| `submit(spec) -> PreparedReadHandle` | Acquire allocation IO pins and submit resource-admitted preparation without waiting for disk completion. |
| `query(handle) -> ReadPreparationProgress` | Report pending/ready/failed object counts without consuming the storage hit result. |
| `claim(handle, rank, instance_id, keys=None)` | Return a `PreparedReadLease` and order the consumer stream. Explicit keys support disjoint partial retrieves; a prepared object is claimed once. |
| `PreparedReadLease.buffers` | Object-key-to-tensor views of the actual SSD DMA destinations. |
| `PreparedReadLease.retire()` | Record native retirement behind the final KV scatter on the registered consumer stream. |
| `PreparedReadLease.validate()` | Check native storage results after terminal stream completion. |
| `cancel(handle)` / `cancel_request(request_id)` | Stop unclaimed children and retain accepted DMA until physical retirement. |
| `unregister_target(...)` / `close()` | Close admission, drain known work, then release pools; uncertain consumers remain owned. |

An immutable spec snapshots the final retained keys after hit folding, attention
window selection and shard replication. Unfull chunks use the existing ordinary
RETRIEVE path. LOOKUP and its status query still report storage availability;
they do not wait for all prepared IO or alter hit-count consumption.

Registration does not carry a KV rank. TP=1 is unambiguous. TP>1 learns each
rank from STORE or RETRIEVE rather than guessing registration order. Selection
uses `ObjectKey.ComputeKVRank(world_size, rank, world_size, rank)` to match the
packed object identity; the packed integer is not the plain worker ID. Replicated
objects are prepared on their representative rank and other replicas retain
ordinary reads. An unknown
rank or a rank registered on multiple different GPUs skips preparation and keeps
ordinary direct reads. Multiple compatible registrations on the same GPU may
consume the source target's preparation; both the source target and consumer registration remain owned until
its workspace retires.

## Data and execution flow

```mermaid
sequenceDiagram
    participant Client
    participant MP as LOOKUP / RETRIEVE
    participant Storage as Storage manager
    participant SO as libgraid_gds.so
    participant SSD
    participant GPU as Rank GPU
    Client->>MP: LOOKUP, then query/wait status
    MP->>Storage: Final locked hit keys and owners
    MP->>Storage: Acquire exact allocation IO pins
    MP->>SO: Prepare native workspace leases
    SO->>SSD: Native AIO reads, up to 8 MiB each
    MP-->>Client: Storage hit count
    SSD->>GPU: Direct DMA into leased workspace
    Client->>MP: RETRIEVE matching generation/rank/keys
    MP->>SO: Claim workspace; install completion waits
    MP->>GPU: Scatter from the same allocation into KV pages
    MP->>SO: Record terminal scatter event
    SO-->>MP: Storage and GPU consumers physically retired
    MP->>Storage: Release preparation IO pins
```

The source context's already registered stream selects its GPU. Preparation
uses independent native streams and enqueues nothing on the source stream.
Only claim installs completion dependencies on the actual RETRIEVE stream.
It does not serialize LOOKUP DMA behind later scatter or issue another read.
The CUDA array-interface view must preserve the native pointer and GPU;
a device mismatch raises instead of requesting a cross-device copy.

The existing object-group scatter accepts an optional prepared-buffer mapping.
It skips storage reads for those objects and reads only missing objects through
the existing path. Layout offsets, sliding-window skips and destination block
IDs remain unchanged. This is an MP transfer extension, not a common GDS change.
Healthy peer and controller-local preparation remain direct. Degraded peer
reads retain their established controller staging and final peer copy; this
feature introduces no additional payload copy into those existing routes.

## Resource budget

Each (target, GDS owner) pool derives its usable preparation budget from the
target's existing temporary buffer:
`sum(object_group_bytes) * max_batch_size`. Each native workspace can fit the
largest object group. The pool allocates registered GPU chunks lazily and reuses
its buffers, streams, events, metadata and completion resources. The budget limits
committed workspace capacity; chunk tail space, 2 MiB pin alignment/padding and
native metadata/staging resources add physical allocation overhead. Multiple GDS
owners have separate pools. This prefetch memory is additional to ordinary
transfer buffers.

For example, four 37.5 MiB objects give a 150 MiB preparation budget per target,
in addition to the target's existing transfer allocation. There is no new fixed
read-count limit or Python IO executor. Native workers and available resources
control AIO admission. Independent Python pool admissions may enter C++ together.

LOOKUP never waits for a long prefix to fit. It prepares the admitted subset;
objects declined with resource pressure retain their ordinary direct RETRIEVE
path, issued in existing batches. Released native slots can serve later lookups.
The service does not continually refill an already submitted long lookup after
its initial admission. It therefore hides available IO behind the
LOOKUP-to-RETRIEVE gap without promising a throughput improvement in every load.

## Lifetime and failure rules

- Allocation IO pins precede native admission. Lookup TTL locks alone do not
  protect data through disk IO and final scatter.
- Request ID plus generation prevents an old preparation from attaching to a
  replacement lookup. Claim validates rank, model/world and GPU placement.
- END_SESSION, lock release, session expiry and a replacement LOOKUP cancel
  unclaimed work. Already accepted AIOs drain; cancellation is never proof of
  stopped DMA. Claimed work retains its scatter dependency.
- Native completion result and physical retirement are separate. Success bytes
  alone do not authorize reuse. The native reaper waits for storage completion,
  GPU visibility gates and the final scatter event before reporting retirement.
- MP releases each native receipt and exact allocation pins only after that
  retirement. It saves the storage result for later terminal validation.
- Unregister closes target admission and waits for ongoing publication before
  draining pools. Service close rejects new admissions first. Failed cleanup
  retains all owners for retry; it does not force-unpin on a timeout.
- Stale geometry or worker registrations fail closed. Native uncertainty retains
  the workspace, registrations and object pins. Producer writes and journal
  ordering are unchanged.

## Test-first validation

The initial hardware RED baseline returned four hits but read zero bytes during
five seconds after LOOKUP; RETRIEVE then read all 150 MiB and passed its checksum.
Public handler and binding tests also failed at the missing preparation APIs
before implementation.

CPU tests cover retained-hit handoff, consume-once lookup results, partial rank
claims, mixed prepared/unprepared scatter, unchanged pointer/layout semantics,
capacity pressure, expiry, cancellation, pin failures, admission races, draining
close and failure ownership. Existing discovery tests protect optional backend
selection; the private binding module begins with `_` so discovery never treats
it as another GDS implementation.

Native suites exercise the production workspace allocator, AIO/submit/reaper
and lifecycle logic with mocked lowest CUDA/GDS boundaries. They cover direct
local/peer paths, degraded peer staging, stale geometry/worker, cancellation
before and after storage acceptance, byte-budget reuse and uncertain publication.
All 11 native CTest suites pass. ASAN/UBSAN pass with leak detection disabled;
TSAN passes with address randomization disabled. These checks do not replace
hardware DMA evidence.

## Hardware qualification (2026-12-12)

[Machine-readable results](benchmarks/graid-lookup-prefetch-20261212.json) record
the private builds, final source manifest and evidence paths. Testing used the
existing three-Phison RAID5 on `/mnt/graid` at `172.17.2.24`, H100 MPS, 8 MiB AIO
children and private 32 GiB slabs. Graid driver/core and protected workloads were
unchanged. A standalone test shim initializes the CUDA runtime before raw IPC
import; a logging wrapper observes the existing scatter launch without replacing
its implementation.

The initial RED test read zero bytes during five seconds after LOOKUP and all
150 MiB during RETRIEVE. A candidate then exposed the packed-rank mismatch; the
canonical rank regression failed before that fix. The final TP=2 run used all ten
production Python files from this tree, including the stale-registration cleanup
fix, and native SO SHA256
`8274904c4ce2346aed59ee75349e2f2bf8124e00f0c861f38e37015cef4f31df`.

| Hardware check | Result |
| --- | --- |
| Controller H100, TP=1 | 150 MiB read during LOOKUP; zero RETRIEVE disk bytes; four prepared buffers and checksum pass. |
| Both H100s, TP=2 | 150 MiB per rank during LOOKUP; zero RETRIEVE disk bytes; both checksums pass. |
| Direct workspace handoff | 40 lookup AIOs map to eight prepared GPU buffers, and actual scatter uses those same eight pointers on the correct GPUs. |
| Abandoned lookup | END_SESSION occurred with VD inflight 84; 23–25 traced AIOs remained at the eight cancel calls. All accepted reads drained, all 16 lease releases and two pool closes succeeded, and no AIO remained. |
| Protected state | MPS, A2, `scada_*` and `/mnt/kvcache` unchanged; no shared service/module restart. |

The first physical extent of the final private slab needed a 4 KiB leading trim
to reach a full physical stripe. Accounting for that FIEMAP layout bias, all 80
AIOs across the retrieve and cancellation phases map to their prepared GPU
addresses and complete with exact byte counts. Pointer/alias tracing plus source
inspection supports the no-added-copy result; this is not a comprehensive GPU
copy trace. Degraded and RAID6 hardware paths were not retested here.

### Native baseline versus LOOKUP preparation (single round)

One paired round used one H100, 64 distinct 150 MiB requests per case, concurrency
1 or 4, one-millisecond status polling and synchronized waves. Destination zeroing
preceded timing. Means cover LOOKUP through RETRIEVE; wave throughput uses the
sum of actual wave durations rather than inversion of C4 mean latency. Every
case verified 64 full-hit checksums, read exactly 9.375 GiB, and issued no wave
writes or destination-zeroing reads.

| Mode | C | Mean LOOKUP ms | Mean RETRIEVE ms | Mean combined ms | Wave GiB/s | VD QD mean / peak |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Previous native | 1 | 4.111 | 16.886 | 21.451 | 6.829 | 8.42 / 69 |
| LOOKUP preparation | 1 | 5.659 | 14.348 | 20.436 | 7.168 | 15.60 / 107 |
| Previous native | 4 | 9.808 | 62.792 | 73.164 | 7.342 | 46.02 / 263 |
| LOOKUP preparation | 4 | 14.809 | 47.142 | 62.583 | 8.283 | 39.12 / 239 |

Combined mean decreased 4.7% at C1 and 14.5% at C4 in this round. This is not an
inference TTFT measurement or a stable multi-round performance claim. The paired
benchmark used transfer module `e16d83...`; the final `e96495...` lifecycle-only
cleanup fix received the separate TP=2 smoke above. Native and preparation
service hashes are unchanged between those candidate runs. That native-only
paired round did not rerun disk-only fs_native; the newer three-round comparison
below measures both backends. Prepared-object admission counts were not separately instrumented
in the benchmark, so the table does not establish that every C4 object prefetched.

Final validation passed 336 affected Python tests (seven skipped), all 11 native
CTest suites, Ruff/format/isort and focused production/new-test mypy checks. The
strict full Sphinx build still reports the same 20 baseline warnings: 15 duplicate
labels and five unreachable inventories. No new warning message was introduced.
Cross-node P2P remains deferred.

### Native GDS versus disk-only fs_native (2026-12-13)

[Machine-readable comparison](benchmarks/graid-prefetch-fs-native-20261213.json)
records the final source/SO identities, commands, configuration, per-round values,
VD counters and kernel events. This comparison uses the final LOOKUP-preparation
implementation on one controller H100 and the same three-Phison RAID5 at
`172.17.2.24`. Both backends use the same current MP Python sources. MPS remains
on with the existing Graid/application partitions; MP GPU/CPU worker counts are
8/4. Native uses a private 32 GiB GDS-only slab, 8 MiB AIO children and eight
native workers. FS uses O_DIRECT `fs_native` L2, `skip_l1` store/prefetch policies,
32 GiB transient RAM, noop eviction, lazy allocation with 4096-byte alignment,
32 general/256 read workers and a 1536 MiB read budget.

Three alternating rounds per backend and concurrency each restore 64 fresh
150 MiB requests, with four 37.5 MiB objects per request. The table reports
arithmetic means over 192 requests per row. Timing starts before LOOKUP and ends
after RETRIEVE, including RPC, disk IO and scatter. One-millisecond status polling
is used in both cases. Population, destination zeroing, checksums and RAM-drain
waits are outside timing. Throughput divides logical bytes by actual synchronized
wave duration; QD is sampled approximately every 2 ms within those same waves.

| Backend | C | Mean LOOKUP ms | Mean RETRIEVE ms | Mean combined ms | GiB/s | VD QD mean / peak | GPU-queue request fraction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Native GDS | 1 | 5.962 | 14.144 | 20.578 | 7.119 | 12.28 / 112 | 0.14% |
| Disk-only fs_native | 1 | 16.898 | 8.264 | 25.563 | 5.730 | 8.74 / 60 | 0.00% |
| Native GDS | 4 | 14.481 | 38.469 | 53.709 | 9.912 | 21.68 / 186 | 0.65% |
| Disk-only fs_native | 4 | 56.035 | 16.945 | 73.476 | 7.064 | 54.02 / 368 | 13.10% |

Native mean latency is 19.5% lower at C1 and 26.9% lower at C4; wave throughput
is 24.2% and 40.3% higher, respectively. Native is faster in all three matched
rounds. C1 combined means were 20.070/22.077/19.586 ms for native and
25.890/26.496/24.303 ms for FS. C4 means were 51.921/57.089/52.119 ms for native
and 79.164/63.300/77.965 ms for FS. These are backend measurements without vLLM,
not inference TTFT.

All 768 timed requests passed full-hit and checksum assertions. Every round
read exactly 9.375 GiB; no disk reads occurred while zeroing destinations and
all timed wave writes were zero. The FS checks verified zero retained RAM
objects and zero used RAM bytes after every store and before/after every wave:
864 empty-RAM checks total. Thus both paths fetched the same payload from disk.
Native completed 132.000/131.042 VD reads per request at C1/C4 versus
146.958/146.068 for FS; these block counts differ from native AIO/object counts.

The earlier FS C4 average was 62.520 ms; this fresh average is 73.476 ms and
round means span 63.300–79.164 ms. FS GPU-queue routing also increased from
6.60% to 13.10%. These observations do not attribute the entire change versus
historical results to LOOKUP preparation. Routing percentages are global VD
request-count fractions, not byte fractions or a causal profile. Native
preparation admission counts were not separately instrumented in these runs.

Kernel logs retained 64 `SRaid setup cmd failed 9` resource-admission messages,
all during FS C4 restore waves (6/13/45 by round). Every read completed and
verified. One DRM framebuffer workqueue CPU warning was also retained. All
completed rounds remain in the result; none were discarded for these events.

Fresh before/after snapshots match for A2/scada, `/mnt/kvcache`, Graid core/server
hashes, modules, DG/PD state, MPS servers/partitions/clients and module parameters.
RAID5 remains optimal and queues drained. No shared services restarted or
installed software changed. Raw evidence remains at
`/root/compare-prefetch-fs-20261212` on the node and
`/tmp/compare-prefetch-fs-20261212/evidence` locally. This qualification does not
cover TP2 inference, STORE throughput, degraded arrays or RAID6 hardware.
Cross-node P2P remains deferred.
