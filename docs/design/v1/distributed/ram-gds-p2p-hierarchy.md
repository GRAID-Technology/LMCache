# RAM and GDS L1 with P2P fallback

Status: both phases ported to v0.5.8. The original v0.5.7-based demotion
implementation passed the uGDS hardware checks recorded below.
Audience: MP server and distributed storage maintainers.

Presentation: [editable PowerPoint](ram-gds-p2p-hierarchy.pptx) |
[PDF](ram-gds-p2p-hierarchy.pdf).

The MP server will retrieve KV objects in this order: local RAM, local GDS,
then an L2 P2P peer. RAM and GDS use the existing separate
L1 managers and resident indices, while P2P remains an L2 adapter. The storage
manager coordinates placement and preserves each object's L1 owner through
completion. A local GDS hit transfers directly into GPU staging memory and
does not require admission into RAM.

Phase one adds coexistence, RAM-first placement with GDS overflow, and P2P
fallback through registered RAM buffers. **RAM-to-GDS demotion is required in
phase two** to preserve RAM victims and establish a managed cache hierarchy.
Phase one alone does not preserve objects evicted from RAM.

## Scope and decisions

| Decision | Behavior |
|---|---|
| Retrieval priority | RAM, then local GDS, then P2P; unresolved keys remain misses for the serving engine. |
| Local ownership | Existing per-medium L1 managers retain their indices, allocators, locks, and capacity accounting; cross-tier placement is coordinated. |
| Steady-state placement | One authoritative local copy per key. Migration may temporarily hold two allocations. |
| Peer receive destination | Registered local RAM only, including when ordinary RAM cache admission is full. |
| Peer serving | Export RAM-resident objects only in both planned phases. |
| Demotion | Required in phase two; publish GDS only after a successful copy. |
| Promotion | Automatic GDS-to-RAM promotion is outside these two phases. |
| Persistence | Preserve current ephemeral GDS behavior: slab contents and the in-memory index do not survive restart. |

Remote access to a peer's GDS objects, direct network-to-GPU retrieval, remote
writes, compression/encryption integration, and arbitrary additional L2
backends are outside the initial scope. Peer serving from GDS would require
its own staging and lifetime protocol. Local GDS residency must not imply
remote readability.

On v0.5.8, the pin handshake and lease RPCs use the dedicated gRPC peer
service. Hierarchy mode rejects peer writes because the upstream write
protocol cannot pin both allocations through network completion. Standalone
P2P deployments retain their peer write option.

The hierarchy uses `--supported-transfer-mode lmcache_driven`. Engine-driven
inline/SHM transfers require CPU-addressable objects and cannot consume a GDS
slab reference. Reject `auto` and `engine_driven` with hierarchy enabled before
initializing the storage pools; existing deployments without hierarchy retain
their transfer-mode behavior. The hierarchy initially supports the default
engine; CacheBlend and serialization wrappers are rejected until their
allocation and completion paths implement the same ownership contract.

## Existing foundations and constraints

- LMCache supports separate `DramL1Manager` and `GdsL1Manager` instances
  through `L1ManagerInterface`. Each manager owns its allocator and eviction
  controller. The default write policy targets the first manager without
  retrying allocation failures in another manager.
- `gpu_ops` dispatches per object: RAM objects use host-to-device copies;
  `GDSMemoryObject` uses the GDS context. Mixed batches still need validation,
  especially where optimized transfer paths assume all objects are in RAM.
- L2 loads fill objects allocated by the prefetch controller. The current
  interface cannot request a GPU destination or return a replacement object.
- P2P translates `shm_offset` and `shm_byte_length` into addresses relative to
  a registered RAM pool. Its controller already resolves the local DRAM
  manager by affinity, but the baseline startup check rejects multiple L1s.
- Prefetch uses a rectangular grid of `GroupedObjectKeys`; its result records
  the retained owner for each key. Peer lookup compaction needs a mapping back
  into that grid and must not assume missing-key groups have equal lengths.
- A GDS object inherits numeric offset properties from `MemoryObj`. Its slab
  offset is **not** an address in the registered RAM pool. Checking that an
  offset is nonnegative cannot establish P2P eligibility.

See the existing [L2 controller design](l2_adapters/overall.md),
[P2P adapter design](l2_adapters/p2p_l2_adapter.md), and
[L1 manager types](l1_manager/l1-manager-types.md).

## Architecture

```text
                         MP storage manager
                                 |
                  Placement and owner-aware reservations
                         /               \
                  RAM L1 index        GDS L1 index
                  RAM allocator       GDS allocator
                         |               |
                  CPU-to-GPU copy     GDS read
                         \               /
                           GPU staging
                                |
                          Engine KV cache

             No readable local copy for a required key
                                |
                         L2 P2P lookup
                                |
                   Peer registered RAM object
                                |
               Local registered RAM receive buffer
                                |
                           GPU staging
```

Keep the existing per-medium managers. Freeing an object dispatches through
its retained owner. Each L1 manager owns key visibility, tagged staging
reservations, readers, and eviction eligibility. A narrow placement coordinator
serializes cross-tier admission decisions; it holds no duplicate resident
index and never waits for I/O while locked. Allocators do not independently
migrate or publish keys.

Add an explicit allocation intent at the reservation boundary:

| Intent | Allowed destination |
|---|---|
| GPU store | RAM first; GDS overflow when RAM admission is unavailable. |
| P2P load | Registered RAM only; never silently spill to GDS. |
| Demotion | GDS destination held unpublished until migration commits. |

Expose allocation purpose through public manager methods, without accessing
another class's private members. Batch allocation must retain a documented rollback contract: failed
reservations cannot leak RAM buffers, GDS extents, or key write locks.

Preserve the complete object layout, logical byte length, and aligned physical
allocation length across both media. Existing GDS objects expose fewer layout
methods than RAM objects; audit and extend that contract where mixed operation
needs it. Slab padding must not be interpreted as additional KV data.

## Retrieval and store behavior

### Local reads

1. Resolve and reserve readable objects in the existing local managers, with
   RAM ahead of GDS in the source plan.
2. RAM objects copy to GPU staging. GDS objects read into GPU staging through
   the existing GDS dispatch. A GDS hit does not allocate a RAM cache buffer.
3. Release each reservation only after the GPU transfer has completed.

`PrefetchResult.l1_owners` identifies the selected manager for every retained
key. Completion releases the selected owner's reservation rather than probing
the hierarchy again. During demotion, RAM remains authoritative until the GDS
copy is committed; any redundant locks acquired during planning are released.

Apply the existing prefix, segmented-prefix, sparse, and attention-window rules
to the combined result. A later local hit must not turn an earlier missing
chunk into a valid prefix. Preserve original key indices and object-group
layouts when building compact batches of missing keys for P2P.

### P2P fallback

1. Submit peer lookup only for required keys without a readable local copy.
   A locally reserved or migrating key is pending work, not an immediate miss;
   wait/recheck within the request deadline before falling back.
2. Select peer hits using the existing load-planning policy, then reserve RAM
   destinations with the P2P allocation intent. Recheck local ownership to
   handle a concurrent store. Release peer locks for unused hits.
3. Transfer peer RAM into local registered RAM, then publish only successfully
   loaded objects. Retrieval copies those objects into GPU staging.
4. Retain the fetched objects in RAM when admission permits. Otherwise keep
   them temporary until all consumers finish and then release them.

For example, given required keys `[A, B, C]`, with A in RAM and B in GDS, only C
is submitted to P2P. If C is absent on the peer, the serving engine receives
the valid local result according to its trim policy and computes missing KV.

P2P failures and exhausted receive capacity must produce bounded wait or a
normal cache miss; they must never produce a fabricated hit. A GDS I/O failure
invalidates that copy and completes the failed operation safely before any
peer retry or recomputation is reported. Lookup success alone is not transfer
success.

### Stores

Phase one stores new GPU-produced objects into RAM when admission allows,
otherwise directly into GDS using the existing GPU-to-storage path. Reads
cannot observe either destination until the store completes successfully.
Duplicate-key stores follow the existing reservation rules.

P2P is a retrieval tier, not a destination for local eviction or writeback.
Phase one can evict idle objects independently from either local medium; an
evicted RAM object is lost locally. Phase two replaces ordinary RAM victim
discard with demotion, subject to the explicit failure policy below.

## RAM registration and P2P eligibility

Retain one registered RAM pool for the initial hybrid implementation. Reserve
a configurable portion of that pool for P2P receives; ordinary GPU-store
admission cannot consume it. This is a budget within the pool, not an
additional unregistered allocation. Temporary receives consume the reserve
until their last GPU reader finishes; retained receives must be charged to
the ordinary cache budget before releasing reserve capacity.

Bound concurrent receives by bytes and in-flight tasks. Split large loads
into bounded batches without changing key ordering or prefix semantics. A
single object larger than the configured receive allowance must be rejected
as unsupported or treated as a miss, rather than waiting indefinitely.

Replace the blanket GDS/P2P startup rejection with capability validation:

- The RAM pool is present, registerable, and large enough for the configured
  receive allowance. The GDS slab is never registered as RAM.
- The destination allocator guarantees that P2P objects belong to this RAM
  region. Validate both medium and address bounds before submitting a read.
- Peer lookup filters and locks only remotely readable RAM objects. The
  address-building step must never interpret a GDS offset as a RAM offset.
- Coordinator reporting must distinguish local residency from P2P-readable
  residency wherever it influences routing. An authoritative peer lookup
  still validates eligibility when discovery information is stale.
- Inbound peer lookups retain `skip_l2=True`: they cannot recursively fetch
  from another peer. GDS-only objects are reported as peer misses.

Do not simply make the existing global “single L1 memory region” predicate
return true for hybrid L1. Expose the RAM region for P2P and validate each
consumer's capabilities. Other L2 adapters remain unsupported in this hybrid
mode until their allocation, serialization, and registration assumptions are
validated explicitly. Preserve pure-RAM and pure-GDS configurations.

## Required phase two demotion

RAM pressure selects idle RAM victims using a RAM-specific eviction policy.
GDS pressure independently selects idle GDS victims for discard. Report both
capacities separately; aggregate free space cannot relieve RAM exhaustion.

```text
RAM_READY -> COPYING_TO_GDS -> GDS_READY
                 |
                 +-- failure/cancellation -> RAM_READY
```

Demotion proceeds as follows:

1. Reserve the source against eviction, record its generation, and allocate
   a private GDS destination. Only one migration may own a key at a time.
2. Copy asynchronously. Keep RAM authoritative and readable while copying;
   exclude mutation of the source during the migration.
3. After successful I/O completion, atomically verify the source generation
   and publish the GDS object. Publication waits until no logical RAM read
   reservations remain: a lookup may have selected RAM before acquiring its
   physical I/O pin. Keep RAM readable during this bounded wait; abandon the
   destination and retry later if readers prevent publication. Stop granting
   new RAM leases at publication; new local readers receive the GDS copy.
4. Retire the RAM allocation only after existing GPU readers, P2P readers,
   and the migration itself have released it. Allocation accounting includes
   both copies until retirement.
5. On failure, keep RAM authoritative and release the unpublished GDS extent
   only once no I/O can still touch it. Never report successful demotion.

Owner-aware completion already distinguishes the RAM and GDS managers. Add
allocation-specific I/O pins and migration generations so old readers stay
attached to their original allocation even after visibility changes. A late
completion cannot decrement a replacement copy's lifetime or free a buffer
still being read remotely. Invalidation and shutdown must also drain or cancel
migrations before freeing their resources.

The GDS context provides GPU-to-slab transfers, not a generic RAM-to-storage
copy interface. Demotion therefore uses
`RAM -> bounded GPU migration buffer -> GDS slab`, with explicit completion
ordering between the two transfers. One background worker uses a 16 MiB GPU
buffer and validates each chunk before reusing it. Its dedicated stream uses
the platform's lowest priority. Existing demand streams can have the same
priority, so this is not a strict foreground-latency or bandwidth guarantee.
A host-write optimization may be
added only for a backend that explicitly supports coherent writes to the
same slab; do not assume POSIX writes work for every GDS backend.

Demotion initially requires logical object lengths divisible by 4096 bytes.
The demand GDS path reads the logical length, so padding only the migration
write would create an object that the demand path cannot reliably retrieve.
An unaligned object stays in RAM; migration does not change its layout or
silently round its logical length.

See the [copy provider contract](../gpu_connector/migration.md) for chunk
ordering, completion receipts, GPU registration, and quarantine behavior.

If GDS is full, first attempt to evict eligible GDS victims. If no space is
available or I/O fails, retain the RAM source, retry with bounded backoff,
and reject or bypass new cache admission as needed. Do not silently discard
the source as “demoted.” Explicit invalidation and shutdown may discard cache
contents; neither promises persistence. Temporary P2P receive objects are
released after use and are not mandatory demotion candidates.

## Completion and failure invariants

- A hit exposed for retrieval has a complete, valid object and a reservation
  on the allocation that will actually be read.
- GDS enqueue success is not I/O success. Each transfer returns a completion
  receipt retaining its native submissions and immutable expected byte counts.
  A stream-terminal callback validates every segment before admitting stores
  or reporting successful retrieval; negative and short results fail the
  operation. The existing blocking request worker waits for this checked
  result only when storage receipts are present. There is no device-wide
  synchronization, but GDS operations have less enqueue pipelining than the
  original path; RAM-only response timing is unchanged.
- Local and remote I/O must be terminal before buffers or slab extents can be
  reused. A request timeout or expired metadata lease is not proof that DMA
  has stopped. Cancellation must drain/fence the transfer, or quarantine its
  resources until quiescence; this applies on both sides of P2P.
- Peer disconnect, partial load, duplicate requests, and shutdown release
  ownership exactly once. Existing P2P timeout handling needs a transport
  lifetime audit before enabling hybrid operation.
- A failed terminal-event or callback enqueue quarantines its cache context
  and retained resources. Further transfers and context replacement are
  rejected, preventing repeated failures from accumulating unbounded pins.
  Such a context requires server recovery; a reaper cannot silently free it.
- No global index lock is held while waiting for disk, GPU, or network I/O.
- Preserve the full `ObjectKey`, including model, rank, group, and cache salt,
  through lookup, transfer, and migration.

Hierarchy prefetch results include a conservative `read_deadline`, based on
submission time before any read locks are acquired and the shortest retained
owner TTL. Server-local sessions keep this provenance; direct Python callers
pass the returned deadline to read and cleanup APIs. Managers check it under
their lock before attaching an I/O pin or completing keyed access. Pins also
capture the read-lock epoch, so an older GPU callback cannot decrement a
new reader's lock after expiry. An expired original lookup becomes a miss
rather than borrowing a newer request's lease.

Peer pins use opaque reservation identities and acknowledged, idempotent
subset release. A bounded retry queue keeps release identities until ACK.
Idle control-client recycling can discard lost response bookkeeping and retry
the same release safely; it does not cancel data transfers. Unknown DMA
completion instead quarantines buffers and blocks unsafe adapter teardown.

## Configuration and observability

The hierarchy uses the existing tagged manager configuration. The additional
`--local-hierarchy` option is introduced by phase one:

```bash
lmcache server --chunk-size 256 --eviction-policy LRU \
  --supported-transfer-mode lmcache_driven \
  --l1-manager '{"type":"DRAM","tag":"ram","size_gb":64}' \
  --l1-manager '{"type":"GDS","tag":"gds","size_gb":512,"path":"/mnt/nvme/lmcache","backend":"auto"}' \
  --local-hierarchy '{"ram_tag":"ram","gds_tag":"gds","p2p_receive_reserve_gb":4,"demotion":false}'
```

The 4 GiB receive allowance is included in the 64 GiB RAM pool. Add the normal
coordinator and P2P endpoint options to enable peer discovery; this example
only defines the local hierarchy. Set `demotion:true` to replace the RAM
discard controller with demotion. A deployment without peers can set
`p2p_receive_reserve_gb` to zero.

Retain backend discovery and platform validation: `auto`, `cufile`, `hipfile`,
`ugds`, and `phx` select the same implementations as pure GDS L1. For uGDS,
use `"backend":"ugds"` and `"path":"/dev/ugds_drv0"` in the GDS manager
object, with capacity no greater than the dedicated device range. There is
one GDS slab/backend per process. Demotion uses the common GPU transfer
interface, so it does not require POSIX access to a backend's storage.

Existing pure-tier options are unchanged. Demotion uses the RAM eviction
policy and watermark against capacity excluding the receive reserve; `noop`
and a zero eviction ratio are rejected for RAM. GDS retains its independent
policy. Initial migration limits are fixed: one operation, at most 16 MiB GPU
staging, a 30-second copy deadline, five seconds waiting for logical readers,
and one second between failed attempts. Failed candidates rotate to the recent
end of the policy so an unsupported object cannot starve later candidates.
The MP server creates the provider on visible accelerator index zero. Direct
Python users enabling demotion must inject a `MigrationCopyProvider` into
`StorageManager`; production orchestration stays independent of the concrete
GPU copy implementation.

Expose RAM and GDS used/capacity bytes, RAM receive-reserve occupancy, hit counts
and bytes by source, P2P lookup/load failures, allocation failures by intent,
and transfer latency by path. The demotion status reports in-flight bytes,
successes/failures, backoffs, quarantine state, cumulative retired RAM bytes,
and provider staging capacity/validated bytes. It has no pending migration
queue. Current retired bytes are reported by each manager. Distinguish GDS
residency from eligibility to serve peers in status output.

## Implementation phases and acceptance

### Phase one

Implement hybrid allocation, independent capacities and eviction, per-object
transfer validation, RAM-only P2P receive/export, and capability-based startup
validation. Preserve existing pure-tier behavior. Demotion remains disabled;
GDS is populated by direct GPU stores that overflow RAM.

Tests through public interfaces must establish:

- RAM and GDS store/retrieve round trips, including mixed batches, partial
  final chunks, alignment, multiple object groups, and allocation rollback.
- RAM/GDS local hits avoid peer loads; P2P receives use registered RAM even
  under ordinary RAM pressure; all misses and partial failures preserve trim
  and attention-window semantics.
- GDS offsets are never exported as RAM addresses. GDS-only peer objects are
  misses, while RAM objects remain remotely readable on the same server.
- Receive reserve exhaustion is bounded and cannot be caused by ordinary
  store admission. Concurrent readers and temporary receives release safely.
- Peer failure, timeout, and shutdown do not reuse buffers while DMA remains
  active. Pure-RAM P2P and pure-GDS operation remain compatible.

Use unit tests with controlled allocators/transports for scheduling and
failure behavior, plus hardware integration tests for actual GDS and P2P
transfers. Measure RAM-hit latency, GDS bandwidth, P2P latency, and reserve
pressure against the corresponding single-tier paths.

### Phase two

Implement required RAM-to-GDS demotion with bounded GPU staging, source-copy
reservations, atomic publication, delayed RAM retirement, and independent
pressure handling. Test concurrent local/remote reads, duplicate stores,
invalidation, copy failure, GDS exhaustion, and shutdown during migration.

Acceptance requires that an idle RAM victim can become GDS-resident and later
serve a local GPU read without P2P or recomputation. Failed demotion preserves
the RAM copy; successful demotion cannot reclaim RAM still leased to readers.
Benchmark foreground latency while demotion runs to tune migration limits.

### Validation on v0.5.8

The focused local suite passed 246 tests, with eight GPU or uGDS skips.
It covered MP transfer completion, full and partial chunks, lookup, RAM-to-GDS
demotion, and filesystem recovery. P2P test execution and uGDS hardware
validation on the rebased branch remain deferred.

### Validation recorded on 2026-11-07

These results are for the pre-rebase v0.5.7 branch. Phase one was committed
as `dde766b2` on that branch. The PowerPoint and PDF also record that version
of the design and its validation.

- The focused local suite passed **156 tests**, with eight hardware-dependent
  skips and three peer-related cases deselected. Local tests cover read
  reservations during copying, delayed physical retirement, invalidation,
  bounded shutdown, short/negative receipts, unknown-completion quarantine,
  full GDS with locked victims, publication timeout, and candidate starvation.
- Both single-node uGDS tests passed on `172.17.2.18` with an RTX A1000,
  PyTorch 2.13.0+cu130 and the existing CUDA extension build. Automatic RAM
  pressure migrated a 24 MiB object through the 16 MiB staging allocation;
  RAM usage reached zero, GDS usage reached 24 MiB, and a subsequent L1-only
  prefetch selected GDS and verified every byte through the GPU read path.
  A one-byte object failed alignment validation without quarantine, remained
  readable in RAM, and left no GDS destination allocated.
- Hardware source archive SHA-256:
  `7d8993dd863c51f72627b265e98b53f357d13dbf00a4a55d384f685e11f3f3b6`.
  Only the authorized `/dev/ugds_drv0` device was used. The roughly 0.102-second
  observed migration wait includes polling and is not a bandwidth benchmark.
- All non-Rust pre-commit checks passed. Strict Sphinx still reports the same
  31 pre-existing diagnostics as phase one; there are no new diagnostics.
- **Further P2P testing is deferred** until a second node is available.
  Earlier phase-one same-host TCP results are retained; this phase does not
  establish multi-node/RDMA behavior, full serving performance, or hardware
  qualification of the other supported GDS backends.

With the uGDS library on the loader path, the hardware checks are opt-in:

```bash
UGDS_TEST_DEVICE=/dev/ugds_drv0 LMCACHE_RUN_DEMOTION_UGDS_TEST=1 \
  python -m pytest --confcutdir=tests/v1 -q \
  tests/v1/distributed/test_ram_gds_demotion_hardware.py
```

The test creates a 64 MiB slab on the specified disposable device. Foreground
latency under sustained migration pressure remains a performance qualification
task; the fixed bounds do not promise a latency target.

### Main code areas

All paths below are relative to the repository root:

| Area | Expected work |
|---|---|
| `lmcache/v1/distributed/config.py` | Independent capacities, allocation budgets, compatibility checks. |
| `lmcache/v1/distributed/memory_manager/` | Existing per-medium allocators and allocation-size contracts. |
| `lmcache/v1/distributed/l1_manager/` | Placement coordination, allocation budgets, migration and reservation lifetime. |
| `lmcache/v1/distributed/storage_manager.py` and `storage_controllers/` | Miss planning, RAM-only receives, per-medium eviction and demotion scheduling. |
| `lmcache/v1/distributed/l2_adapters/p2p_l2_adapter.py` and `transfer_channel/` | Destination eligibility and transfer lifetime guarantees. |
| `lmcache/v1/multiprocess/modules/p2p_controller.py` | RAM-only export, peer locks, and address validation. |
| `lmcache/v1/multiprocess/http_server.py` and `engine_context.py` | Hybrid startup and RAM registration plumbing. |
| `lmcache/v1/memory_management.py`, `gpu_connector/`, and `platform/` | Complete object metadata, mixed transfers, bounded migration staging. |

Review API names, transfer cancellation guarantees, and backend-specific copy
mechanisms during implementation. The hierarchy, RAM-only P2P contract, and
requirement for phase-two demotion are fixed by this design.
