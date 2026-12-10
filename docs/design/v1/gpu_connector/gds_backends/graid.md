# Graid SIO filesystem GDS backend

The Graid SupremeIO (SIO) backend lets LMCache MP store and restore KV cache
objects on a Graid virtual drive.

Select `--gds-l1-backend graid --gds-l1-path <directory>` for a GDS-only
LMCache MP server. In a tagged RAM/GDS hierarchy, use `"backend":"graid"`
and `"path":"<directory>"` on the GDS manager. Select the backend explicitly.
An unsupported configuration fails server startup with a diagnostic. The
existing automatic backend selection continues to apply.

The directory may be a mount root, bind mount, or subdirectory of an XFS
filesystem backed by a supported Graid VD. Resolve its actual backing device
and verify both the directory and slab descriptor before truncating or
preallocating the slab. Require CUDA and `O_DIRECT`. A filesystem mounted
below the selected Graid mount must pass the same backing-device check.

The MP adapter requires ABI 1 of `libgraid_gds.so`, synchronous direct reads,
and the producer-parity write ABI for the configured window count.

## I/O contract

The implementation pairs LMCache MP with Graid SIO 2.1.0 on Linux. The
validated integration used LMCache `912dee56d` and container Graid GDS
library `31598711b`. The gpuraid branch `v2.1.0-AE-lmcache-gds` documents
the driver and CUDA core in `docs/lmcache-gds-design.md`.

| Operation | LMCache responsibility | Graid responsibility |
| --- | --- | --- |
| GPU store to GDS | Reserve an unpublished XFS slab range, pack KV on the owning rank GPU, pad to complete stripes, and provide the P or P/Q sidecar. | Validate the mapped range, select an eligible queue, retain DMA leases, and submit member writes and any journal I/O. |
| GDS restore | Validate every receipt and scatter logical bytes from the rank workspace. For a degraded peer restore, copy validated bytes from controller staging first. | Build member PRPs for direct SSD DMA to the registered workspace or controller staging. Reconstruct missing data on the Graid GPU. |
| RAM-to-GDS demotion | Write from aligned RAM and keep the source readable until the full write succeeds and the GDS object is published. | Apply the appropriate parity, journaling, and member submission path for the live RAID state. |

GDS-only mode uses the slab as its L1 tier. In the tagged hierarchy, RAM is
the first local tier and GDS serves capacity spills and demoted objects. See
the [RAM/GDS placement and demotion design](../../distributed/ram-gds-p2p-hierarchy.md)
for ownership and lookup ordering.

The native interface owns registration, I/O submission, completion, and
teardown. It keeps GPU mappings and the slab file alive through terminal
completion. Eligible healthy RAID5 and RAID6 reads use member SSD DMA
directly into the owning rank's registered GPU workspace.

Use 4 KiB-aligned file offsets, buffer offsets, and lengths. A complete read
returns the requested byte count after the bytes are visible to CUDA. Validate
the full count before scattering into KV pages. A short or failed read
invalidates the scratch destination. The MP server reports a failed restore
so the engine can recompute the affected KV. The NVMe transfer engine submits
a batch, synchronizes the issuing stream once for opted-in reads, and checks
their receipts before returning to the scatter caller. Graid opts in through
`GDSBackend.requires_read_validation`; other backends retain stream ordering
and their existing terminal validation.

For GPU-originated writes, new data and producer-computed parity stay in
LMCache's registered GPU write allocation through member SSD completion.
Writes cover complete stripes. Graid retains mappings through completion,
abort, and client exit. The [Graid adapter](../../../../../lmcache/v1/gpu_connector/gds_backends/graid.py)
binds the native capabilities and owns the slab and buffer handles.

## Slab capacity and lifetime

`--l1-size-gb` sets the slab capacity in GiB for a GDS-only server. The
backend opens `lmcache_gds_slab.bin` in the supplied directory, validates
the file descriptor, and preallocates the file with `posix_fallocate`.
The cache index lives in the MP process. Opening an existing slab truncates
the file and starts an empty cache. A launcher that creates a fresh directory
per start leaves any previous slabs allocated on XFS.

Producer-only admission builds a virtual allocator for each eligible FIEMAP
range. A KV object needs an aligned, contiguous slot in one range. A warning
from `AddressManager` about a failed allocation therefore describes slab
placement. In the 32 GiB Qwen configuration, LMCache logged failures for
56.47 MiB objects around an LRU eviction pass. The test filesystem still
had ample free blocks. A failed reservation can leave a cache entry absent
and reduce the prefix hit on a later request. The GDS capacity, producer
GPU write-window count, and Graid BAR1 scratch pool are independent budgets.
[GDS allocator](../../../../../lmcache/v1/distributed/memory_manager/gds_l1_memory_manager.py)

## Qualification

Use `/mnt/graid` on the authorized SIO test node. Verify the backing-device
check through a second mount path and a subdirectory. Record NVMe command
addresses inside the registered GPU window and verify byte equality in CUDA.
Exercise short reads, I/O errors, concurrency, and shutdown with work
outstanding before the backend is enabled for use. Cross-node P2P testing
is deferred.

## SIO read checkpoint

On the RTX A1000 test node, a paired SIO server, core, and kernel build from
`bbf87c5fb` read 4 KiB and 2 MiB from XFS on `/dev/gdg0n1`. The probe
used a window of the real LMCache CUDA cache context's transfer allocation.
The data matched on CUDA. The 4 KiB SRAID request issued a member SSD read
with PRP1 equal to the start of the registered GPU BAR window. Phoenix was
unloaded during the test.

At this checkpoint, healthy RAID5 reads used SRAID and native GDS writes
used the Graid GPU queue. The current GDS branch adds optional SRAID write
routes.

## CUDA staging ownership

Staging allocation goes through the active GDS backend. Graid allocates a
shareable CUDA VMM range through `graid_gds_allocate_buffer` and uses CuPy
and DLPack to expose a torch view. The native library pads the range to
find a physically aligned BAR window covering the request rounded to 2 MiB.
The padded native pin is at most 1 GiB. Logical tensors retain their
requested byte length. The common context transfers slices of at most 16 MiB.

After stream completion, unregister every logical slice, then call
`graid_gds_release_buffer` before dropping the tensor view. Failed native
release retains ownership for retry. Rank read workspaces, producer write
windows, and direct hardware readback use this allocation contract.

## Native library checkpoint

The SIO native library queries the driver's capability bits before opening a
GDS context. It checks the XFS file descriptor and resolves its actual block
device through sysfs. A prepared CUDA allocation can contain multiple
registered logical regions. The pin limit is 1 GiB, which allows
up to 1022 MiB of logical staging plus the 2 MiB alignment window.

The hardware ABI test read 24 MiB from `/mnt/graid` into a prepared CUDA buffer
across 16 MiB and 8 MiB native regions. Both completions reported the expected
byte counts and the full buffer matched.

## Direct write qualification checkpoint

An independent Graid core CUDA process imported a read-only mapping of a
4 MiB RTX A1000 VMM allocation and verified every byte after both orderly
exporter exit and exporter SIGKILL. The SIO driver accepted a BAR pin while
the exporter was alive. The lifetime probe releases that pin before exit
and therefore qualifies the CUDA allocation reference only.

On this node, CUDA returned `CUDA_ERROR_NOT_SUPPORTED` for both
`SYNC_MEMOPS` on the VMM allocation and explicit PCIe BAR1 DMA-BUF export.
The ordinary DMA-BUF mapped the entire 4 MiB for DMA to each of the nine
RAID5 members with both static and dynamic attachment, before and after
exporter SIGKILL. PD 0 also passed after normal exporter exit. The mapping
probe maps and unmaps on each call. It submits no storage commands.

At this checkpoint, the SIO core reserved a 4.1875 MiB BAR1 arena on the RTX
A1000 for one native RAID5 write at a time. A dedicated 64 KiB page held the command
descriptor. The remaining pages hold old data and parity across write stages.
The core restores the ordinary per-command buffers before publishing the
completion. For a native write, the core translates payload PRPs through the
command's imported LMCache address range, and the SSDs use the corresponding
member DMA addresses.

The kernel lease retains static DMA-BUF attachments to all participating
members. It verifies that each mapping covers the full pinned range at the
addresses used by the command. It unmaps the attachments after the last
reference drops, in process context. In the paired SIO hardware probe, the
same 2 MiB pinned range matched the DMA addresses of all nine members
simultaneously. The probe rejected an intentionally incorrect address,
closed the original DMA-BUF handles and confirmed the lease remained active
after normal exporter exit and SIGKILL. An independent CUDA import also
stayed alive for the data check.

## Request-level bridge and validation

The native library resolves the slab's VD to its Graid controller before the
first I/O that needs the core mapping. LMCache sends the pin, allocation, and
slab descriptors to the root-owned core socket. The core imports the CUDA
allocation with read and write access and exports a DMA-BUF for that address.
The kernel verifies the bidirectional DMA range against the original pin for
each online member and computes the GPU address using the pin offset.

The kernel owns the pin and the DMA lease independently of the application
and request tag. It publishes the command and registration reference before
ringing the submission doorbell. The core checks the command identity and
selects its GPU scratch slot. A successful native completion releases the
request reference. Cancellation before publication releases its reservation.
An uncertain in-flight completion quarantines the affected registration.
Driver teardown retains the physical pin and DMA attachments until safe
retirement is established. The validated deployment needed a node restart
after a fatal CUDA fault left GDS references quarantined. Cooperative
no-reboot recovery is a separate gpuraid prototype with software validation.
Fatal-fault reclamation still requires verified GPU and SSD DMA quiescence.

The issuing stream queues a system-scope CUDA fence before its host callback
starts direct I/O. On the RTX A1000, three distinct GPU-produced patterns
each at 4 KiB and 512 KiB matched both file readback and native GPU readback.
The trace recorded lease publication and retirement for every write before the
callback returned. LMCache also demoted and read back an aligned 24 MiB
object and preserved the RAM entry on an unaligned request. The abort and
failed-reset ownership rules were tested in software. Hardware fault injection
and per-member write-command traces were deferred.

### Cooperative shutdown recovery

With a matching SIO driver, core, service, and native library, cooperative
shutdown can reclaim quarantined registrations after both original CUDA
owners acknowledge quiescence, every published request completes, and the
driver verifies shutdown of each original SSD. Stop LMCache cleanly before
stopping Graid so the library can drain its submissions and seal its pins.
Graid retains the mappings when it cannot verify quiescence. A fatal CUDA
fault that prevents the original core from acknowledging shutdown still
requires a reboot on the tested hardware. Cooperative recovery has local
test coverage and awaits hardware qualification.

## Degraded RAID5 and RAID6

### Strict direct reads

SIO admits native reads on a stable degraded VD when the core advertises
`DEGRADED_READ` and the destination is registered on the controller GPU.
RAID5 allows one unavailable member. RAID6 allows one or two.

The Graid GPU queue submits member reads. Surviving SSDs DMA requested
blocks directly into the owning TP rank's registered workspace on the
controller GPU. If a request needs a block on a missing member, the
surviving SSDs DMA extra reconstruction inputs into Graid-owned GPU
scratch. The Graid GPU can also reuse requested blocks already in the
workspace. It reconstructs missing data and writes the recovered bytes
directly into their final offsets in the workspace. RAID5 uses P for
one missing data block. RAID6 uses surviving P or Q for one missing
data block and both P and Q for two. LMCache validates the read batch
after member DMA and reconstruction complete, then scatters the KV
into the rank's model pages.

| TP rank placement | Starting with a stable degraded VD | An optimal VD loses a member while serving |
| --- | --- | --- |
| Controller GPU | The rank can register its workspace and restore through the GPU queue. | The driver may reuse the local registration once the VD stabilizes, provided its DMA attachments still match all surviving members. |
| Peer GPU | LMCache qualifies controller staging and the local GPU copy path. | Direct peer reads lose eligibility. LMCache retries a drained attempt through controller staging when the VD is stably degraded. Uncertain I/O quarantines the old workspace. |

Peer admission checks the whole VD state, even when the request needs
only blocks on surviving SSDs. The peer alias on the controller GPU is
read-only. Eligible optimal RAID5 and RAID6 peer reads target their
registered rank workspace directly. Every required TP shard must validate
for the restore to succeed.
Uncertain DMA retains the registration and buffers under the existing
quarantine rules.

Native admission stops during rebuild and topology transitions. If a
surviving or returning member lacks a matching DMA attachment, the
controller-local workspace must be released and re-registered before
native I/O resumes. See the gpuraid guide's RAID5 and RAID6 section for
the member DMA and reconstruction paths.

### Controller staging for degraded peer restores

On a stable degraded RAID5 or RAID6 VD, LMCache uses a bounded registered
staging workspace on the Graid controller GPU for peer-rank reads.
Surviving SSDs DMA requested bytes into the staging workspace and
any extra data or parity needed for reconstruction into the core's
existing GPU scratch. The Graid GPU queue reconstructs missing bytes
into the staging workspace and completes the ordinary native read.

After validating all native read receipts and the admitted DG
generation, LMCache copies the logical KV bytes to the requesting
rank's workspace with one same-node GPU-to-GPU copy per completed
range. The rank waits for that copy before scattering into KV pages.
The rank workspace only needs to be a CUDA copy destination on this
route. The data remains on GPUs throughout. Controller-local reads and
eligible optimal RAID5/6 peer reads still use direct DMA to their rank
workspaces.

Route selection uses the live generation and stable-degraded bit in
`QUERY_GEOMETRY`. The paired native library qualifies the controller
registration with `graid_gds_prepare_read_staging` and grants CUDA
read access to the peer. LMCache allocates one controller workspace
per participating peer GPU, sized by `read_workspace_bytes`, when that
peer first uses the degraded route. Rank startup checks that its
workspace can hold the largest aligned object. Larger restores use
bounded batches.

If the DG changes before LMCache accepts a read attempt, discard that
attempt's results. Wait for known completion of all submitted member
DMA and CUDA operations before recycling their slots. On a stable
degraded generation, revalidate the surviving member attachments and
retry as a fresh staged read, or report a failed cache restore if a
retry is unavailable. Foreground and lookup prefetch share this route.
Keep the staging slot through native completion and synchronization of
the GPU copy stream. Keep the peer destination through scatter. Quarantine
ranges with uncertain completion and retain the references needed
to prevent reuse.

Software tests cover the generation transition, native read failures,
unqualified peer copying, and retention after uncertain DMA or CUDA
copy completion.

#### RAID5 hardware validation on two H100s

On 2026-12-10, the test used the existing three-member RAID5 VD on
`/mnt/graid` at `172.17.2.24`, two H100s with MPS enabled, and a
separate test slab. Both ranks restored 24 MiB byte for byte through
direct DMA while DG0 was optimal.

For the transition probe, PD1 went offline after native SSD AIO had
completed and before LMCache accepted the healthy peer result.
LMCache discarded that attempt, reread the same extent into the
controller workspace, and copied 24 MiB to the peer. The bytes matched.
Four further reads per rank matched with PD1 offline. A fresh peer
workspace also qualified and restored data while the DG was degraded.

On stable degraded RAID5, Qwen TP=2 replayed an 11,767-token prompt after
clearing vLLM's prefix cache. LMCache reported 6,400 restored tokens on
each rank. The native AIO trace recorded 15 segments and 104,501,248
bytes per route into TP0's workspace and controller staging for TP1.
The peer rank's workspace received the logical KV through a GPU copy.
The original driver and XFS mount were restored and PD1 began rebuilding.
Evidence is in `/root/graid24-controller-staging.jDhH4B/` on the test node.
Hardware validation for RAID6 peer staging and member loss with active
SSD DMA remains open. Cross-node P2P testing remains deferred.

### Degraded RAID5 writes

Degraded writes read new data from the LMCache allocation and use Graid GPU
scratch for old data and parity. The RAID5 journal resolves new-data addresses
through the request's CUDA mapping. Journal-data completion precedes the
metadata and final data commits. The driver retains the DMA lease through
terminal completion.

## RAM-to-GDS demotion

Set `"demotion":true` to enable RAM-to-GDS demotion. LMCache always writes
from aligned RAM on Graid and lets Graid handle parity and journaling.
It publishes the GDS object after validating the write and retires the RAM
allocation after its readers release it.

Remove `demotion_write_path` and `graid_producer_parity` from existing
hierarchy JSON before upgrading. Omit `demotion_cuda_device` for Graid.
The parser rejects both removed fields. The native Graid demotion experiments
used the library's `graid_gds_write_parity_async` and
`graid_gds_write_pq_async` APIs. The
[producer-only foreground policy](#producer-only-foreground-writes-and-local-tp-restores)
continues to use live geometry for GPU-resident writes.

### Historical CUDA-staged producer-parity qualification

These results describe the former LMCache demotion option and the native
Graid parity APIs.

With Linux 6.8.0-139, PyTorch 2.13.0+cu130 and the SIO GDS candidate, the
producer H100 at `0000:41:00.0` wrote to the test XFS VD at `/mnt/graid`.
The Graid H100 at `0000:01:00.0` restored the object. Every 24 MiB case
retired the RAM entry and matched all `25,165,824` bytes after restore.

| Test state | RAID5 | RAID6 |
| --- | --- | --- |
| Optimal, fresh unwritten slab | Passed | Passed |
| Optimal, initialized slab | Passed | Passed |
| Optimal, Always On journal | Passed | Passed |
| Degrade Only journal, PD1 offline | Passed | Passed |
| Degrade Only journal, PD1 and PD2 offline | Beyond RAID5 redundancy | Passed |

The standard same-GPU Graid demotion and unaligned-object rejection controls
also passed. The lease trace recorded 320 submissions and 320 retirements
across the matrix and controls, with zero quarantines. Each initialized
producer run admitted and closed two parity descriptors. The fresh runs
completed through the ordinary write fallback without parity admission.
These are correctness runs. Their wall time includes background scheduling.

Member SQ/CQ tracing confirmed that the 120 KiB aligned writes used the
producer H100 for all 30 data pages and 15 RAID5 P pages or 10 RAID6 P/Q
pairs. The mixed 2 MiB writes still used producer DMA for all 512 data
pages. The member writes used 254 producer P pages on RAID5 and 169 producer
P/Q pairs on RAID6. Partial stripes and stripes split at block request
boundaries used Graid H100 scratch for old data and parity. The journaled
runs used the same producer and scratch addresses for the journal payload
and final member writes. The traces recorded 10 ordered RAID5 journal
transactions and 7 ordered RAID6 transactions. Independent raw checks on
three full stripes per RAID mode matched the data and computed P or P/Q.
The RAID6 raw check ran before recreating RAID5 because recreation zeros
the disposable sample locations.

Cross-node P2P testing remains deferred.

## Producer-only foreground writes and local TP restores

Native Graid GDS requires a whole-VD RAID5 or RAID6 XFS slab with 4 KiB
strips and `O_DIRECT`. The matched Graid driver, core, and native library must
expose live geometry, producer-parity writes, and synchronous direct reads. Enable
`GRAID_GDS_EXPERIMENTAL_FULL_STRIPE_PARITY=1` in the Graid core service. For
ranks on peer GPUs, also enable `GRAID_GDS_EXPERIMENTAL_PEER_WRITE=1` and
make the Graid controller GPU and the selected rank GPUs visible to MP.

Use the explicit `graid` backend. It always uses producer parity for GPU writes
and direct reads into the rank's registered workspace. The optional
`--gds-l1-backend-config` JSON, or `backend_config` on a tagged GDS manager,
configures `write_windows_per_rank` and `read_workspace_bytes`. The examples
use the defaults of 32 write windows and a 160 MiB read workspace per rank.

Remove `foreground_write_policy`, `strict_direct_reads`, and
`read_max_bytes_in_flight` from existing Graid backend JSON. Keep any custom
`write_windows_per_rank` and `read_workspace_bytes` values.

```bash
lmcache server --supported-transfer-mode lmcache_driven \
  --chunk-size 1600 --separate-object-groups --eviction-policy LRU \
  --l1-size-gb 2048 --gds-l1-path /mnt/graid/lmcache-slab \
  --gds-l1-backend graid
```

Use tagged tiers for RAM-first placement, with foreground GDS spills and
host-direct RAM demotion.

```bash
lmcache server --supported-transfer-mode lmcache_driven --eviction-policy LRU \
  --l1-manager '{"type":"DRAM","tag":"ram","size_gb":16}' \
  --l1-manager '{"type":"GDS","tag":"gds","size_gb":32,"path":"/mnt/graid","backend":"graid"}' \
  --local-hierarchy '{"ram_tag":"ram","gds_tag":"gds","p2p_receive_reserve_gb":0,"demotion":true}'
```

The server discovers the live data width and sizes each allocation in complete
stripes. It aligns the logical range to the physical stripe phase within one
eligible FIEMAP extent. The object keeps its original logical length. The
rank-local staging window zeroes any tail padding before the producer GPU
calculates P or P/Q. Graid validates the geometry generation and each
child command before submitting member writes. On optimal RAID5/6, the
driver tries SRAID for eligible full-stripe requests by default. SRAID
ineligibility or resource pressure before member submission can move the
request to the GPU queue. Writes that require journaling use the GPU queue.
Either route lets the SSDs fetch data and parity from the producer window.
A rejected or short write leaves the GDS object unpublished. A controller
or DG generation change requires an MP restart to pick up new geometry.

#### Direct restores

LMCache allocates one 160 MiB GPU workspace per TP rank. Set
`read_workspace_bytes` to override that size in 4 KiB increments. The Graid
pin includes 2 MiB of alignment allowance, so the maximum usable workspace is
1022 MiB. Rank registration requires an eligible native read route and
capacity for the largest 4 KiB-aligned KV object, including any sliding-window
lead blocks. This routing supports local TP=1/2/4/8 when each rank qualifies.

Each scatter processes up to four regular objects, bounded by workspace
capacity. Large restores reuse slots in subsequent batches after SSD reads
and GPU scatter complete. Graid registers the workspace for SSD DMA and can
attach an eligible peer rank's mapping to an optimal RAID5 or RAID6 VD.
Graid tries SRAID first and can use the GPU queue if SRAID cannot submit
the read. Both routes DMA to the same BAR1-backed rank workspace. For
RAID6 peer workspaces the driver and core must both support the RAID6
GPU-queue fallback capability. See [strict direct reads on a degraded
VD](#strict-direct-reads) for controller-local reconstruction and peer
rank admission, and [controller
staging](#controller-staging-for-degraded-peer-restores) for
same-node peer ranks on stable degraded RAID5/6.

The workspace capacity sets the read byte budget. LMCache can keep up to
22 segments in flight per rank, each up to 8 MiB. With
`graid_gds_read_batch_sync`, eight shared native CPU workers submit Linux AIO.
Each rank's MP worker collects and validates the completions before scatter.
Libraries with synchronous direct reads use caller-thread submissions when
the batch symbol is unavailable. LMCache drains outstanding reads on error
and quarantines uncertain DMA before releasing any mappings.

#### Start native AIO at lookup

With native AIO, each eligible MP worker can reserve one additional
workspace of the same size for one lookup
at a time. The worker registers its logical rank alongside the KV layout so
the scheduler's model-wide lookup can resolve each local DMA destination.
When the L1 lookup has locked the objects, MP pins the slab extents and
starts AIO into that rank's workspace on a background worker. The lookup
reports the existing cache hit count while the reads run.

Retrieve joins the reads and uses the resulting GPU views as the inputs to
the existing KV scatter. The dedicated workspace remains reserved through
stream-terminal scatter completion. A cancelled, expired, or superseded
lookup makes its reservation reclaimable after I/O has completed. An
uncertain DMA completion retains the source pins and the workspace. Busy,
ineligible, oversized, and terminally failed prefetches use the existing
retrieve path. Each extra workspace uses up to `read_workspace_bytes` per
rank plus the usual registration alignment allowance.

The three-drive Phison RAID5 test used the same 64 Qwen3.8-Flash-Next
prompts per backend at concurrency four in EvalScope 1.15.1. Both H100s ran
with MPS, TP=2, 160 MiB per-rank read workspaces for native GDS, and an
8,192-token batch limit. The Graid driver enabled `sraid_gds_producer_parity`.
The `fs_native` run used `O_DIRECT` with `skip_l1` for store and prefetch.

| Metric | Native Graid AIO | Disk-only `fs_native` |
| --- | ---: | ---: |
| Cold mean TTFT (ms) | 2,331.81 | 2,446.36 |
| Cold VD write throughput (MiB/s) | 258.25 | 258.94 |
| Cold VD writes on SRAID / GPU | 30,120 / 0 | 29,803 / 243 |
| Replay mean TTFT (ms) | 798.16 | 863.64 |
| Replay mean LMCache restore latency (ms) | 133.13 | 152.50 |
| Replay VD read throughput (MiB/s) | 425.66 | 426.43 |
| Replay VD reads on SRAID / GPU | 82 / 15,950 | 46 / 18,375 |

All 30,040 native GDS payload writes took SRAID. The SRAID busy check or its
holdoff routed most replay reads through the GPU queue for both backends.
Each replay read 17.85 GiB from disk and restored 819,200 tokens per rank with
zero vLLM local prefix-cache hits. VD throughput spans the full EvalScope run.
Restore latency spans LMCache prefetch submission through the later rank's
`Retrieved` log, which can precede asynchronous GPU scatter completion.

The matched Qwen3.8-Flash-Next TP=2 replay used MPS on two H100s, an
8,192-token batch limit, and 160 MiB read workspaces on a five-drive RAID5 VD.
The 64 cached prompts ran at concurrency four on `/mnt/graid` and restored
819,200 tokens per rank in both runs. Both runs completed without preemptions.

| Cached replay metric | Synchronous reads | Native AIO |
| --- | ---: | ---: |
| Output throughput (tokens/s) | 195.4 | 193.7 |
| TTFT p50 / p95 (ms) | 828 / 1,471 | 833 / 1,268 |
| VD read throughput (MiB/s) | 409.3 | 406.2 |
| VD queue depth, mean / sampled peak | 3.22 / 175 | 5.64 / 252 |

A separate 12-request replay traced 528 completed AIO reads on eight
submitter threads. Both ranks reached 22 outstanding reads at the same time.
Member DMA targeted both rank workspaces through SRAID and the Graid GPU
queue. Cross-node P2P testing remains deferred.

At concurrency one on two H100s, 64 cached requests restored 819,200 tokens
per rank. The completion-driven scheduler at 16 MiB per rank measured a
44.3 ms median restore versus 20.3 ms with disk-only `fs_native`. An earlier
wave-based run measured 45.3 ms. In separate four-request traces with the
same prompts, the median time without a native read in flight fell from
4.3 ms to 1.8 ms.

With 160 MiB workspaces and budgets, a matched 64-request Qwen replay at
concurrency one on the five-drive RAID5 VD restored 819,200 tokens per rank
with MPS on. Native Graid measured 28.1 ms median and 33.0 ms p95 LMCache
restore time, versus 22.4 ms and 25.5 ms for disk-only `fs_native`. Median
time to first token was 381 ms and 410 ms, respectively. Four extra Graid
replays traced 22 successful direct reads per rank per request and reached
22 in flight on each rank, with a combined peak of 43.

In a matched EvalScope run on two H100s and a five-drive RAID5 VD, the
16 MiB budget let each rank overlap reads into three direct object workspaces.
The zero-budget control reached one workspace per rank. Both modes restored
819,200 tokens per rank over 64 cached requests at concurrency four. Prefetch
changed p95 time to first token from 1.52 s to 1.27 s and averaged 400 MiB/s
of VD reads versus 395 MiB/s in the control. Mean sampled VD queue depth was
0.22 with prefetch and 0.21 in the control. The same workload on `fs_native`
with direct I/O and the installed Graid driver averaged 408 MiB/s and a VD
queue depth of 3.10, with a p95 time to first token of 1.24 s. An uncapped
64 MiB native trial hit read I/O errors during warm-up.

On two H100s with RAID5, a four-request trace recorded 32 native reads into
these workspaces. In a separate 64-request replay at concurrency four, each
TP rank restored 819,200 tokens. That initial prototype kept duplicate
workspace allocations. Its successful trial used 91 vLLM KV blocks
per rank and a 65,536-token context limit after the 126-block configuration
ran out of CUDA memory during the initial store. The earlier staged benchmark
used 126 blocks per rank, so its results include the effect of different
vLLM scheduling capacity.

The compact workspace kept 126 KV blocks per rank and reached four active
requests. In a matched Qwen3.8 TP=2 test on two H100s with MPS, both modes
used a 262,144-token context, an 8,192-token batch limit, and 64 replays at
concurrency four. Both ranks restored 819,200 tokens in each mode. The
direct path reported 1.23 s p95 TTFT and 189.6 output tokens/s. The staged
path reported 1.63 s and 193.8 output tokens/s. Rank 0 p95 LMCache restore
time was 177 ms direct and 180 ms staged. Cold-run TTFT also varied across
the two runs, so the replay TTFT difference alone does not isolate the
effect of removing the staging copy. A separate four-request trace captured
48 direct read calls and confirmed two reads in flight into one workspace.

A follow-up used the patched Graid driver, core and native library for both
modes, with direct reads on TP0 and only TP1's routing varied. The trace of
four replays recorded 48 direct native reads into TP1 and 88,400 member PRP
pages in TP1's BAR1 range across five SSDs. In the matched 64-request replay,
each rank restored 819,200 tokens in both modes. TP1 direct reported 1.48 s
p95 TTFT and 189.2 output tokens/s. TP1 staged reported 1.59 s and 192.2
output tokens/s. TP1 p95 LMCache restore time was 181 ms direct and 183 ms
staged. Both modes reached four active requests with 126 KV blocks per rank.

MP leases up to `write_windows_per_rank` producer windows per participating
CUDA device. The range is 1 through 128 and the default is 32.
Windows are allocated in groups on demand. Counts above one require
`graid_gds_write_producer_sync` in `libgraid_gds`. Set the count to `1` to use
the single-window producer path with an older library. Each Graid allocation
packs several data windows and their separate parity sidecars under one BAR1
registration. Thirty-two 1 MiB windows on five-member RAID5 use two registrations
and 44 MiB of GPU allocation including parity and alignment.
Different producer devices can write concurrently when their ranks have
separate MP GPU workers. Set `--max-gpu-workers` high enough for the rank
clients. Each window remains exclusive until its data and parity DMA complete.
Concurrent producer writes fence their CUDA work before independent host
workers issue direct writes. With the 1 MiB native library, each window
submits up to 1 MiB per write, rounded down to a whole RAID stripe. MP drains
all submitted windows in a batch before committing or aborting the object.
Host-direct demotion keeps exclusive slab admission. An uncertain completion
closes window admission until the context can be safely torn down.

Host-direct demotion uses synchronous `O_DIRECT` writes from aligned RAM with
separate aligned zero padding for the tail. The RAM copy stays valid until
the demotion controller publishes the checked GDS extent.

After verifying live Graid geometry, set `LMCACHE_GRAID_TEST_DIRECTORY` to
the Graid XFS mount and `LMCACHE_GRAID_TEST_TP` to the number of rank GPUs
you exposed to MP. The hardware tests use private slab directories.

```bash
LMCACHE_GRAID_TEST_DIRECTORY=/mnt/graid LMCACHE_GRAID_TEST_TP=2 \
  python -m pytest tests/v1/distributed/test_ram_gds_demotion_hardware.py \
  -k 'producer_only_stores or host_direct_demotes'
```

On the five-drive RAID5 test VD, GDS-only and RAM+GDS stores and restores
passed at TP=1 and TP=2, including host-direct demotion under RAM pressure.
On `172.17.2.24`, a two-H100 MP data-path benchmark wrote 32 MiB per rank
per trial. Both builds used the same 1 MiB Graid library and producer-only
parity. Independent windows increased traced peak VD write depth from 1 to 2
and median throughput over ten warm trials from 326.5 to 618.7 MiB/s. Both
ranks restored their original bytes. Fresh runs included first-use CUDA and
Graid buffer registration and were measured separately.

A separate single-rank benchmark on the peer H100 used 32 MiB per trial.
The 1, 2, and 32 window settings reached peak VD queue depths of 1, 2, and 20.
Median warm throughput over five trials was 332.0, 615.1, and 1,696.3 MiB/s,
respectively. All three settings passed byte-exact disk readback.

### Qwen TP=2 with 32 windows per rank

On December 2, 2026, Qwen3.8 Flash Next FP8 ran with TP=2 across the two H100s
at `172.17.2.24`. LMCache used a GDS-only slab on the five-member RAID5 XFS
VD at `/mnt/graid`, with producer-only parity and 32 write windows per rank.
The cold store used one 6,729-token prompt. The burst used four concurrent
6,737-token prompts with distinct prefixes after the producer windows were warm.

| Workload | VD data | Peak VD QD | I/O-span throughput | Throughput while writes were outstanding |
| --- | ---: | ---: | ---: | ---: |
| Single cold prompt writes | 511.7 MiB | 34 | 1,462.9 MiB/s | 1,694.5 MiB/s |
| Four concurrent cold prompt writes | 2,046.6 MiB | 64 | 817.0 MiB/s | 1,760.7 MiB/s |
| Prefix-cache replay reads | 242.4 MiB | 13 | 2,758.9 MiB/s | — |

The XFS extent map scoped the block trace to the slab. I/O-span throughput
uses the interval from the first VD request issue to the last completion. In the
four-prompt burst, this interval was 2.5052 s, with writes outstanding for
1.1624 s and no slab write outstanding for the other 1.3428 s. Average VD write
depth was 5.47 over the full I/O span and 11.80 while writes were outstanding.
The trace captured 2,016 writes of exactly 1 MiB and 56 smaller tail writes.

After resetting vLLM's local prefix cache and replaying the 6,729-token
prompt, both ranks restored 4,800 tokens from the Graid slab. TP0 on `cuda:0`
took 97 ms, and TP1 on `cuda:1` took 115 ms. vLLM recorded 4,800 external hit
tokens and zero local hit tokens. The native trace recorded 20 successful
slab reads totaling 254,214,144 bytes. Both responses were `Blue`.
Cross-node P2P testing remains deferred.

### Four concurrent 1M-token Qwen4 replays at TP=2

On December 4, 2026, Qwen4-35B-A3B FP8 replayed the same four distinct
1,000,000-token prompts concurrently on the two H100s at `172.17.2.24`.
One LMCache MP server used a shared 4 TiB GDS-only slab on XFS at
`/mnt/graid`, with MPS enabled. vLLM used a 9,216-token batch budget and a
2,176-token long-prefill threshold. Each configuration seeded the same four
prefixes and cleared only vLLM's local prefix cache before replay.

| Measurement | Shared window, CUDA callbacks | Per-rank windows, CUDA callbacks | Per-rank windows, caller-thread reads |
| --- | ---: | ---: | ---: |
| Four warm replays, wall time without tracing | 9.54 s | 4.52 s | 3.89 s |
| Graid VD read throughput over I/O span | 2,802 MiB/s | 6,119 MiB/s | 8,373 MiB/s |
| Mean Graid VD read queue depth | 0.56 | 1.93 | 2.85 |
| Peak Graid VD read queue depth | 11 | 13 | 19 |
| Peak concurrent native `pread` calls | 1 | 1 | 2 |

Both ranks restored 998,784 tokens per prompt in each configuration. Each
traced burst read 28,394,815,488 bytes (26.45 GiB) in 3,696 native reads.
With per-rank windows, the CUDA callback path could overlap staging and
copy work across ranks while its `pread` calls remained serialized. The
caller-thread path recorded 1.20 s of overlap between the ranks' native
reads. Compared with per-rank windows using callbacks, caller-thread reads
raised traced VD throughput by 37% and reduced uninstrumented replay wall
time by 14%.

The I/O span runs from the first slab block request issue to the final
completion. The three configurations used separate replay bursts for wall
time and tracing. The two per-rank traces lacked 22 and 9 block completion
records, respectively. VD counters accounted for all bytes and requests.
Using each direct-read return as the latest possible completion gave the
same peak depths as counting the matched events alone. Cross-node P2P
testing remains deferred.

### Long-context validation with and without CUDA MPS

The comparison used Qwen3.8 Flash Next FP8 at TP=2, a 262,144-token model
limit, a 3,199-token scheduler batch limit, and a 2,048 GiB slab on the same
five-member RAID5 VD. Both runs submitted the same four distinct
256,773-token prompts together and replayed them sequentially after clearing
vLLM's local prefix cache. The MPS run used 106-SM application partitions
on both H100s and an 8-SM partition for the Graid controller on its H100.
MPS uses the H100-only server at `/tmp/nvidia-mps/vllm`. Qwen and LMCache
select both devices by UUID and bind the pipe and matching
`CUDA_MPS_SM_PARTITION` values into their containers.

| Measurement | No MPS | H100-only MPS |
| --- | ---: | ---: |
| Four cold prompts, wall time | 192.20 s | 91.84 s |
| Aggregate input throughput | 5,344 tokens/s | 11,184 tokens/s |
| Graid writes over I/O span | 520 MiB/s | 1,093 MiB/s |
| Graid writes while I/O was outstanding | 2,081 MiB/s | 1,714 MiB/s |
| Graid write QD, peak / mean over I/O span | 64 / 3.98 | 62 / 7.23 |
| Graid replay reads over I/O span | 5,027 MiB/s | 6,288 MiB/s |
| Graid replay read QD, peak / mean over I/O span | 13 / 1.07 | 13 / 1.38 |
| Median restore time, TP0 / TP1 | 1.411 / 1.440 s | 1.114 / 1.118 s |

I/O spans run from the first issue to the last completion of the traced slab
requests. The replay read rate uses the sum of the four read spans. Both
ranks restored 254,400 tokens on each replay. Each run recorded 27.25 GiB
of slab reads, zero local prefix hits, zero allocation warnings, zero
evictions, and zero scheduler preemptions. These are single-burst results for
the two deployed configurations. vLLM ran mostly one full-length request
at a time in both runs.

The separate no-MPS capacity test stored two 256,794-token prompts and
reached 48.58 GiB of slab usage with zero allocation warnings or evictions.
Both ranks restored 254,400 tokens from the first prompt. A temporary trial
of `--long-prefill-token-threshold 799` put four prompts in 121 of 1,088
prefill steps with the 3,199-token budget. It recorded three preemptions and
completed the burst in 216.89 s. Both ranks restored KV on all four replays.
The deployed launcher kept the original scheduler settings after this trial.

The hardware results qualify the five-member RAID5 path at TP=1 and TP=2
for both GDS-only and RAM+GDS. Live qualification of strict producer-only
RAID6, failure injection with outstanding DMA, and TP=4 or TP=8 remains
open. The gpuraid design records its separate degraded-array tests and
driver recovery requirements.
