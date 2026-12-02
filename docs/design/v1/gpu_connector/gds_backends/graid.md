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

The MP adapter requires ABI 1 of `libgraid_gds.so` and both the native
read and write capability bits. A read-only driver checkpoint cannot start
an LMCache server with this backend.

## I/O contract

The implementation pairs LMCache MP with Graid SIO 2.1.0 on Linux. The
validated integration used LMCache `912dee56d` and container Graid GDS
library `31598711b`. The gpuraid branch `v2.1.0-AE-lmcache-gds` documents
the driver and CUDA core in `docs/lmcache-gds-design.md`.

| Operation | LMCache responsibility | Graid responsibility |
| --- | --- | --- |
| GPU store to GDS | Reserve an unpublished XFS slab range. Pack KV on the owning rank GPU. In producer-only mode, pad the range to complete stripes and provide the P or P/Q sidecar. | Validate the mapped range, select an eligible queue, retain DMA leases, and submit member writes and any journal I/O. |
| GDS restore | Read through the controller-local GPU staging window, validate every receipt, then copy and scatter the logical bytes to the owning rank's KV pages. | Build member PRPs for direct SSD DMA to the registered read window. Reconstruct missing data on the Graid GPU when the RAID group is degraded. |
| RAM-to-GDS demotion | Keep the RAM object readable until the full write succeeds and the GDS object is published. Select CUDA-staged or aligned host-direct writes. | Apply the appropriate parity, journaling, and member submission path for the source and live RAID state. |

GDS-only mode uses the slab as its L1 tier. In the tagged hierarchy, RAM is
the first local tier and GDS serves capacity spills and demoted objects. See
the [RAM/GDS placement and demotion design](../../distributed/ram-gds-p2p-hierarchy.md)
for ownership and lookup ordering.

The native interface owns registration, I/O submission, completion, and
teardown. It keeps GPU mappings and the slab file alive through terminal
completion. Eligible healthy RAID5 reads use member SSD DMA directly into
the controller-local registered GPU window.

Use 4 KiB-aligned file offsets, buffer offsets, and lengths. A complete read
returns the requested byte count after the bytes are visible to CUDA. Validate
the full count before scattering into KV pages. A short or failed read
invalidates the scratch destination. The MP server reports a failed restore
so the engine can recompute the affected KV. The NVMe transfer engine submits
a batch, synchronizes the issuing stream once for opted-in reads, and checks
their receipts before returning to the scatter caller. Graid opts in through
`GDSBackend.requires_read_validation`; other backends retain stream ordering
and their existing terminal validation.

For GPU-originated writes, the new data stays in LMCache's registered staging
allocation through parity calculation and member SSD completion. The
controller path uses Graid scratch for parity and old inputs. The strict
producer-only path supplies parity from the rank GPU and requires complete
stripe coverage. Both paths retain the mapping through completion, abort,
and client exit. The [Graid adapter](../../../../../lmcache/v1/gpu_connector/gds_backends/graid.py)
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
The padded native pin is at most 32 MiB. Logical tensors retain their
requested byte length. The common context transfers slices of at most 16 MiB.

After stream completion, unregister every logical slice, then call
`graid_gds_release_buffer` before dropping the tensor view. Failed native
release retains ownership for retry. Migration constructs before the slab
exists and replaces its initial staging through the owning context before first
registration. Demand CUDA staging and hardware readback use the same allocation
contract.

## Native library checkpoint

The SIO native library queries the driver's capability bits before opening a
GDS context. It checks the XFS file descriptor and resolves its actual block
device through sysfs. A prepared CUDA allocation can contain multiple
registered logical regions. The current pin limit is 32 MiB, which allows
up to 30 MiB of logical staging plus the 2 MiB alignment window.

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

## Single-member degraded RAID5

The SIO 2.1.0 driver and GPU core admit native I/O to a stable RAID5 group
with exactly one unavailable member. The core advertises the degraded-read
capability when it registers its command mailbox. Healthy reads still use
SRAID. Degraded reads go through the GPU queue so surviving SSD reads can
supply Graid's reconstruction, which writes the missing blocks directly into
the LMCache CUDA staging allocation.

Degraded writes read new data from the LMCache allocation and use Graid GPU
scratch for old data and parity. The RAID5 journal resolves new-data addresses
through the request's CUDA mapping. Journal-data completion precedes the
metadata and final data commits. The driver retains the DMA lease through
terminal completion.

During rebuild or topology transitions, native requests fail closed. A
registration can survive the loss of a member if all surviving peers still
match the original DMA attachments. Releasing and re-registering the staging
allocation is required when the active group gains a peer absent from its
DMA attachments.

## Producer parity for MP demotion

LMCache MP defaults to `graid_gds_write_async`. The demotion worker can opt
into producer-side P for RAID5 and P/Q for RAID6.
Start with three-member RAID5 and five-member RAID6 with 4 KiB strips on a
whole Graid VD. Graid continues to own stripe locks, partial-stripe parity,
member submission, journaling, and completion.

### Configuration and tests

The `--local-hierarchy` JSON accepts two producer settings.

| Field | Default | Behavior |
| --- | --- | --- |
| `graid_producer_parity` | `"off"` | `"raid5"` selects `graid_gds_write_parity_async`. `"raid6"` selects `graid_gds_write_pq_async`. The explicit profile selects one API for the slab. Graid validates live eligibility. |
| `demotion_cuda_device` | `0` | Selects the visible CUDA device index for the demotion stream and staging. The foreground transfer device still comes from the CUDA cache context. |

Reject parity configuration unless demotion is enabled and the tagged GDS
manager selects `graid`. Validate the CUDA index at startup. An explicitly
selected parity mode requires its optional ABI symbol and advertised capability.
Report missing prerequisites at startup. The `off` mode continues to accept
existing ABI-1 libraries with the standard read and write symbols. Start
the Graid core with `GRAID_GDS_EXPERIMENTAL_PEER_WRITE=1` and
`GRAID_GDS_EXPERIMENTAL_FULL_STRIPE_PARITY=1`. Record the devices by PCI
address or UUID because CUDA ordinals depend on process visibility.

For example, when the MP process sees the Graid H100 as `cuda:0` and the
producer H100 as `cuda:1`, use a GDS manager tagged `gds` with
`"backend":"graid"` and the following hierarchy settings for RAID5.

```json
{
  "ram_tag": "ram",
  "gds_tag": "gds",
  "p2p_receive_reserve_gb": 0,
  "demotion": true,
  "graid_producer_parity": "raid5",
  "demotion_cuda_device": 1
}
```

The focused tests cover configuration, native arguments, allocation ownership,
unsupported extents, and failed or uncertain completion. Software tests use a
fake ABI. Opt-in hardware tests use a supplied XFS directory and verify
placement and exact restore under RAM pressure. The compatibility cases cover
ABI-1 libraries, missing optional capabilities, and a failed final receipt in
a multi-chunk write.

### Native ABI and parity staging

Keep the optional bindings and per-window metadata in the Graid adapter.
Pass a migration staging request through `GDSContext` so the migration
provider can keep using its existing transfer and receipt interface. Associate
the parity mode and sidecar range only with registered demotion staging.
Demand restores, foreground spills, and other GDS backends retain their
existing paths.

Allocate one shareable VMM window on the demotion CUDA device. Register the
data region and reserve a disjoint 4 KiB-aligned sidecar in that same prepared
window. A 16 MiB data region with 8 MiB of sidecar covers RAID5. For RAID6,
start with 14 MiB of data and 14 MiB of sidecar, which covers up to two parity
pages per two data pages. Both layouts fit the 30 MiB usable window after
allowing for 2 MiB of native pin padding. Keep the whole window owned until
all registered data regions and pending operations have retired.

Use the registered data base and data-relative offset for the payload and the
prepared-window-relative offset for the sidecar. Bound every copy to the
registered data size. Large objects still migrate in successive chunks, and
only the payload bytes occupy the XFS slab.

### Ordering, fallback, and publication

Queue RAM-to-GPU copy, the native parity call, and a completion event on the
demotion stream. The native library runs its CUDA parity kernel, orders the
payload and sidecar before direct I/O, and retains both through completion.
Reuse the window only after the event and receipt validate. Publish GDS
residency after every chunk succeeds, then retire the RAM allocation when its
readers release it.

Let the native library select ordinary Graid parity when a request has no
eligible full stripes or FIEMAP cannot describe the range reliably. A fresh
`posix_fallocate` slab can contain unwritten extents, so its first demotion
can follow this path. Keep lazy slab initialization and qualify offload by
reusing an initialized extent. A short or failed completion keeps the RAM
object. The optional ABI reports both I/O errors and descriptor drain failures
as negative errno values. Treat a negative parity receipt as uncertain even
after the CUDA event completes, and retain the staging window and reservation
pins under the existing quarantine policy. Reissuing an error as a standard
write could replay a request that already reached the device.

Record requested parity bytes separately from actual selected stripes. Use
Graid trace evidence for actual selection, including fallback after XFS or
block-layer splits. A successful call to an optional ABI alone can also mean
that its ordinary-write fallback succeeded.

### Demotion qualification procedure

Use `172.17.2.24`, matching SIO driver/core/library builds, and a private test
directory on whole-VD XFS at `/mnt/graid`. Use the approved three PASCARI
drives for RAID5 and the approved Solidigm drives for RAID6. Verify drive
identities by serial and PCI address before changing the disposable test
array. Protect the filesystem mounted at `/mnt/kvcache`, the A2 serving
vLLM, and the other drives. Record the
initial RAID5 configuration and restore it after the matrix. Expose the two
H100s to the MP test process and confirm the CUDA MPS partitions permit Graid
and LMCache to use their assigned contexts. Qualify RAID5 first, then RAID6.

| Run | Checks |
| --- | --- |
| Baseline | Run the existing Graid pressure and unaligned-object tests with ordinary writes. Use the Graid H100 for both demotion staging and direct restore in this control. |
| Cross-GPU demotion and restore | Keep Graid and the MP restore buffer on one H100 and place demotion staging on the other. Store a patterned 24 MiB object in RAM, demote it under pressure, confirm GDS residency and RAM retirement, then restore through the same live MP configuration and compare every byte. Use a separate controller-local read registration because peer windows are write-only. |
| First write, full stripes, and partial stripes | Exercise fresh slab fallback, then release and reuse an already-written range. Include an aligned 120 KiB case to prove offload and a mixed 2 MiB case to exercise controller parity on partial stripes. Use a 4 KiB lead on RAID5 and an aligned start on the five-drive RAID6 to exercise its 8 KiB tail. Confirm offsets and extent flags with FIEMAP. Record actual route selection for each block request. |
| Stable degraded and journaled I/O | Repeat with one member offline on RAID5 and one and two offline on RAID6. Use `Degrade Only` for the degraded cases and `Always On` for an optimal journaled control. Keep optional SRAID producer writes and the CUDA-staged CPU tail disabled for the initial matrix so partial stripes run on the Graid GPU. |

For traced runs, match data and producer P/Q PRPs to the producer H100 BAR1
window and old-data or controller parity PRPs to Graid scratch. Check the
journal payload, durable metadata, final member writes, and metadata clear
in that order. Verify surviving member data and parity independently at the
traced LBAs. Confirm the RAM copy stays visible until publication, the GDS
restore is exact, all expected leases retire, and no window remains pinned
after test shutdown. Time separate untraced runs with the same GPU placement,
extent, and patterns in ordinary and producer modes. Report demotion
throughput, latency, and the share of full stripes actually offloaded.

### Hardware results on 172.17.2.24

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

Select this policy on an LMCache MP server with a whole-VD RAID5 or RAID6 XFS
slab. The matched Graid driver, core, and native library must expose the slab's
live geometry and strict write support. Enable
`GRAID_GDS_EXPERIMENTAL_FULL_STRIPE_PARITY=1` in the Graid core service. For
ranks on peer GPUs, also enable `GRAID_GDS_EXPERIMENTAL_PEER_WRITE=1` and
make the Graid controller GPU and the selected rank GPUs visible to MP.

The standalone flags below reproduce the cache layout used in the long-context
test. Provide an existing private XFS directory on the validated Graid VD.

```bash
lmcache server --supported-transfer-mode lmcache_driven \
  --chunk-size 1600 --separate-object-groups --eviction-policy LRU \
  --l1-size-gb 2048 --gds-l1-path /mnt/graid/lmcache-slab \
  --gds-l1-backend graid --gds-l1-write-policy producer_only \
  --gds-l1-write-windows-per-rank 32
```

Use tagged tiers for RAM-first placement, with foreground GDS spills and
host-direct RAM demotion.

```bash
lmcache server --eviction-policy LRU \
  --l1-manager '{"type":"DRAM","tag":"ram","size_gb":16}' \
  --l1-manager '{"type":"GDS","tag":"gds","size_gb":32,"path":"/mnt/graid","backend":"graid","foreground_write_policy":"producer_only"}' \
  --local-hierarchy '{"ram_tag":"ram","gds_tag":"gds","p2p_receive_reserve_gb":0,"demotion":true,"demotion_write_path":"host_direct"}'
```

The server discovers the live data width and sizes each allocation in complete
stripes. It aligns the logical range to the physical stripe phase within one
eligible FIEMAP extent. The object keeps its original logical length. The
rank-local staging window zeroes any tail padding before the producer GPU
calculates P or P/Q. Graid validates the geometry generation and each
child command before submitting member writes. The SSDs fetch both data and
parity from that producer window. A rejected or short write leaves the
GDS object unpublished. A controller or DG generation change requires an MP
restart to pick up new geometry.

A native restore reads into a bounded controller-GPU window. After checking
completion, MP copies the logical bytes to the rank's ordinary CUDA
workspace. A peer rank uses a same-node CUDA copy from the controller GPU.
MP holds the shared 16 MiB read window until the copy completes. This routing
supports the local TP=1/2/4/8 design. The hardware results cover TP=1 and
TP=2, with TP=4 and TP=8 hardware qualification remaining open.

MP leases up to the configured number of producer windows per participating
CUDA device. Set `--gds-l1-write-windows-per-rank` or the
tagged GDS field `write_windows_per_rank` to an integer from 1 through 32.
The default is 32. Windows are allocated on demand. Counts above one require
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
the demotion controller publishes the checked GDS extent. The default
`"demotion_write_path":"gpu_staged"` uses the existing CUDA-staged policy.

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
