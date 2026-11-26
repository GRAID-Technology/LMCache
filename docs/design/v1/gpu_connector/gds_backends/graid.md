# Graid AE filesystem GDS backend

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

Use the Graid `v2.1.0-AE` driver and its NVIDIA pinning provider to make
LMCache-owned GPU buffers available to XFS direct I/O. Healthy RAID5 reads
must use member-SSD DMA into the registered GPU region. The native interface
owns buffer registration, I/O submission, completion, and teardown. It must
keep GPU mappings and the slab file alive through terminal completion.

Use 4 KiB-aligned file offsets, buffer offsets, and lengths. A complete read
returns the requested byte count after the bytes are visible to CUDA. Validate
the full count before scattering into KV pages. A short or failed read
invalidates the scratch destination. The MP server reports a failed restore
so the engine can recompute the affected KV. The NVMe transfer engine submits
a batch, synchronizes the issuing stream once for opted-in reads, and checks
their receipts before returning to the scatter caller. Graid opts in through
`GDSBackend.requires_read_validation`; other backends retain stream ordering
and their existing terminal validation.

Write from the registered GPU region after its CUDA producer completes.
For both full- and partial-stripe RAID5 writes, the new data remains in
LMCache's CUDA staging allocation through parity calculation and member SSD
completion. Graid owns GPU scratch for parity and any old data required by a
partial-stripe update. Keep the external mapping and its references alive
through terminal completion, including abort and client exit. The RAM
demotion worker keeps the original RAM entry until a complete write is
validated and the GDS entry is published.

## Qualification

Use `/mnt/graid` on the authorized AE test node. Verify the backing-device
check through a second mount path and a subdirectory. Record NVMe command
addresses inside the registered GPU window and verify byte equality in CUDA.
Exercise short reads, I/O errors, concurrency, and shutdown with work
outstanding before the backend is enabled for use. Cross-node P2P testing
is deferred.

## AE read checkpoint

On the RTX A1000 test node, a paired AE server, core, and kernel build from
`bbf87c5fb` read 4 KiB and 2 MiB from XFS on `/dev/gdg0n1`. The probe
used a window of the real LMCache CUDA cache context's transfer allocation.
The data matched on CUDA. The 4 KiB SRAID request issued a member SSD read
with PRP1 equal to the start of the registered GPU BAR window. Phoenix was
unloaded during the test.

The direct read path uses SRAID. Native GDS writes bypass SRAID and its
CPU parity path.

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

The AE native library queries the driver's capability bits before opening a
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
exporter exit and exporter SIGKILL. The AE kernel accepted a BAR pin while
the exporter was alive. The lifetime probe releases that pin before exit
and therefore qualifies the CUDA allocation reference only.

On this node, CUDA returned `CUDA_ERROR_NOT_SUPPORTED` for both
`SYNC_MEMOPS` on the VMM allocation and explicit PCIe BAR1 DMA-BUF export.
The ordinary DMA-BUF mapped the entire 4 MiB for DMA to each of the nine
RAID5 members with both static and dynamic attachment, before and after
exporter SIGKILL. PD 0 also passed after normal exporter exit. The mapping
probe maps and unmaps on each call. It submits no storage commands.

The AE core now reserves a 4.1875 MiB BAR1 arena on the RTX A1000 for
one native RAID5 write at a time. A dedicated 64 KiB page holds the command
descriptor. The remaining pages hold old data and parity across write stages.
The core restores the ordinary per-command buffers before publishing the
completion. For a native write, the core translates payload PRPs through the
command's imported LMCache address range, and the SSDs use the corresponding
member DMA addresses.

The kernel lease retains static DMA-BUF attachments to all participating
members. It verifies that each mapping covers the full pinned range at the
addresses used by the command. It unmaps the attachments after the last
reference drops, in process context. In the paired AE hardware probe, the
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
and request tag. It publishes the BAR command descriptor before ringing the
submission doorbell. The core checks the command identity and selects its
dedicated GPU scratch. A successful native completion releases the request
reference. Cancellation before publication releases its reservation. An
aborted, failed or uncertain in-flight request quarantines the lease and
blocks further native writes on that controller. Driver teardown retains the
physical pin and DMA attachments in this case. Recovery from quarantine
requires a node restart because this version has no proven DMA shutdown
signal to reclaim them earlier.

The issuing stream queues a system-scope CUDA fence before its host callback
starts direct I/O. On the RTX A1000, three distinct GPU-produced patterns
each at 4 KiB and 512 KiB matched both file readback and native GPU readback.
The trace recorded lease publication and retirement for every write before the
callback returned. LMCache also demoted and read back an aligned 24 MiB
object and preserved the RAM entry on an unaligned request. The abort and
failed-reset ownership rules were tested in software. Hardware fault injection
and per-member write-command traces were deferred.

## Single-member degraded RAID5

The `v2.1.0-AE` kernel and GPU core admit native I/O to a stable RAID5 group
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
