# Graid with standard MP staging

Use the original GPUCacheContext staging tensor and the ordinary asynchronous
GDSHandle contract. The backend hook get_object_alignment() returns
a positive byte quantum after slab open. The default of one preserves the
configured alignment. The slab allocator uses the least common multiple of
the configured alignment and this quantum. Charge and free the rounded size
while reporting the original payload length.

## Dedicated raw VD

Use one empty, unmounted, whole Graid RAID5 or RAID6 virtual disk with
4 KiB strips and producer parity enabled. For example, pass
`--gds-l1-backend graid --gds-l1-path /dev/gdg0n1 --l1-size-gb 512 --eviction-policy LRU`.
A tagged GDS manager uses `"size_gb":512`. All data on the selected device
is disposable. The device must be reserved for one MP server, including all
its TP ranks. Keep it unmounted, unpartitioned and separate from member SSDs.

LMCache passes its configured size to the ABI 2 library. The library checks
live geometry, capacity and signatures under an exclusive claim. A busy or
unsupported device, a recognized filesystem or partition table, a probe
error, or a size larger than the device fails startup. The slab starts at
VD offset zero and uses complete data stripes within the configured size.
No file is created and no formatting, preallocation or initial fill occurs.
Restart empties the index and written-range map. Restrict device access
because old bytes remain on storage.

## One alignment for three boundaries

The backend reports the data stripe width after slab open. GDSContext caches
it and rejects a nonpositive value or a page-compatible quantum over 16 MiB.
The allocator reserves whole stripes on disk. The CUDA staging tensor rounds
each object group's stride up to the common alignment of the active slabs.
Kernel views, transfer lengths and bytes per token still count only KV data.
Alignment is relative to the allocation base. The GPU address itself need only
meet the device page alignment.

Registration and deregistration use the same stride, the largest multiple
of both 4 KiB and the backend alignment that fits within 16 MiB. For RAID5
with five data members and 4 KiB strips, a 24.5 MiB object occupies 25,100 KiB.
The registration stride is 16,380 KiB.

| Object | Staging start (KiB) | Logical segments (KiB) | Final padding (KiB) |
| --- | ---: | --- | ---: |
| A | 0 | 16,380 + 8,708 | 12 |
| B | 25,100 | 7,660 + 16,380 + 1,048 | 12 |

STORE gathers the logical bytes into the original staging tensor.
The producer GPU packs data and computes P or P/Q in native scratch.
Only the final segment may end mid-stripe. Its unused bytes are zeroed
before parity. Every physical stripe is written once without a preservation
read. A mid-stripe start fails admission. Separate streams can prepare
disjoint segments independently. The caller's CUDA stream still orders
successive transfers, and DMA leases last through storage completion.

RETRIEVE starts at transfer time. Ready aligned reads use direct DMA into
the staging tensor. Reads with pending CUDA input can use native read scratch.
The native library handles byte tails and degraded peer staging.
CUDA stream fences protect staging reuse and native leases cover SSD completion.

## Completion and teardown

Direct callers of `GDSContext.transfer_async()` can check each segment's
byte count by calling `validate()` on the receipt after stream completion.
The MP transfer path collects the receipts from full and unfull chunks.
After enqueuing the entire request, MP waits once on its transfer completion
event and checks every segment before returning success. A short or failed
write aborts the reserved objects. A short or failed read returns failure and
releases the read locks after the queued work drains. Native I/O can overlap
within the request. Host-memory requests keep their existing completion path.

After callers stop submitting work, `GDSContext.close()` drains the GPU,
then releases regions, streams, the slab and finally the driver. A failed
release propagates to the caller. The owner retains the remaining resources
and blocks a replacement slab until close succeeds on retry. This also
applies if setup fails and its rollback cannot finish.

## Private scratch for overlapping reads

Pair the LMCache adapter with the ABI 2 library build that implements
per-read CUDA fences. LMCache registers every CUDA stream through
`graid_l1_stream_register`. The library records an event after the CUDA work
queued before each read. A ready event permits aligned controller-local reads
to DMA directly into the registered destination. While the event is pending,
the library can send the SSD read to a private GPU slot. Address order does not
establish CUDA ordering, so this also handles an intervening kernel that
writes to a later read's destination.

A copy into the caller's buffer waits for both the per-read CUDA input
event and the storage completion signal. The caller stream waits for the
copy before consuming the data. The library retains the scratch slot and
the registered destination through GPU retirement and quarantines them
when completion is uncertain. Conflicting reads and writes retain their
existing lease checks.

The native library defaults to **2 GiB of GPU read scratch per slab**.
It allocates up to eight 256 MiB banks on the controller GPU on first use
and holds them until slab close. This budget is separate from LMCache's
staging tensor and the VD capacity set by `--l1-size-gb`.

Set `GRAID_GDS_READ_SCRATCH_MIB` in the MP server environment before startup
to a nonnegative multiple of 256. Use `1024` to limit scratch to 1 GiB or
`0` to disable it. When no slot is available, direct DMA waits for the
read's own CUDA input event. Peer reads retain their existing DMA and
degraded reconstruction routes.

In a 24-client EvalScope replay on one H100, peak demand reached 169
8 MiB slots. Raising the budget from 1 GiB (128 slots) to 2 GiB (256 slots)
reduced mean time to first token from 1,279.60 to 645.58 ms. Both runs
restored all 384 requests. Peak GPU use rose from 73.08 to 74.09 GiB.
Size the pool for the available GPU memory and expected read concurrency.
