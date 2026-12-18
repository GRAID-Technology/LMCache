# Bounded RAM-to-GDS migration copy

`GDSMigrationCopyProvider` implements the storage controller's
`MigrationCopyProvider` protocol. It copies bytes only; selecting victims,
reserving source/destination allocation pins, publishing GDS residency, and
retiring RAM belong to the demotion controller.

```text
read-pinned RAM allocation
    -> bounded GPU staging on a dedicated background stream
    -> common GDSContext WRITE submission
    -> event on that same stream
    -> terminal event + validated byte-count receipt
    -> controller may publish GDS and retire its RAM reservation
```

The provider owns one 16 MiB byte allocation. Its registered view starts at a
4 KiB-aligned GPU address. Once the slab is open, the provider rounds the
remaining capacity down to a multiple of `lcm(4096, context.object_alignment)`.
This quantum applies to slab offsets and staging lengths relative to the GPU
base. For a 20 KiB RAID5 stripe the registered capacity is 16,380 KiB.
Each full chunk ends on a stripe boundary. Only the final chunk may need
backend padding within the destination's reserved extent.
Larger objects use successive chunks without allocating a full-object GPU copy.
Each chunk's receipt is validated before staging is reused.

The platform creates the stream on an explicit device. Production startup uses
accelerator index zero. CUDA-style priority zero is the lowest supported stream
priority; foreground streams already at that priority are unchanged. This is
best-effort background priority, not a guarantee of preemption below all demand
work. One provider operation is serialized at a time.

GDS buffer and stream registration happen lazily, inside the dedicated stream
context, after StorageManager has opened the owning slab. All backends use the
same `GDSContext.transfer_async` and receipt contract; the provider does not open
files, issue backend-specific I/O, or expose native driver handles. RAM slice
copies preserve the lazy allocator's byte and pin-region offsets.

Logical lengths must be multiples of 4096 bytes. Destination slab offsets
must be multiples of the full staging quantum.
Unaligned objects are rejected before physical work. Padding only migration
writes would be unsafe: existing demand reads still transfer the original
logical length, which an aligned backend can reject. Rejection keeps the RAM
copy and permits destination staging rollback; it does not claim arbitrary-size
GDS serving support.

`copy(source, destination)` returns only after every chunk's event is complete
and its native receipt validates the expected byte count. Negative or short
completed receipts raise `OSError`, allowing safe rollback. There is no
whole-device synchronization. The operation has a 30-second deadline: expiry
between completed chunks is a quiescent failure; expiry with work outstanding,
submission errors, and event-query failures raise
`MigrationCopyUncertainError`. The provider then retains staging, both object
references, and available receipts/events, and refuses further copies or close.
The controller must retain its allocation pins and require recovery rather than
free or publish uncertain data.

`close()` serializes with the copying worker. Successful close deregisters its
own staging view on the same stream before releasing the GPU allocation.
`report_status()` uses a separate short state lock, so it does not wait for GPU
work; it reports capacity, allocated bytes, active copy, validated bytes, and
quarantine reason.

MP startup creates the provider only for enabled demotion and passes it into
StorageManager. An ExitStack closes an unadopted provider if manager startup
fails. After adoption, StorageManager shuts down the worker and provider before
closing L1 managers.

## Opt-in Graid readback

On a 5+1 Graid RAID5 XFS volume with 4 KiB strips, select the controller GPU
and set `GRAID_DEMOTION_TEST_DIR` to a writable directory on that volume.
With CUDA, the LMCache extensions and the matching Graid library installed,
run the test from the repository root.

```bash
GRAID_DEMOTION_TEST_DIR=/mnt/graid python -m pytest -q \
  tests/v1/distributed/test_ram_gds_demotion_hardware.py::test_graid_demotion_across_stripe_boundary
```

The test creates a private 64 MiB slab, forces a 24 MiB RAM object through
demotion, checks that RAM residency ends and verifies the restored bytes.
It removes the directory on success and leaves it for inspection on failure.
