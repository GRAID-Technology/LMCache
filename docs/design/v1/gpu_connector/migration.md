# Bounded RAM-to-GDS migration copy

`HostGDSMigrationCopyProvider` writes aligned RAM directly to Graid. The MP
server selects it automatically whenever Graid demotion is enabled. Other
GDS backends use the CUDA-staged `GDSMigrationCopyProvider` described below.
Both implement the storage controller's `MigrationCopyProvider` protocol.
The providers copy bytes only. Selecting victims,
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

The provider requests up to 16 MiB of GPU data staging. Its registered view
starts at a 4 KiB-aligned address and uses the actual aligned capacity the
backend returns. Larger objects use successive chunks
without allocating a full-object GPU copy. Each chunk's receipt is validated
before staging is reused.

The platform creates the stream on an explicit device. Production startup
defaults to accelerator index zero. `demotion_cuda_device` selects a different
visible CUDA device. CUDA-style priority zero is the lowest supported stream
priority. Foreground streams already at that priority are unchanged. This is
best-effort background priority, not a guarantee of preemption below all demand
work. One provider operation is serialized at a time.

GDS buffer and stream registration happen lazily, inside the dedicated stream
context, after StorageManager has opened the owning slab. All backends use the
same `GDSContext.transfer_async` and receipt contract; the provider does not open
files, issue backend-specific I/O, or expose native driver handles. RAM slice
copies preserve the lazy allocator's byte and pin-region offsets.

Logical lengths and destination slab offsets must be multiples of 4096 bytes.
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
work. It reports data staging capacity and allocated bytes, active copy,
validated bytes, and quarantine reason.

MP startup creates the provider only for enabled demotion and passes it into
StorageManager. An ExitStack closes an unadopted provider if manager startup
fails. After adoption, StorageManager shuts down the worker and provider before
closing L1 managers.

The [Graid demotion design](gds_backends/graid.md#ram-to-gds-demotion)
covers host-direct configuration and two-H100 validation.
