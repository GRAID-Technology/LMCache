# Shared MP GPU workspace for GDS

Use `--gds-l1-workspace-size-gb 4 --gds-l1-lookup-prefetch` alongside
`--gds-l1-path`. The first option bounds the aggregate GPU workspace on each
device, including foreground reservations. The second starts eligible, pinned
full-object reads at LOOKUP. Omitting both preserves existing deployments.
A configured workspace without prefetch provides a foreground-only control.

MP owns registered buffers and streams. Each cache context has guaranteed
foreground capacity for pressure and partial chunks. STORE, unprepared RETRIEVE
and LOOKUP borrow aligned regions of the remaining device budget. A successful
LOOKUP claim passes the actual read destination to scatter. Cancellation waits
for DMA, and a claimed region stays leased through the last scatter. A failed
receipt prevents successful publication. Use the existing GDSContext operations
on each lane's registration stream. Backends control physical IO and ordering.

## Ownership and ordering

The process supports one GDS slab. CUDA cache contexts attach to a shared
device pool, with one foreground chunk reserved per context. A sub-chunk
sliding window reserves two slots for the additional lead block. Partial
chunks stay on the registered foreground path. The existing host and other
accelerator paths are unchanged when the options are omitted.

| Operation | Producer | Dependency before reuse |
| --- | --- | --- |
| STORE | Consumer stream gathers into a borrowed range. The IO stream waits for gather. | Consumer waits for the write event. MP validates the receipt before publication. |
| LOOKUP | MP retains each allocation with an IO pin and submits a read on a lane stream. | Cancellation waits for the read event. Claim hands the same view to RETRIEVE. |
| RETRIEVE | Consumer waits for prepared reads. Missing objects use foreground batches. | Recycling requires the consumer event after scatter. MP validates read results before reporting success. |

The existing preparation service resolves generation, client and rank. An
unknown or ambiguous GPU placement skips preparation. It also owns cancellation,
expiry and the terminal pin release. The shared pool outlives individual
preparation targets. Closing the last cache context drains pending fences
before deregistering each lane on its original stream. Uncertain dependencies
retain ownership and prevent a successful final close.

## Resource admission

Allocate lanes on demand. Each lane owns one CUDA allocation and stream.
The initial lane size is one eighth of the configured budget, clamped to
16–512 MiB, adjusted for larger objects and remaining capacity. Spread active
objects across up to four lanes before packing free ranges. Add lanes when
no existing extent fits. Round reservations to 4 KiB and keep the exact
logical object length for storage and scatter. The existing GDS context
splits submissions at registration boundaries.

A rejected optional registration with EAGAIN or CUDA allocation exhaustion
stops further growth for this pool's lifetime. A failed registration can leave
a backend holding the attempted buffer until session teardown. Repeated retries
could consume the entire GPU. The foreground reservation allows remaining
objects to transfer in batches. A workspace budget is an upper bound. Mapping
slots, fragmentation, CUDA memory and backend scratch determine useful capacity.

## Request admission and oversized hits

The first status poll consumes the storage hit once. MP retains its generation,
deadline, owners and hit length while admission is pending. Reserve the request's
eligible full objects across all participating shared pools before pinning or
submitting any of them. Temporary pressure releases unused reservations and
returns pending. A later status poll retries the same generation. Cancellation
discards pending admission, and an expired pending hit reports zero.

If an individual device's aligned working set exceeds its usable budget, MP
warns the operator to increase `--gds-l1-workspace-size-gb`. LOOKUP prepares
the prefix that fits, possibly zero. RETRIEVE scatters those views and streams
missing objects through the existing foreground batch loop. Reserved foreground
slots guarantee progress even if other clients hold all shared lanes. Idle
fragmentation or a persistent registration limit can also force this path.
The hit length stays intact. Claimed regions retire after the final scatter
fence for the request.

During synchronous submission of an exclusive read, MP identifies the exact
destination interval and issuing stream on the current host thread.
All other transfers retain ordinary ordering. The common GDS contract and
legacy pool remain unchanged.
