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
destination interval and issuing stream on the current host thread. Graid can
use its optional `graid_l1_read_leased_async` entry point for covered segments.
All other transfers retain ordinary ordering. The common GDS contract and
legacy pool remain unchanged.

## Request admission qualification on one H100

The 2026-12-15 C4 replay used a 4 GiB budget per backend, one controller H100
with MPS, a five-member RAID5, 588 MiB per request and 32 measured requests
after one warmup wave. STORE seeded the slab serially. The disk-only control
used direct IO with empty L1 before replay. Each case read 18,816 MiB from
the VD and verified every GPU view. Rates cover the measured concurrent waves.

| Backend | LOOKUP ms | RETRIEVE ms | Combined ms | GiB/s | Mean VD depth |
|---|---:|---:|---:|---:|---:|
| Graid before leased reads | 50.22 | 156.99 | 207.60 | 10.59 | 7.72 |
| Graid leased reads | 48.84 | 100.77 | 149.90 | 15.12 | 365.48 |
| fs_native | 59.15 | 57.22 | 116.84 | 15.31 | 170.55 |

Both native cases prepared 88/88 objects per wave. The new run recorded
12,142 SRAID and 4,482 GPU queue reads. The fs_native control was repeated
because the first attempt included 480 KiB of VD writes during replay.
With 1 GiB configured and 392 MiB reserved, 588 MiB requests retried until
admitted. Four 759.5 MiB requests exceeded the 632 MiB shared capacity.
Across each such wave MP prepared 22/116 objects and streamed the remaining
94 with full hits and exact readback. Evidence is under
`/root/mp-gds-fJmCZJ/admit-fJmCZJ` on 172.17.2.24.

## Earlier one-H100 qualification, 2026-12-15

The LMCache MP server benchmark used the controller H100 under MPS on
172.17.2.24 and the existing five-member RAID5 at `/mnt/graid`. Qwen stayed
stopped. The native run used a 96 GiB slab with a 4 GiB shared workspace.
The control used a 4 GiB host tier, fs_native with direct IO and both
`skip_l1` policies. The client waited for an empty RAM tier and drained
filesystem store queues before each replay.

Every case used one warmup wave and 32 measured requests. The 150 MiB case
used four 3,200-token chunks. The Qwen3.8-27B synthetic workload used 21
784-token chunks with recurrent state retained at the last checkpoint. Each
request restored 21 × 24.5 MiB plus one 73.5 MiB object. Each wave verified
every restored byte against the saved input after clearing destination views.
VD read bytes equalled the logical payload for every measured wave.

### Reads after serialized population

The client timed LOOKUP through RETRIEVE completion, including the handoff.
Throughput divides total logical bytes by the sum of individual wave durations.
Average VD queue depth uses the change in weighted IO milliseconds over the
sampled phase. These are MP benchmark measurements, independent of inference.

| MiB | Concurrency | Backend | Mean LOOKUP ms | Mean RETRIEVE ms | Combined ms | GiB/s | Mean VD QD |
|---:|---:|---|---:|---:|---:|---:|---:|
| 150 | 1 | Graid | 5.23 | 13.18 | 18.74 | 7.82 | 6.46 |
| 150 | 1 | fs_native | 12.59 | 7.56 | 20.48 | 7.15 | 4.28 |
| 150 | 4 | Graid | 16.80 | 37.31 | 54.65 | 9.92 | 7.37 |
| 150 | 4 | fs_native | 22.46 | 15.73 | 38.61 | 12.33 | 10.28 |
| 588 | 1 | Graid | 12.90 | 49.62 | 62.93 | 9.13 | 6.02 |
| 588 | 1 | fs_native | 19.65 | 23.31 | 43.15 | 13.31 | 65.90 |
| 588 | 4 | Graid | 48.83 | 183.34 | 232.76 | 9.53 | 6.44 |
| 588 | 4 | fs_native | 56.83 | 51.11 | 108.44 | 16.20 | 207.14 |

With the shared workspace enabled and LOOKUP prefetch disabled, mean C4
combined latency was 52.24 ms at 150 MiB and 234.40 ms at 588 MiB. The
corresponding RETRIEVE times were 44.14 and 218.68 ms. Prefetch shifted
work into LOOKUP with little overall latency improvement in these runs.
Each condition was measured once.

In the 588 MiB C4 run, additional registrations returned EAGAIN at 2,440 MiB
of registered workspace. Four 98 MiB foreground reservations left 2,048 MiB
in four 512 MiB lanes. Each wave required 2,352 MiB. LOOKUP prepared 72 of
88 objects. The other 16 remained retained hits and were read during RETRIEVE,
which waited for completion before reporting success. There were 576 claimed
objects and 128 foreground reads over eight measured waves. The Graid VD
counters attributed all 16,672 measured reads to SRAID. The fs_native run
reported 13,843 SRAID and 5,009 GPU queue reads. The benchmark checked GPU
views and readback but did not trace per-member DMA.

### STORE and readback

C1 uses the population phase above. Separate C4 runs launched all four
STORE requests together. Latency measures the client call through its
acknowledgement. Write throughput includes the wait for fs_native to drain
its queue and release transient RAM, including status polling. GDS writes
finish before successful acknowledgement. Neither measurement proves
power-loss durability.

| MiB | Concurrency | Backend | Mean STORE ack ms | GiB/s through drain | Mean VD QD |
|---:|---:|---|---:|---:|---:|
| 150 | 1 | Graid | 27.59 | 5.31 | 2.95 |
| 150 | 1 | fs_native | 27.69 | 5.03 | 3.49 |
| 150 | 4 | Graid | 66.23 | 8.44 | 10.92 |
| 150 | 4 | fs_native | 22.93 | 9.98 | 16.50 |
| 588 | 1 | Graid | 128.34 | 4.47 | 2.20 |
| 588 | 1 | fs_native | 70.45 | 8.05 | 105.97 |
| 588 | 4 | Graid | 478.43 | 4.72 | 5.38 |
| 588 | 4 | fs_native | 76.90 | 11.81 | 285.70 |

Replay following concurrent population also passed byte comparison. For
150 MiB and 588 MiB respectively, C4 mean combined times were 54.54 and
263.34 ms for Graid, 41.25 and 116.95 ms for fs_native. Populate order
and run-to-run variation should be controlled in future comparisons.

The benchmark used the MP server bench client and custom synthetic layouts.
Raw per-wave files, command lines, MPS samples and logs are in
`/root/mp-gds-fJmCZJ` on the test node. Case prefixes `n`, `off` and `fs`
select shared GDS with prefetch, without prefetch and disk-only fs_native.
The `W` cases use concurrent population. Initial pilots are excluded.
