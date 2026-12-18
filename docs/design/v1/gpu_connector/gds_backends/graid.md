# Graid with standard MP staging

Use the original GPUCacheContext staging tensor and the ordinary asynchronous
GDSHandle contract. The only new backend hook, get_object_alignment(), returns
a positive byte quantum after slab open. The default of one preserves the
configured alignment. The slab allocator uses the least common multiple of
the configured alignment and this quantum. Charge and free the rounded size
while reporting the original payload length.

Graid requires a matching libgraid_gds.so with graid_l1_write_segment_async.
Use a private XFS slab on a producer-enabled RAID5 or RAID6 VD with 4 KiB strips.
Select --gds-l1-backend graid --gds-l1-use-direct-io --gds-l1-path /mnt/graid/lmcache.
No separate workspace option is required.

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
the staging tensor. Reused ranges can use native read scratch. The native
library handles byte tails and degraded peer staging.
CUDA stream fences protect staging reuse and native leases cover SSD completion.

## Migration and teardown

[RAM-to-GDS migration](../migration.md) uses the same stripe quantum as
foreground STORE. It rejects a misaligned slab offset before submitting
any GPU work and reuses one registered view for successive chunks.

After callers stop submitting work, `GDSContext.close()` drains the GPU,
then releases regions, streams, the slab and finally the driver. A failed
release propagates to the caller. The owner retains the remaining resources
and blocks a replacement slab until close succeeds on retry. This also
applies if setup fails and its rollback cannot finish.

## Increasing-address reads for GDS-only staging

The MP L1 factory scopes a dedicated-staging marker to construction of a
single GDS L1. The Graid adapter captures it when constructed and calls
`graid_l1_staging_stream_register` later on the GPU worker. Use a matching
library with that symbol. No CLI flag, profiler, new common backend method
or per-read call is needed. Mixed tiers and standalone clients use
`graid_l1_stream_register`. Peer reads retain their previous ordering.

For controller-local RETRIEVE, the backend compares each destination start
with the previous exclusive end relative to the registered allocation.
Ascending reads can share the first live CUDA input event across region
boundaries and padding gaps. Every read keeps its own completion signal,
destination conflict checks and DMA lease. The native library queues partial
page zeroing before DMA and the bounded copy after its signal at admission,
so a late copy cannot wait behind the next storage dependency.

A scatter consumes only the ranges just staged in ascending order. The
last end bounds them all. Any read that could overwrite one must rewind.
On rewind the new input event covers the preceding scatter, even if an
earlier segment retired before the last segment was submitted. STORE,
explicit transfers, a different submitting thread or allocation, buffer
unregistration and an expired first gate also break the group. This relies
on exclusive use of the staging stream and tensor. A kernel that independently
touches a future destination is invisible to the address check.

## Read scratch for busy staging destinations

Set `GRAID_GDS_READ_SCRATCH_MIB` in the LMCache MP server environment before
starting the process. The native library reads it once at session creation.
The default is **1024 MiB per slab**. Use `256` for a smaller pool or `0` to
disable optional read scratch. The value must be a nonnegative decimal
multiple of 256. Invalid values fail session creation with `EINVAL`.

On the first automatically grouped controller-local read, the library
allocates up to four 256 MiB GPU banks by default. Each full bank holds
32 registered 8 MiB slots. Separate banks leave room for BAR alignment
within the 1 GiB pin limit. The budget covers payload capacity. Registration
and alignment can require additional memory. The slab owns these banks
until teardown, separately from write parity, byte tails and peer staging.

* An aligned read normally uses direct SSD DMA into LMCache's staging tensor.
  If the range has been used before and its group's input event is pending,
  the SSD can read into a private slot while the previous scatter finishes.
* The library clears the slot before DMA for sparse extents. It still checks
  overlapping writes and live destination leases. A GPU copy into LMCache
  waits for both DMA completion and the caller's input event. The slot stays
  leased through the copy. Uncertain DMA completion quarantines the lease.
* If registration runs out of resources, already registered banks remain
  usable. If no slot is available, the read waits for the input event and
  uses direct DMA. Setting the budget to zero uses this ordered path for
  reused aligned destinations. Required tail and peer staging still work.

The pool applies only to automatically grouped GDS-only reads on the
controller GPU. STORE, mixed tiers, peer reads and explicit read groups
keep their existing ordering. No common GDS interface change is required.

## EvalScope and hardware validation

The comparison used Qwen3.8-27B BF16 on one H100 with MPS enabled, MTP
disabled, 48 pinned workers, an 8,192-token batch limit and a 512 GiB
GDS-only XFS slab on six Phison SSDs in RAID5 (5+1). Each configuration
ran the same 64 prompts at concurrency 8 with 15,824 input tokens and
8 output tokens. One cold pass populated the slab. Each of three replays
started with the local prefix cache cleared. Replay figures are arithmetic
means across the three passes.

| Metric | Fixed 16 MiB regions with prefix retention | Aligned, ungrouped |
| --- | ---: | ---: |
| Cold mean TTFT (ms) | 10,132.25 | 10,130.57 |
| Replay mean TTFT (ms) | 1,627.32 | 1,640.78 |
| Replay output tokens/s | 32.19 | 31.94 |
| Replay mean VD queue depth | 1.719 | 1.715 |
| GPU queue fallbacks | 0 | 0 |

Each replay read 70.4375 GiB from the VD. External prefix hit counters
showed 15,680 tokens per request with zero local hits. The MP completion
log printed zero tokens, so the checks used the external hit counters,
request completions and VD reads. Alignment removed duplicate writes at
registration boundaries. Replay TTFT rose 0.83% and read concurrency
remained low.

A separate AIO probe stored and overwrote two 24.5 MiB objects and one
8,906,752-byte object. Each pass issued 62 nonoverlapping full-stripe
writes totaling 60,313,600 bytes and zero reads. All six readbacks matched
the original bytes, including the unaligned tail.

### Default read scratch on the 16K C8 workload

The clean 1 GiB run used the setup above and the same prompt hashes as the
saved shared-workspace runs. It used four banks, default Python GC and
no added GC callbacks, scheduler wrappers, scratch counters or background
samplers. The benchmark used a fixed four-bank build before the runtime
setting was added. The other rows are saved measurements. TTFT percentiles
use all 192 request latencies per row with linear interpolation.

| Implementation | Mean TTFT (ms) | p95 (ms) | p99 (ms) | Output tokens/s |
| --- | ---: | ---: | ---: | ---: |
| Shared 4 GiB workspace | 448.55 | 660.34 | 738.53 | 84.05 |
| Shared 4 GiB workspace with LOOKUP prefetch | 449.87 | 666.07 | 728.68 | 83.95 |
| Original staging with 256 MiB scratch | 468.73 | 623.79 | 815.55 | 80.66 |
| Original staging with 1 GiB scratch, earlier run | 462.04 | 656.00 | 755.38 | 82.27 |
| Original staging with 1 GiB scratch, clean run | 460.86 | 639.56 | 733.78 | 81.90 |

In the earlier instrumented comparison, increasing the pool from 256 MiB
to 1 GiB reduced slot shortages from 20,922 to 3,459 across three replays.
The share of bytes copied through scratch rose from 20.6% to 74.0%.
The mean TTFT improvement was small relative to run-to-run variation.
The shipping path omits these diagnostic counters.

The clean replay means were 472.64, 453.33 and 456.62 ms. Mean TTFT was
2.7% higher than the saved shared workspace without LOOKUP prefetch.
The lower observed p95 and p99 are descriptive given the small sample.
Each pass restored 15,680 tokens per prompt with zero local hits, read
70.4375 GiB from the VD and completed all 64 requests. A separate H100
probe verified 128 registered slots and exact readback after overwrites
and 144 restores. The clean run logged a ZeroMQ reply failure during
shutdown after successful KV unregistration.

### How fs_native L1 capacity affects 16K C8 replays

The capacity sweep used the same Qwen3.8-27B BF16 prompts, H100, MPS and
six-SSD RAID5 setup described above. Each size started with an empty
`fs_native` directory on XFS. Direct I/O and both `--l2-store-policy skip_l1`
and `--l2-prefetch-policy skip_l1` kept RAM transient. The native row comes
from the preceding matched run with the configurable 1 GiB default and
48 pinned workers. That budget covers optional GPU read scratch in addition
to ordinary GPU staging. The other rows vary host RAM available to L1.

| Backend and budget | Cold mean TTFT (ms) | Replay mean TTFT (ms) | Replay p95 (ms) | Restored requests | Mean VD GiB read per replay | Mean VD depth | Output tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fs_native`, 1 GiB RAM | 10,085.57 | 10,024.39 | 12,557.01 | 0/192 (0%) | 0.00 | 0.00 | 3.66 |
| `fs_native`, 4 GiB RAM | 10,057.62 | 4,959.95 | 7,894.25 | 121/192 (63.0%) | 44.39 | 2.14 | 9.16 |
| `fs_native`, 12 GiB RAM | 10,092.74 | 495.25 | 639.12 | 192/192 (100%) | 70.44 | 31.53 | 78.88 |
| Native GDS, 1 GiB GPU scratch | 10,125.33 | 471.14 | 628.46 | 192/192 (100%) | 70.44 | 16.89 | 81.86 |

Each row covers one cold pass and three replays of 64 prompts. All requests
succeeded with zero vLLM local prefix hits. A restore supplied all 15,680
eligible tokens out of 15,824, verified with external hit counters and VD
reads. Replay p95 pools 192 TTFT samples. Depth averages weighted VD I/O
time divided by wall time through drain for each replay. Output rates
average the three EvalScope replay rates.

Each cached prefix required 1,127 MiB, or 8.8 GiB for eight concurrent
prefixes. Even with `skip_l1`, the prefetch controller reserves L1 buffers
before issuing disk reads. At 1 GiB, the cold pass stored 97.9% of eligible
tokens. The first replay filled the gaps, yet all three replays read zero
KV bytes. At 4 GiB the cold pass stored all eligible tokens, but 71 replay
requests failed L1 reservation. The three passes restored 42, 41 and 38
requests respectively.

The large TTFT gaps at 1 and 4 GiB include recomputation. Native GDS can
reuse staging and scratch incrementally. For a comparison with full restores,
use the 12 GiB row. Its three means were 499.74, 508.20 and 477.82 ms.
The preceding matched run measured 483.43 ms for 12 GiB against 471.14 ms
for native GDS. The small difference warrants more runs before drawing
conclusions about backend speed.

## Matched 16K C8 replay with increasing-address reads

These historical measurements predate the read scratch pool. Dedicated
staging streams now select increasing-address grouping at registration.
The CUPTI observer was removed.

| Metric | Aligned, ungrouped | CUPTI prototype | Increasing addresses |
| --- | ---: | ---: | ---: |
| Cold mean TTFT (ms) | 10,130.57 | 10,128.01 | 10,135.82 |
| Replay mean TTFT (ms) | 1,640.78 | 475.22 | 480.56 |
| Replay output tokens/s | 31.94 | 81.05 | 80.37 |
| Replay mean VD queue depth | 1.715 | 16.194 | 22.139 |
| Peak sampled VD queue depth | 8 | 153 | 275 |

Increasing-address TTFT averaged 479.54, 472.24 and 489.90 ms per pass.
All 192 requests succeeded, with 15,680 external token hits per request,
zero local hits, 70.4375 GiB read per pass and zero GPU queue fallbacks.
Mean depth uses weighted VD I/O time divided by elapsed time through drain.
The prototype recorded 961 groups and 17,279 joins. A separate H100 probe
verified exact bytes after writes, overwrites and 144 restores with alternating
sources, skipped slots, delayed submissions and partial tails. The ZeroMQ
reply to KV unregistration failed after successful teardown of the cache.

Two earlier disk-only fs_native runs with identical prompt hashes averaged
491.53 and 476.96 ms replay TTFT (80.18 and 81.46 output tokens/s).
The Graid result falls within this run-to-run variation.
