# Graid L1 historical appendix

Return to the [current implementation](graid.md). These measurements and
identifiers describe the builds tested at the time. Some commit IDs predate
history consolidation. Earlier defaults and private pools apply only to their
specified experiments.

## Padding and earlier Qwen runs

### Padding and Qwen TP=2 qualification on 2026-12-13

The final SO passed seven hardware modes on both H100s at `172.17.2.24`
with MPS and the existing five-member RAID5 at `/mnt/graid` (4 KiB strips,
16 KiB data stripes, `Degrade Only` journal policy). Tests covered byte-offset
sources, 2 KiB tails, complete stripes, partial overwrites, delayed input,
fragmented ranges and grouped writes. Each mode ran eight concurrent operations
across the two ranks, passed exact readback and independently checked producer P.
The CPU oracle verified 1,800 sidecar parity stripes in total; this is not a
raw member-media or crash-recovery test. All 15 native suites, 83 focused Python
tests and the direct-read ASan/UBSan check passed.

EvalScope ran 64 cold prompts followed by the same 64 cached prompts at C4,
with 128 output tokens per request. The serving configuration used Qwen TP=2,
MTP=3, MPS, an 8,192-token batch limit and a shared 2 TiB GDS-only slab.
Both phases cleared vLLM's local prefix cache; the cold requests used fresh
cache salts and the replay retained those salts. Every API request passed.

| Phase | Mean TTFT | Output throughput | VD QD mean / sampled peak | Preemptions |
| --- | ---: | ---: | ---: | ---: |
| Cold | 8,300.37 ms | 50.82 tokens/s | 0.87 / 175 | 126 |
| Graid replay | 3,394.72 ms | 121.78 tokens/s | 1.89 / 323 | 0 |

Both TP ranks restored 12,800 tokens for each replay, or **819,200 tokens per
rank**, with zero local prefix-cache hits. The companion MP telemetry fix counts
tokens after all retained groups are submitted and subtracts skipped tokens;
the previous early count incorrectly logged zero. Mean LOOKUP-to-last-rank
completion was 1,640.63 ms, including queue/admission scheduling rather than
just disk service. VD depth was sampled every 20 ms and is distinct from native
AIO admission depth. There were no warning/error lines in either phase's MP log.

Memory pressure required a 64K context, 48 KV blocks, GPU utilization 0.87 and
graph capture capped at 16. Cold preemptions also generated GDS reads, so the
cold phase is not a pure STORE measurement. These are one paired run's native results; the matching fs_native control
is recorded below. They do not establish a pre-padding speedup and cannot
be compared directly with the earlier 256K tables. The deployed driver/core are matching staged test builds; installed
packages were not replaced. Final RAID5 was optimal, queues drained and both
TP ranks remained registered. Qwen, LMCache and H100 MPS were left running;
A2, `scada_*` and `/mnt/kvcache` were unchanged. RAID6 hardware and cross-node
P2P remain deferred.

[Exact builds, configuration, results and limits](benchmarks/graid-native-padding-20261213.json)
record the final SO SHA-256
`41d102538f5e544a6ff736ded9da69e0071fdde3aabf7f8fb53f5d7bf354f500`.
Raw node evidence is in `/root/graid-stripe-padding-20261213/evalscope-release`.

### Matched fs_native EvalScope comparison on 2026-12-13

The same 64 exact JSON requests, including cache salts and 128 output tokens,
were replayed against disk-only `fs_native` at C4. The native baseline is the
final padding qualification above. The immutable image, checkpoint, TP=2,
MTP=3, H100 MPS partitions, 8,192-token batch, 64K context, 48 KV blocks,
GPU utilization 0.87 and graph cap 16 match. Both MP deployments use eight
GPU workers and four CPU workers on the same five-member RAID5.

Native uses the shared 2 TiB GDS-only slab. FS uses a fresh private directory,
`O_DIRECT`, `skip_l1` for stores and prefetch, and a lazy 32 GiB RAM staging
tier with noop eviction. Its adapter has 32 general/256 read workers and a
1.5 GiB read-inflight budget. Drained RAM object counts and used RAM bytes
were zero after warmup and both phases; the timed replay fetched KV from disk.

| Phase | Backend | Mean TTFT | Output throughput | VD QD mean / sampled peak | Preemptions |
| --- | --- | ---: | ---: | ---: | ---: |
| Cold | Native GDS | 8,300.37 ms | 50.82 tokens/s | 0.87 / 175 | 126 |
| Cold | Disk-only fs_native | 7,198.83 ms | 59.50 tokens/s | 0.21 / 86 | 63 |
| Cached replay | Native GDS | 3,394.72 ms | 121.78 tokens/s | 1.89 / 323 | 0 |
| Cached replay | Disk-only fs_native | 3,339.98 ms | 124.10 tokens/s | 0.42 / 352 | 0 |

In this run, fs_native's TTFT was 13.3% lower cold and
1.6% lower on replay; output throughput was
17.1% and 1.9% higher, respectively.
All 256 API requests across both backends/phases passed. Each backend restored
819,200 tokens on each TP rank during replay, with zero local prefix-cache hits.
The difference in preemptions means cold TTFT also reflects scheduler behavior;
this experiment does not isolate disk latency or establish the cause of the gap.
These are one sequential run per backend/phase, not alternating statistical
trials or a comparison with the old three-drive/256K inference configuration.
The small replay difference does not establish a repeatable performance advantage.
VD depth is sampled every 20 ms, and phase throughput includes model work.
The three FS cold-phase MP warnings were existing storage-manager API
deprecation notices; there were no allocation or terminal IO errors.

Native's replay LOOKUP-to-last-rank interval was 1,640.63 ms, versus 1,852.63 ms
for FS. That interval starts later than EvalScope's client timer and excludes
subsequent model work; it is not TTFT. FS acknowledges STORE after host staging
while disk writes continue; native's caller stream carries storage-completion
fences for producer GPU writes. Faster backend reads therefore do not establish
lower whole-model latency. The cold native phase also recorded 23.00 GiB of
VD reads and 34.60 GiB of writes, versus 0 / 27.61 GiB for FS. This includes
cache traffic under different scheduling/preemption behavior, not a pure
matched STORE workload. Assigning the gap to individual stages needs profiling.

Native restart qualification returned `EIO` from `graid_l1_prefetch_pool_open`
and deferred the untimed cached probe. The failure reproduced after coordinated
application/Graid shutdown, normal unmount/module unload and a zero-client
H100-only MPS restart. The controller had only 204 MiB free at failure; the exact
failing CUDA call was not traced. No native source fix or unsafe mapping release
was attempted. A 40-block KV allocation experiment failed vLLM's 64K context
capacity check (estimated maximum 57,600 tokens). The original 48-block launcher
was restored byte-for-byte and the test Qwen/LMCache pair was left stopped
without deferred requests. The timed comparison used 48 blocks throughout;
tested binaries are unchanged. There was no reboot or formatting. This restart
case was unqualified at comparison time; the allocation fix and restart
qualification below now cover it.
Graid and H100 MPS remain running; RAID5 is optimal, VD queues drained, and
A2, `scada_*` and `/mnt/kvcache` are unchanged.
RAID6 hardware and cross-node P2P remain deferred.

[Exact EvalScope results, identities, configuration and limits](benchmarks/graid-padding-fs-evalscope-20261213.json)
include p95, E2E, TPOT, restore intervals, VD bytes, routing and raw evidence paths.
Node evidence is under `/root/graid-padding-fs-eval-20261213`.

### Shared registration pressure

The controller has 32 shared mapping slots; each mapping can serve many AIOs.
Read scratch uses reusable 256 MiB banks across incremental workspace
registrations instead of registering many small banks. Bulk CUDA OOM retries
the smaller worker-sized bank before publishing IO.
The broker consumes an authenticated attach packet before returning `EAGAIN`
for a full table. Closing with that request unread would discard its reply and
surface `ECONNRESET`.

Optional LOOKUP pool creation may decline with `EAGAIN`; the CUDA adapter then
uses the existing registered RETRIEVE workspace. Other errors propagate.
Accepted native IO, driver leases, and GPU consumers keep their owners through
completion. Neither the common L1 GDS interface nor the native worker/AIO
concurrency configuration changes.

On 2026-12-14, the two-H100 Qwen3.8-27B BF16 C4 replay passed 64/64 responses
with exactly 128 output tokens each and no timed MP warnings or errors. Each
rank restored 16,464 tokens per request, with zero local prefix hits. The
native 2 TiB GDS-only arm averaged 685.28 ms client TTFT and 413.22 ms from
LOOKUP start to last-rank restore completion; disk-only `fs_native` averaged
360.97 ms and 121.00 ms. Both read 73.50 GiB from the same five-member RAID5.
This single matched pair qualifies reliability; `fs_native` remains faster.
The live capacity probe returned clean `EAGAIN` at a full table and reused a
normally retired slot. All 16 native suites and 59 focused Python tests pass.

[Exact replay results, controls, artifact identities and limits](benchmarks/graid-registration-recovery-evalscope-20261214.json).

### Native workspace allocation under memory pressure

LOOKUP preparation is optional; registered RETRIEVE workspaces remain mandatory.
Native physical CUDA allocation reports out-of-memory as `ENOMEM`; other CUDA
failures remain `EIO`. If a bulk workspace allocation fails with `ENOMEM` before any
resource is published, native code retries one whole workspace. Subsequent growth
remains resource based, and released leases reuse their existing registrations.
If even one workspace cannot fit, setup reports the real allocation error; late
preparation growth returns `EAGAIN` without releasing accepted DMA/GPU owners.
The common GDS interface and model configuration do not change.

The two-H100 trace reproduced the first cached-read failure with the original
48-block Qwen configuration: `cuMemCreate(239075328)` requested 228 MiB and
returned `CUDA_ERROR_OUT_OF_MEMORY` while the controller had 204 MiB free.
The fixed SO retried with 60 MiB and opened the preparation pool successfully.
Later growth that could not fit returned through the existing `EAGAIN` path;
previous leases and registered RETRIEVE workspaces remained usable.

Both regressions failed before the change. All 15 native suites, 35 Python
adapter tests and the direct-read ASan/UBSan check passed afterward. Hardware
validation passed the first cold/replay pair, restoring 12,800 tokens per TP
rank, then four concurrent cold/replay pairs, restoring another 51,200 per rank.
All ten API requests completed with 128 output tokens; both replay checks
recorded zero local prefix-cache hits. This is functional qualification, not
a new EvalScope comparison or a claim of improved TTFT.

Qwen TP=2 and native LMCache are running with the original launcher unchanged:
MTP=3, MPS on, 8,192-token batch, 64K context, 48 KV blocks, GPU utilization
0.87, graph cap 16 and a shared 2 TiB GDS-only slab at `/mnt/graid`. The common
GDS interface, thin Python adapter, driver and core are unchanged by this fix.
RAID5 is optimal, queues drained, and no context is quarantined. A2, `scada_*`
and `/mnt/kvcache` are unchanged. RAID6 hardware and cross-node P2P remain deferred.

[Failure/retry traces, exact build and restart evidence](benchmarks/graid-workspace-allocation-20261213.json)
record SO SHA-256
`b85ccb989d8417df277300a18756f64e7201804fcc8916d615583fc7f964f18a`.
Raw evidence: `/root/graid-workspace-fix-20261213`.

## Producer preparation and STORE

### Five-drive RAID5 STORE qualification on 2026-12-13

DG0/VD0 was recreated using the three Phison PASCARI drives (PD0–2) and two
Solidigm drives (PD3–4). The separate `/mnt/kvcache` Solidigm was untouched.
Default fast initialization completed before formatting XFS and mounting
`/mnt/graid`. The five-drive RAID5 uses a 4 KiB strip and 16 KiB data stripe,
with 7,678,910,791,680 usable VD bytes and `Degrade Only` journaling.

The same source and native SO as the three-Phison write-group qualification
were used with MPS, one controller H100, C4, eight native/eight MP GPU/four
MP CPU workers and 150 MiB/request (four 37.5 MiB objects). Each backend ran
192 requests in three alternating 64-request rounds. Means include all rounds.
fs_native used direct I/O and skip-L1 policies; its early RAM ACK is followed
by an explicit disk-write drain and zero-RAM check for throughput timing.

| Backend | Mean request ACK | Disk-complete C4 wave | Throughput | VD QD mean / peak |
| --- | ---: | ---: | ---: | ---: |
| native | 73.762 ms | 78.385 ms | 7.475 GiB/s | 45.38 / 294 |
| fs-native | 28.116 ms | 76.804 ms | 7.629 GiB/s | 28.83 / 349 |

The earlier three-Phison means were 7.127 GiB/s (native) and 7.262 GiB/s
(fs_native). These runs change drive membership, stripe width and filesystem
state together; they do not isolate an individual SSD contribution.

All 400 STORE/disk-readback pairs passed (16 pilot plus 384 measured). Every
request returned four hits with matching checksums and exactly 150 MiB read
from the VD. Full, partial, delayed-input, fragmented-tail and grouped-write
hardware checks passed on both H100s; producer-P oracles checked
256/258/256/258/256 stripes respectively. These are sidecar parity checks,
not raw member-media or crash-durability verification.

Graid/core binaries, loaded modules, MPS, A2, `scada_*`, `/mnt/kvcache` and block
queue settings were unchanged. The final RAID5 is optimal, all five members
are online, and VD inflight is zero. Closed private benchmark data files were
removed; hardware slabs and raw evidence remain. This is a backend STORE
microbenchmark, not vLLM TTFT. RAID6 hardware and cross-node P2P remain deferred.

[Machine-readable five-drive results](benchmarks/graid-five-drive-store-20261213.json)
include per-round means, block counters, geometry and runtime identities.
Raw node evidence: `/root/graid-five-drive-store-20261213`.

### Write-group STORE qualification on 2026-12-13

On the existing three-Phison RAID5 at `/mnt/graid`, the matched C4 test used one
controller H100, MPS, eight native/eight MP GPU/four MP CPU workers, and four
37.5 MiB objects per request (150 MiB). Each backend ran three alternating
64-request rounds. All means include all 192 requests per backend. Setup,
fills, checksums, validation reads and profiling are outside STORE timing.
Throughput uses synchronized disk-complete waves; fs_native's earlier RAM ACK
is followed by a separate drain of its asynchronous direct-I/O writes and RAM.

| Backend | Mean request ACK | C4 disk-complete wave | Throughput | VD QD mean / peak |
| --- | ---: | ---: | ---: | ---: |
| native | 77.111 ms | 82.209 ms | 7.127 GiB/s | 11.34 / 192 |
| fs-native | 26.166 ms | 80.691 ms | 7.262 GiB/s | 34.66 / 292 |

Native throughput increased 15.3% from the previous matched result of
6.180 GiB/s; mean request ACK fell from 90.661 to 77.111 ms. The earlier comparison
was a separate run, not a same-binary ablation. Against the freshly measured
fs_native result, native is still 1.85% lower in throughput. Native disk-complete
round means were 79.169, 81.919 and 85.539 ms; FS means were 88.359, 76.361 and
77.352 ms. Their ranges overlap; no statistically significant advantage over
fs_native is claimed. VD QD is approximately 2 ms sampling, not member SSD QD.

A separate 16-request CUPTI/BPF/native-timestamp diagnostic observed 16 begin/end
scope pairs. Of 176 consecutive same-stream native operations, 172 began GPU
preparation before the predecessor completed storage, versus zero in the prior
profile. Peak kernel write AIOs increased from 47 to 207. Diagnostic timings
are excluded from the table; a lower observed overlap in four pairs is not an
admission cap or proof that a dependency remains.

All 416 STORE/disk-readback pairs passed: 16 pilot, 384 timed and 16 diagnostic.
Every request returned four full hits and exactly 150 MiB of VD readback with
matching checksums. All five hardware modes passed on both H100s: full, partial,
delayed-input async, short tail and grouped writes; independent producer-P
oracles checked 512/514/512/514/512 stripes respectively. These inspect producer
sidecars, not raw member-media parity or power-failure durability.

All 15 native suites and 68 focused Python tests passed; six hardware-gated
Python cases were skipped. Ruff/isort, focused mypy and diff whitespace checks
passed. Sphinx HTML retained the same 20 existing inventory/duplicate-label
warnings. The common GDS and base cache-context interfaces are unchanged.
Full/full range exclusion uses the driver; tests retain read/RMW barriers,
source reuse across delayed batches, out-of-order completion, aggregate read
ordering, close/completion races, end-fence failure and DMA quarantine.

Only private benchmark processes used the matching source and SO. Graid/core,
loaded modules, MPS partitions, A2, `scada_*`, `/mnt/kvcache`, DG and PD state
were unchanged; RAID5 remained optimal with zero VD inflight. This is a backend
microbenchmark, not a vLLM TTFT or TP=2 serving measurement. RAID6 hardware and
cross-node P2P remain deferred.

Tested SO SHA-256:
`b57609030bbce0f5943f7d97671c6ad95d41edc82056ee9abaa02d7cee085035`.
[Machine-readable results and per-round evidence](benchmarks/graid-write-group-store-20261213.json)
record source hashes, counters and limits. Raw node evidence:
`/root/graid-write-group-20261213`. Verified closed benchmark data files were
removed after testing; hardware slabs and all trace evidence were retained.

### STORE qualification on 2026-12-13

The matched test used one controller H100, MPS, the existing three-Phison RAID5
on `/mnt/graid`, eight native workers and the public LMCache MP bench-server
STORE API. Each request stored four 37.5 MiB objects, totaling 150 MiB. Three
alternating rounds of 64 requests per row retained every result. Setup, fills,
checksums and validation reads are outside timing. Latency is the arithmetic
mean API time; throughput divides logical bytes by synchronized STORE-wave
duration. VD QD uses approximately 2 ms samples inside those waves.

| Build | C | Mean STORE | Logical throughput | VD QD mean / peak | GPU routing |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unchanged baseline | 1 | 36.801 ms | 3.980 GiB/s | 1.45 / 14 | 0.01% |
| Batched producer preparation | 1 | 32.078 ms | 4.567 GiB/s | 1.59 / 15 | 0.06% |
| Unchanged baseline | 4 | 107.764 ms | 5.255 GiB/s | 2.55 / 24 | 0.07% |
| Batched producer preparation | 4 | 83.911 ms | 6.715 GiB/s | 5.18 / 49 | 0.49% |

Measured mean latency fell 12.8% at C1 and 22.1% at C4; logical throughput rose
14.7% and 27.8%. C4 candidate round means were 104.899, 82.256 and 64.576 ms,
versus baseline 102.056, 116.615 and 104.623 ms. This workload showed substantial
variation, so the pooled improvement is not a universal performance guarantee.
These measurements do not include vLLM or measure inference TTFT.

All 768 STOREs passed full-hit lookup and exact 150 MiB disk readback/checksum
validation. No reads occurred within STORE timing. Full, partial, delayed-input
async and short-tail tests also passed eight concurrent operations across both
H100s. Independent CPU P oracles verified 512/514/512/514 producer stripes in
those modes; this checks producer sidecars, not raw member-media parity. The
short-tail case used one native worker to exercise mixed-size write shards.

The final library retains one write IOCB per syscall after an earlier
multi-IOCB candidate triggered a Linux block-plug merge across distinct producer
windows. That rejected prototype and its incomplete run are excluded; replay
and safe-drain evidence remain under `/root/graid-store-batch-20261213`. The
final qualification used the original `none` scheduler and `nomerges=0`, with
no relevant kernel events. It does not qualify merging under every scheduler.

All 14 native test suites and 60 focused LMCache tests passed; six hardware-gated
Python cases were skipped. Sphinx HTML built with 20 existing external-inventory
and duplicate-label warnings. Graid/core/modules, MPS partitions, A2, `scada_*`
and `/mnt/kvcache` were unchanged; RAID5 was optimal with zero VD inflight.
Only private benchmark processes loaded the candidate library. RAID6 P/Q has
CPU oracle coverage here; RAID6 hardware and cross-node P2P remain deferred.

Candidate SO SHA-256:
`d324eb41bc9c184e264a1fe08d26375125f00ca6d23ce23fd96a51d90cc2f4ba`.
Baseline SO SHA-256:
`8274904c4ce2346aed59ee75349e2f2bf8124e00f0c861f38e37015cef4f31df`.
[Machine-readable results and per-round evidence](benchmarks/graid-producer-batch-store-20261213.json)
include routing counters, source hashes and limits. Raw node evidence:
`/root/graid-store-batch-final-20261213`. The twelve closed benchmark slabs
were removed after validation; hardware slabs and raw logs were retained.

## Read concurrency and resource pooling

## SRAID queue port qualification (2026-12-12)

The SRAID queue/routing port is running on `172.17.2.24` with the original
three-Phison RAID5 at `/mnt/graid`. The existing SIO fixes and native GDS paths
were retained. The branch history was not rebased or replaced with the older
`henry/v2.1.0/fun` base. The source is its first 16 queue commits, through
`c0f91f465b`, adapted to the current driver; the later RAID engine and background
job redesign was excluded.

The native direct-read implementation is recorded in Graid commit
`dcce7e089`; the queue/depth port is in `790444a81`. The artifact hashes below
identify the measured builds made before those commits.

The native SO (`f9739280...`), Python adapter, payload, workers and MPS settings
were unchanged. The measured independent variable was the matched driver/core
queue/routing port. Each request retrieved four 37.5 MiB objects (150 MiB total)
through the public LMCache bench-server RETRIEVE API, without vLLM. Each phase
used three 64-request rounds at C1 and C4, one controller H100, eight native/eight
MP GPU/four MP CPU workers and private 32 GiB GDS-only slabs. These are means
across 192 requests per row. Population, lookup, zeroing and checksums were
excluded from timing. Throughput uses synchronized wave duration; QD uses
approximately 2 ms global VD occupancy samples inside those waves.

| Driver | C | Mean RETRIEVE | Logical throughput | VD QD mean / peak | GPU queue routing |
| --- | ---: | ---: | ---: | ---: | ---: |
| Before port | 1 | 56.773 ms | 2.576 GiB/s | 42.42 / 113 | 53.50% |
| Before port | 4 | 137.039 ms | 4.037 GiB/s | 174.02 / 257 | 90.54% |
| Ported SRAID | 1 | 16.674 ms | 8.742 GiB/s | 12.21 / 71 | 0.00% |
| Ported SRAID | 4 | 57.621 ms | 9.229 GiB/s | 49.98 / 337 | 5.76% |

The node now has **3,072 software request slots across 96 DG queues, 32 per
queue**, compared with the old shared 32-request pool. The 4,096-request budget
is rounded down to a power-of-two per-queue depth. Thus the total capacity grew;
this node's individual queue depth remains 32. Each Phison PD has **24 physical
fast IRQ queues** (`q34` through `q57`, excluding admin `q0` and polled queues).
Both `fast_queue_per_dgq_depth` and `fast_queue_count` used their automatic zero
defaults. CPU-utilization hysteresis replaces the old five-second GPU holdoff.
These changes together support the queue/routing bottleneck explanation; this
experiment does not isolate depth from queue sharding, IRQ placement or routing.

All **768 timed RETRIEVEs passed full-hit and checksum validation**. Every round
read exactly 64 x 150 MiB. Lookup and destination zeroing generated no reads.
All post-port retrieval waves recorded zero writes. Pre-port C4 round three
included 24 KiB of incidental writes; route counters are global request counts,
not byte fractions. Post-port C4 means were 64.766, 52.146 and 55.951 ms; their
GPU routing rates were 14.20%, 0.43% and 2.66%. All rounds are included.

Four kernel `SRaid setup cmd failed 9` messages occurred in timed C4 round one
(waves 4, 5, 12 and 13). Status 9 is `BLK_STS_RESOURCE`: the inspected path
releases setup ownership before submission and permits fallback. All affected
requests completed and verified; these were not observed host I/O failures.
The counters do not establish a one-to-one mapping from messages to GPU routes.
The kernel window must not be described as entirely clean.

The separate post-timing C4 diagnostic matched **176/176 AIO destinations**
through PIN/mmap aliases to the exact caller GPU workspace ranges. All 176
submissions were accepted and completed with exact byte counts, totaling eight
x 150 MiB, with no ambiguity, EAGAIN or outstanding completions. The observed
peak was 22 AIO reads overall, with 7-12 per caller stream. No native admission
cap was added: the SO is byte-identical to the pre-port run. Faster completion
can lower outstanding IO while throughput improves. The trace is excluded from
timing and this slab's verified logical-to-file shift is zero.

The port preserves SIO continuation references, complete GDS admission and DMA
lease retirement. Review also corrected CID/cache bounds, allocation-free resume,
IRQ-safe accounting, per-target pause waiting, diagnostic capacity bounds and the
GDS allocator queue argument. Sanitized queue/PCI tests, four mirror variants,
URE, sysfs/bridge and relevant GDS mapping/lease/lifetime regressions passed;
all 11 native suites passed. Leak detection is not claimed. Actual kernel and
provider modules compiled against Linux 6.8.0-139 and NVIDIA 620.70.06 headers;
runtime module/core/server hashes were verified. Graid core retained its prior
DEBUG/CUDA SM90 configuration, so this is not a production Release-core maximum.

The running test version is `2.1.0-20261212-sraidq.g90361f57`. Graid remains
active, RAID5 optimal and the original XFS UUID mounted with zero VD inflight.
The same H100 MPS server and 8/106-SM partitions remained active; NVIDIA was not
reloaded. A2, `scada_*` and `/mnt/kvcache` were unchanged. Kernel modules were
loaded explicitly and matching test binaries bind-mounted; installed DEB files
and the serving native SO were not replaced. The test runtime predates the
commits recording this qualification; the hashes above identify the measured
artifacts.

The before/after phases were separated by a controlled runtime switch rather
than interleaved; time-varying effects remain a comparison limitation. This run
qualifies one H100 on healthy RAID5, not peer/degraded/RAID6 hardware, power-loss
recovery or cross-node P2P. Those hardware cases remain deferred.

[Machine-readable results and evidence](benchmarks/graid-sraid-queue-port-20261212.json)

## Native AIO read-size qualification (2026-12-12)

**Keep the 8 MiB native read maximum as the default.** On the new SRAID
queues, changing only the AIO transfer maximum to 1 MiB did not improve this
workload. Logical read jobs remained 8 MiB, so CUDA gates, validity metadata,
workspaces, worker counts and DMA lease rules stayed fixed. The common GDS
interface, Python adapter, producer-write path and installed serving SO were
unchanged; 1 MiB was an isolated benchmark variant.

The comparison used one controller H100 at 172.17.2.24, the existing
three-Phison RAID5 at /mnt/graid, and the original MPS 8-SM Graid /106-SM
application partitions. The queue port provided 3,072 software slots across
96 DG queues and 24 fast queues per Phison PD. Native/MP GPU/MP CPU workers
were 8/8/4. Each RETRIEVE restored four 37.5 MiB objects (150 MiB total) from
a private 32 GiB GDS-only slab, without vLLM or an L1 RAM tier.

Three interleaved 64-request rounds per size/concurrency give **192 requests
per row**. These are arithmetic mean public API RETRIEVE latencies, including
RPC, native IO and KV scatter. Population, lookup, destination zeroing and
checksums are outside timing. Throughput divides logical bytes by summed
synchronized wave durations. VD QD is global occupancy sampled approximately
every 2 ms inside timed waves; it differs from native AIO occupancy.

| Native AIO maximum | C | Mean RETRIEVE | Logical throughput | VD QD mean / peak | GPU queue routing |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8 MiB | 1 | 18.074 ms | 8.066 GiB/s | 10.69 / 74 | 0.00% |
| 1 MiB | 1 | 19.209 ms | 7.589 GiB/s | 15.80 / 131 | 0.53% |
| 8 MiB | 4 | 56.440 ms | 9.340 GiB/s | 33.11 / 249 | 2.43% |
| 1 MiB | 4 | 70.116 ms | 7.882 GiB/s | 116.92 / 462 | 22.86% |

At C4, 1 MiB increased mean latency **24.23%** and reduced throughput
**15.61%**. At C1 the changes were +6.28% latency and -5.91% throughput;
the C1 per-round latency ranges overlap, so the smaller difference should not
be overstated. All rounds remain included.

Separate eight-request C4 traces, excluded from timing, verified direct SSD
DMA into caller LMCache workspaces for both sizes:

| Native AIO maximum | AIOs submitted and completed | Peak outstanding AIOs | Observed transfer sizes |
| --- | ---: | ---: | --- |
| 8 MiB | 176 | 22 | 0.5–8 MiB |
| 1 MiB | 1,216 | 202 | 1,184 x 1 MiB +32 x 0.5 MiB |

Every traced AIO matched the exact caller GPU range through PIN/mmap aliases
and completed with the expected bytes, totaling 1,200 MiB per variant. There
were no submission errors, EAGAIN, short reads or outstanding completions.
These observed peaks are not configured admission caps. Healthy reads retained
direct DMA without payload copyback.

The VD reported max_sectors_kb=1280 and max_hw_sectors_kb=2048, so an 8 MiB
native IOCB already splits into smaller block requests. Across three rounds,
1 MiB generated about 16% more VD requests and 6.9 times as many native AIOs
in the diagnostic. Higher GPU routing and VD occupancy are consistent with
additional request work and fallback costs; the experiment does not isolate
CPU overhead from GPU fallback latency.

All **768 timed RETRIEVEs** passed full-hit and checksum checks. Each round
read exactly 9.375 GiB; lookup and destination zeroing caused no reads. The first
8 MiB C4 round included 24 KiB of incidental global VD writes and remains in
the results. The harness paused on that extra-write check, then resumed the
remaining cases without reruns or discarded measurements.

Twenty kernel SRaid setup cmd failed 9 messages occurred during timed C4
waves: three in 1 MiB round two, three in 8 MiB round two and fourteen in
1 MiB round three. Status 9 is BLK_STS_RESOURCE; setup rejects before submission
and allows fallback. Every request completed and verified. Route counters do
not establish one-to-one message-to-GPU mappings. The separate diagnostics
generated no additional kernel messages.

Both isolated Release SOs came from Graid commit 39994240b and passed all
11 native suites. The 8 MiB SO was byte-identical to the prior f973 artifact;
the linked JSON records full source/build identities, hashes, per-round
means, trace results and limits. The existing Graid core remained DEBUG/SM90;
this is not a production Release-core maximum. This run qualifies one healthy
controller H100, not peer/degraded/RAID6 hardware.

At test completion, Graid was active, RAID5 optimal, the original filesystem
mounted and queues drained. MPS, A2, scada containers and /mnt/kvcache identities
were unchanged. The repository and serving default remain 8 MiB.
Cross-node P2P remains deferred.

[Machine-readable read-size results and evidence](benchmarks/graid-read-size-20261212.json)

## Independent direct-read qualification (2026-12-12)

These measurements precede the SRAID queue port above; their performance
conclusions apply to the older driver.


The candidate SO (`f9739280...`) submits healthy read AIOs directly into
registered LMCache workspaces. Independent same-stream destinations no longer
wait for previous read completion or use an owned payload read-ahead buffer.
The final GPU kernel leaves healthy written pages untouched; it only zeroes
unwritten holes or copies final controller-staged data for a degraded peer.
The common GDS interfaces and Python adapter remain unchanged. The caller must
reserve each destination and make it DMA-ready before submission.

Matched one-controller-H100 RETRIEVE tests used the existing three-Phison RAID5
at `/mnt/graid` with MPS, eight native workers, eight MP GPU workers, four MP CPU
workers and a private 32 GiB GDS-only slab per round. Three 64-request rounds
per build/concurrency were interleaved; each request retrieved four 37.5 MiB
objects. These are **means over 192 requests per row**. Latency includes RPC,
native IO and KV scatter; setup, population, lookup, zeroing and checksum checks
are excluded. Throughput uses synchronized wave duration; QD is global VD
occupancy sampled approximately every 2 ms inside those waves.

| Read path | C | Mean RETRIEVE | Logical throughput | VD QD mean / peak |
| --- | ---: | ---: | ---: | ---: |
| Serialized direct baseline | 1 | 40.694 ms | 3.592 GiB/s | 2.06 / 14 |
| Serialized direct baseline | 4 | 85.032 ms | 5.929 GiB/s | 6.58 / 43 |
| Overlapped direct DMA | 1 | 58.973 ms | 2.480 GiB/s | 53.49 / 132 |
| Overlapped direct DMA | 4 | 135.073 ms | 4.125 GiB/s | 175.41 / 258 |

**Direct overlap works, but it remains slower than the serialized baseline.**
GPU-queue routing rose from 0% to 65.8% at C1 and from 0.97% to 89.31% at C4.
Kernel `read_ms / read_ios` rose from 0.928 to 24.296 ms at C1 and from 1.585
to 70.662 ms at C4. These counters are consistent with SRAID overflow contributing
to the regression; they do not isolate all remaining CPU/GPU costs. Routing
counts global VD requests, not bytes. Candidate C1 round three included 60 KiB
of unattributed writes and nine extra routed requests. All other retrieval rounds
had zero writes. Baseline C4 means ranged from 73.812 to 105.710 ms; all three
rounds are included. Candidate C4 means ranged from 133.289 to 136.362 ms.
The previous copyback experiment's 60.200/137.268 ms is historical evidence;
this run does not isolate a copy-removal speedup.

All **768 timed RETRIEVEs** passed full-hit and checksum checks. Every round read
exactly 64 x 150 MiB; lookup and destination zeroing caused no reads. A separate
eight-request C4 trace observed 104 native calls and 176 read AIOs, all accepted
and completed at the expected byte counts, totaling eight x 150 MiB. PIN/mmap
alias translation mapped **176/176 AIO destinations to the exact caller GPU
workspace ranges**, with no ambiguity or pending completions. This slab's
logical-to-file shift was zero, verified from its extent placement; the previous
experiment's 4 KiB shift must not be reused. Peak native AIO was **73**, with
**17-20 outstanding reads per caller stream**. The trace was excluded from timing.
Source and kernel tests establish that healthy valid pages skip copyback; the
address trace establishes observed DMA targets rather than independently proving
all possible subsequent GPU activity.

Hardware smoke checks passed disjoint same-stream reads, a consumer of A between
independent reads, overlapping destinations, read-after-write, an earlier pending
cross-stream writer, unwritten zeroes and clean teardown. All 11 native suites
and 151 focused Python tests passed (seven hardware-opt-in skips). Focused
ASAN/UBSAN and non-PIE TSAN checks passed; leak detection is not claimed. Sphinx
HTML built with the same 20 existing warnings. New peer/degraded routes retain
CPU boundary coverage; two-GPU/degraded and RAID6 hardware were not rerun here.
Cross-node P2P remains deferred.

Graid and the original H100 MPS server/SM partitions remained running. RAID5
remained optimal, queues drained and the original filesystem stayed mounted.
A2, `scada_*` and `/mnt/kvcache` identities were unchanged. Only isolated benchmark
SO copies were used; the installed serving SO was not replaced. The change is
was not recommended as a performance improvement on that older driver. The
SRAID queue-port qualification above records the subsequent routing and latency
improvement with the same native SO.

[Machine-readable results and evidence](benchmarks/graid-direct-workspace-20261212.json)

## Same-stream read-ahead qualification (2026-12-11)

The corrected SO (`1022c05a...`) passed same-stream disjoint reads, intermediate
GPU consumers, overlapping destinations, pending same-/cross-stream writes,
unwritten zeroes and clean drain on one H100 with MPS. The separate eight-request
C4 trace recorded **43 outstanding read AIOs**, with **11–14 per caller stream**
(previously two). All 176 read IOCBs were accepted and completed; the trace read
exactly eight 150 MiB payloads, without extra validation reads or lookup IO.

The matched comparison interleaved three 64-request rounds per build and
concurrency, using the existing three-Phison RAID5 at `/mnt/graid`, eight native
workers and a private 32 GiB GDS-only slab per round. Each request retrieved four
37.5 MiB objects. Latency includes RPC, native IO and KV scatter; population,
lookup, zeroing and checksums are outside timing. Throughput is total logical
payload divided by summed wave durations; QD uses approximately 2 ms occupancy
samples inside those waves. Each table row averages 192 requests.

| Build | Concurrency | Mean RETRIEVE | Logical throughput | VD QD mean / peak |
| --- | ---: | ---: | ---: | ---: |
| Pre-read-ahead | 1 | 41.623 ms | 3.511 GiB/s | 1.84 / 14 |
| Pre-read-ahead | 4 | 79.083 ms | 6.586 GiB/s | 6.72 / 53 |
| Read-ahead | 1 | 60.200 ms | 2.430 GiB/s | 36.80 / 119 |
| Read-ahead | 4 | 137.268 ms | 4.045 GiB/s | 164.24 / 256 |

**Concurrency is working, but performance regressed at both tested loads.**
Sampled GPU-queue routing rose from 0% to 49.9% at C1 and from 1.87% to 83.96%
at C4. Kernel block accounting (`read_ms / read_ios`, including queueing) rose
from 0.925 to 17.169 ms at C1 and from 1.437 to 66.483 ms at C4. These counters
are consistent with SRAID capacity overflow contributing to the regression;
they do not isolate that effect from the extra GPU copy or other costs. Routing
percentages count global VD requests, not bytes. One baseline C4 round included
24 KiB of unattributed concurrent writes; other timed rounds had zero writes.

All **768 timed RETRIEVEs passed full-hit and checksum checks**. Every round read
exactly 64 × 150 MiB during its retrieval waves; lookup and destination clearing
caused zero reads. The common GDS interfaces and Python adapter were unchanged.
All 11 native CTest suites and 151 focused Python tests passed, with seven
hardware-opt-in skips. Focused TSAN and ASAN/UBSAN checks passed; leak checking
is not claimed. The revised peer/degraded paths have CPU coverage but were not
rerun on two-GPU/degraded hardware in this qualification. Cross-node P2P remains
deferred. The installed serving SO was not replaced.

An initial GPU-event-gated variant stalled at C4 and is excluded from the
performance table. The finite-connection regression now covers that scheduling
hazard. Its private resources were retained until approved Graid/NVMe teardown
and H100 MPS recovery. XFS replay and a non-modifying consistency check passed;
the same filesystem UUID was remounted. Final RAID5 was optimal, queues drained,
no test GPU processes remained, and A2/scada/kvcache were unchanged.

[Machine-readable results and per-round evidence](benchmarks/graid-same-stream-read-ahead-20261211.json)
record the complete SO hashes, counts, metrics and limits. This result is not a
recommendation to deploy the read-ahead default; SRAID overflow and GPU-fallback
cost need further work before claiming a RETRIEVE speedup.

## Native resource pooling qualification (2026-12-11)

The companion native implementation is Graid commit `90361f57e` on
`v2.1.0-AE-lmcache-gds`.

[Machine-readable benchmark results](benchmarks/graid-cuda-pooling-20261211.json)
include pooled and per-round measurements, artifact hashes and trace counts.

The current native implementation pools context-local CUDA bundles, staging
zero-ready events and retired AIO bookkeeping. Public receipts retain only atomic
results; native operations retain their GPU/storage resources independently.
This allows reuse while completed receipts remain alive. Unknown DMA/GPU state
retains ownership, and uncertainty cannot be overwritten by a late known result.
No common GDS interface or Python adapter changes were needed for this step.

The one-controller-H100 STORE-only comparison used MPS, the existing three-Phison
RAID5 at `/mnt/graid`, eight native workers, 150 MiB per request, and three rounds
of 64 requests per configuration. Fills/checksums precede each STORE wave; full
warm lookup, retrieval and checksum validation follow it. Latency is the arithmetic
mean of 192 API calls per row; throughput is logical payload over summed STORE-wave
duration. VD QD uses 2 ms samples entirely within those waves.

| Build | Concurrency | Mean STORE latency | Logical throughput | VD QD mean / peak |
| --- | ---: | ---: | ---: | ---: |
| Fresh pre-pooling baseline | 1 | 34.084 ms | 4.283 GiB/s | 1.63 / 14 |
| Resource pools and result-only receipts | 1 | 34.434 ms | 4.241 GiB/s | 1.44 / 15 |
| Fresh pre-pooling baseline | 4 | 96.582 ms | 5.774 GiB/s | 2.52 / 30 |
| Resource pools and result-only receipts | 4 | 87.517 ms | 6.401 GiB/s | 3.41 / 28 |

All 768 matched STOREs passed full warm-hit and checksum checks. No reads were
sampled inside STORE waves. Concurrency four measured 9.4% lower mean latency
and 10.9% higher throughput; concurrency one showed no meaningful improvement.
These sequential runs describe this backend workload, not inference TTFT or a
universal performance guarantee. Setup/prewarm time is outside STORE timing.

A separate eight-STORE concurrency-four trace passed readback and observed zero
CUDA stream/event creation or destruction calls inside all 200 native read/write
entries. The baseline created 1,392 streams and 4,176 events inside those entries.
The pooled run created 681 streams and 2,720 events during setup/prewarm instead;
peak write AIOs outstanding increased from 22 to 31. Traces are excluded from the
performance table. Sixteen partial-write iterations also passed: full 16 KiB A,
4 KiB B overwrite at +4 KiB, then readback verifying both A neighbors and B.

All ten native CTest suites pass, including retained-receipt independence,
early receipt release, sticky uncertainty, cache epochs, delayed retirement,
allocation failures and cleanup retries. Focused TSAN and ASAN/UBSAN checks pass;
leak detection could not run in the ptrace environment. The Python backend/context
suite passes 151 tests with seven hardware-dependent cases skipped.

Baseline SO SHA-256:
`5bb4f99bee3d2803241e12fcb7d2df014a9da8a56f90b456ca2b9d9d56f85e1b`.
Pooled SO SHA-256:
`ac03f57aa4ebd549218cd667d806a16721780bf3e232ebc2b3a0db1aa6422f21`.
Node evidence: `/root/store-only-pooling-baseline-20261211` and
`/root/store-only-pooling-replacement-20261211`. An initial pooling artifact
retained retired bundles through public receipts; its measurements are diagnostic
only and excluded above. After cleanup, test processes were gone, Graid and MPS
remained running, and A2, scada containers and `/mnt/kvcache` were unchanged.
Cross-node P2P remains deferred. The installed serving deployment was not replaced.

## Submission concurrency qualification (2026-12-11)

The Python slab submission mutex has been removed. Native admission releases
its session lock after reserving windows and installing pending ownership;
per-stream ordering and the per-GPU CUDA setup guards described above remain.
The common GDS interface and context implementation are unchanged.

The adapter/backend/context regression suite passes 151 tests with seven
hardware-dependent cases skipped. All eight native CTest suites pass, including
independent-GPU admission, same-GPU setup ordering, pending-owner cleanup,
allocation rollback, quarantine, and raw FIEMAP boundary coverage. Focused
ThreadSanitizer admission and cleanup runs pass using child-only ASLR disablement.

On the controller H100 at `172.17.2.24`, with MPS on and the existing three-Phison
RAID5, the corrected SO completed 192 STOREs at concurrency four. Each STORE
contained 150 MiB in four 37.5 MiB objects; every warm lookup and retrieved
checksum passed. The 28.125 GiB sequence crossed three large XFS extent
boundaries. This qualifies the exercised logical readback and layout boundary
paths; it does not establish raw-media parity or crash recovery.

The tested SO SHA-256 is
`5bb4f99bee3d2803241e12fcb7d2df014a9da8a56f90b456ca2b9d9d56f85e1b`.
Evidence is under `/root/store-only-finalv2-20261211/qualify-c4` on the node.
A2, scada containers, and `/mnt/kvcache` were left unchanged. Cross-node P2P
testing remains deferred.

The matched STORE-only comparison used 64 requests per round, three rounds per
configuration, on one H100 with eight native submission workers. Buffer filling
and reference checksums preceded each synchronized STORE wave; warm lookup,
retrieval, and checksum verification followed it. The table uses arithmetic mean
API latency and total logical payload divided by summed STORE-wave duration.
VD queue depth is sampled at 2 ms intervals entirely within those waves.

| Build | Concurrency | Mean STORE latency | Logical throughput | VD QD mean / peak |
| --- | ---: | ---: | ---: | ---: |
| Baseline, Python/session submission serialization | 1 | 34.549 ms | 4.228 GiB/s | 1.61 / 13 |
| Narrow admission, per-GPU CUDA setup guard, corrected layout | 1 | 35.026 ms | 4.169 GiB/s | 1.48 / 14 |
| Baseline, Python/session submission serialization | 4 | 94.242 ms | 5.932 GiB/s | 2.28 / 25 |
| Narrow admission, per-GPU CUDA setup guard, corrected layout | 4 | 99.235 ms | 5.641 GiB/s | 2.39 / 29 |

All 768 matched STOREs passed warm-hit and checksum verification. No reads were
sampled inside STORE waves. These sequential rounds show no single-GPU speedup;
they do not establish a statistically significant regression. CUDA setup still
serializes per involved GPU. This earlier comparison predates the native
resource pools described above; current pooling results are recorded above. These are backend STORE metrics,
not inference TTFT or end-to-end sustained workload throughput. The earlier
unguarded CUDA stall and pre-fix XFS EIO runs are excluded from this comparison.
Matched node evidence is under `/root/store-only-baseline-20261211` and
`/root/store-only-finalv2-20261211`.

A separate eight-STORE concurrency-four profile passed readback and recorded
four simultaneous native write API entries and 29 outstanding kernel write AIOs
(1,216 total), with no unmatched events. API-entry overlap includes time waiting
for the per-GPU setup guard; it does not mean CUDA command construction overlaps
on that GPU. Profiled runs are excluded from the timing table. Node trace
evidence is under `/root/store-only-finalv2-20261211/c4profile`.

## Slab reopen qualification

The final same-path regression passed on SO SHA-256
`04dd92773dff01260c35483cf8ee140463ca68ca3f324da8a60b69b2d36aaff8`.
It first reproduced `EWOULDBLOCK` on the second open with the earlier SO
`292410e4eec66b688542a6d9b73f36453906e16586a3d4bf6eacf3c7919dce5d`,
which was used for the recorded member/journal traces. The final fix releases
drained slab descriptors at close and leaves the traced IO path unchanged.
