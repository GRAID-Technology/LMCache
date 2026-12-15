# Graid backend implementation and qualification status

For current shared workspace admission and benchmarks see the [implementation guide](graid.md). This plan records the initial rollout.

Status: the thin Python adapter, native slab API, ordinary-buffer import,
producer-only RAID5/6 write implementation, native asynchronous scheduler, and
LMCache integration are implemented. Current behavior and ownership are described
in [the implementation guide](graid.md).

The LMCache baseline is `42e5ab8a8` (`feat(mp): demote RAM cache objects to GDS
under pressure`). Common GDS interfaces and implementation remain unchanged.
The new adapter requires L1 ABI 2 and a matching Graid core with ordinary-buffer
IPC version 4. The supported native geometry is RAID5/RAID6 with 4 KiB strips
and producer-only capability; direct IO is required.

## Completed implementation

| Area | Current behavior |
| --- | --- |
| Python adapter | Lazy ctypes discovery/binding, one native session per backend, preallocated owning slab/request objects, retained tensors, retry-safe cleanup, and explicit native-error translation. |
| CUDA coordination | Event dependencies plus native-owned completion words; all child input events precede caller waits, preserving FIFO and allowing independent children/streams to overlap. Context-owner references prevent stale completion-page reuse. |
| Native AIO | Default eight submit workers, completion reactor, growing Linux contexts, partial-prefix submission, `EAGAIN` retry, dynamic phase selection after readiness, and uncertainty notification. |
| Native slab | XFS allocation/extent validation, geometry discovery, compact full-stripe mapping, logical capacity with physical padding, and written-interval tracking. |
| Producer writes | GPU packing into SO-owned windows; GPU P or P/Q; direct SSD DMA from data/parity windows; neighboring-byte preservation and overlapping-stripe serialization. |
| Reads | Independent reserved-workspace reads submit direct AIO without waiting for preceding reads; small pooled validity metadata supports hole zeroing. Stable-degraded peers retain controller reconstruction and final peer copy. |
| Ownership | Native requests retain storage/GPU resources independently of Python receipts; failed admission/cleanup retains ownership; uncertain retirement quarantines resources. |

## Initial evidence (2026-12-11)

The hardware target is the existing RAID5 on `/mnt/graid` at `172.17.2.24`,
with both H100s and the existing MPS setup. Tests used separate disposable slab
paths. `CUDA_DEVICE_MAX_CONNECTIONS=32` is set before CUDA initialization in
this configuration.

| Check | Observed result |
| --- | --- |
| Python adapter contracts | Focused tests pass, including unchanged `GDSContext` read/write receipts, native failure retention, and admission-bookkeeping allocation failures. |
| Existing GDS regression | Backend/context/discovery suite: 151 passed, seven hardware-dependent/opt-in cases skipped. |
| Native CTest | All 11 suites pass, including stream pooling, direct-read ordering/leases, admission, result lifetime, parity/copy, AIO and cleanup. |
| Native AIO | Complete contract suite passes; 30 repeated final runs pass; address/undefined/leak and thread sanitizer runs pass. ThreadSanitizer uses child-only ASLR disablement. |
| Native cleanup | Injected production lifecycle tests pass for partial unregister/release, failed registration rollback, final driver-close retries, and null arguments. |
| Native stream ordering | Two-H100 overlap/FIFO/two-phase probes and the context-owner busy/final-release hardware checks pass. |
| Actual `GDSContext` integration | Both H100s pass three open/transfer/close cycles, 33 receipts per cycle, with one 160 MiB workspace per H100. |
| Persisted opt-in pytest | `test_graid_hardware.py` passes on the final SO in 21.09 seconds: the same slab path reopens across three cycles while all 99 receipts remain alive and validate after the final close. Default local collection skips without initializing CUDA. |
| RAM-pressure demotion | Both H100s pass the 24 MiB RAM-pressure scenario through the existing RAM-to-GPU-to-GDS path. |
| Healthy member DMA | Traced 20 producer-only SRAID writes: member PRPs addressed 20 MiB data and 10 MiB P in the originating H100 packing windows. |
| Always On journal policy | Full and partial writes passed on both H100s (512/514 producer-P stripes checked); all 20/30 writes used the GPU queue with producer-only metadata. Original Degrade Only policy restored. |
| Controller-staging copy | A forced-route diagnostic on healthy RAID5 passed eight concurrent operations; peer reads used controller staging, controller-local reads remained direct. This is not degraded-array reconstruction qualification. |

The matching staged core/driver build is `2.1.0-20261211.gf3bc5351`, rebuilt
from Graid `f3bc5351166b37576fd45ac35eac955edd17c095` plus IPC version 4. The tested
final SO SHA-256 is
`04dd92773dff01260c35483cf8ee140463ca68ca3f324da8a60b69b2d36aaff8`.
Member/journal traces used the earlier SO
`292410e4eec66b688542a6d9b73f36453906e16586a3d4bf6eacf3c7919dce5d`.
The final change releases drained slab descriptors at close; the IO path is
unchanged. The earlier artifact remains saved as
`libgraid_gds.before-reopen.so.1.0.0` on the node.
Hardware logs and traces are under `/root/graid-native-l1-20261211` on the node.

The same-path receipt-lifetime regression was run before and after that final
change. On the earlier SO, cycle zero completed but reopening the slab with its
33 receipts still alive failed with `EWOULDBLOCK` (errno 11). Native close now
releases the drained file lock, status descriptor, and file descriptor without
waiting for receipt destruction. The final run opens the same path in three
cycles and validates all 99 receipts after the last close. Red/green logs are
`python-test/pytest-reopen.s0ZBqL/red.log` and `green.log` under the node's
hardware evidence directory.

These results establish the exercised logical readback, integration, ordering,
and resource-lifetime paths. They do not establish raw-media parity contents,
RAID6 hardware behavior, journal recovery after power loss, an inference
performance comparison, or transparent
recovery of an already in-flight array-state transition.

The initial prototype's loaded-driver `REGISTER_AIO_SLOT`/`ENOTTY` result was a
compatibility finding from the earlier stack, not the current implementation
status. Current integration uses matching native/core/driver artifacts. Do not
reuse early prototype enqueue timings as a performance result for this stack.

The superseded same-stream read-ahead experiment was qualified on **one controller
H100** only. It passed all 768 matched RETRIEVEs, but averaged 60.200 ms at C1
and 137.268 ms at C4, versus 41.623/79.083 ms before read-ahead. A separate trace
reached 43 native read AIOs in flight (11–14 per caller stream). The older
both-H100 evidence above does not qualify the new read-ahead peer paths.
[Detailed read-ahead results and limits](graid-appendix.md#same-stream-read-ahead-qualification-2026-12-11)
include the extra GPU copy and increased GPU-queue routing. The installed serving
SO was not replaced.

## Independent direct-read qualification (2026-12-12)

Healthy reads now DMA into caller-reserved LMCache workspace ranges, without
owned read payload windows or healthy copyback. The one-controller-H100 MPS run
passed all 768 timed RETRIEVEs and an additional eight-request profile. AIO target
translation matched all 176 profiled reads to caller GPU ranges; peak native
AIO was 73, with 17-20 per caller stream. Final mean latency was 58.973 ms at C1
and 135.073 ms at C4, versus matched serialized-baseline 40.694/85.032 ms.
Higher GPU fallback remains a performance limitation. Neither two-GPU/degraded
hardware nor a speedup is established by this run. Installed serving artifacts
were unchanged; original Graid/MPS, A2, scada and mounts remained intact.
[Full direct-read results](graid-appendix.md#independent-direct-read-qualification-2026-12-12)
include per-round variability, byte accounting, routing, ownership checks and limits.

## SRAID queue/routing port qualification (2026-12-12)

The kernel queue/routing port retains the existing SIO fixes and leaves native
SO f973/Python/common GDS APIs unchanged. The actual node has 3,072 software
slots (96 queues x 32), 24 fast queues per Phison PD and CPU-based routing
instead of the old five-second GPU holdoff. Matched three-round means improved
from 56.773 to 16.674 ms at C1 and 137.039 to 57.621 ms at C4; all 768 timed
requests passed checksum/full-hit checks. The separate trace again matched all
176 AIO targets to caller workspaces. Four resource-admission fallback messages
occurred in C4 round one; no data validation failed. Graid/MPS and the original
mount remain online with A2/scada/kvcache unchanged. This is a one-H100 healthy
RAID5 test runtime, with unchanged DEBUG core build mode; broader hardware and
Release-core qualification remain open.
[Detailed queue port results](graid-appendix.md#sraid-queue-port-qualification-2026-12-12).

## Remaining qualification

1. Qualify independent direct reads on the peer H100 and stable-degraded hardware.
   Run RAID6 hardware P/Q and logical-neighbor preservation scenarios with
   matching artifacts; implementation and CPU checks alone are insufficient.
2. Exercise optimal-to-degraded and other generation/status transitions under
   load, verifying terminal failure/quarantine and retained ownership. The
   supported behavior remains fail closed, not transparent in-flight recovery.
3. Inspect raw-media P/PQ and journal/member ordering through an appropriate
   authorized parity check. Logical readback alone does not prove these details.
4. Profile residual C4 resource/CPU-based fallback after the qualified SRAID
   queue port, and repeat with a matched Release-core build before making
   production-performance claims. Measure the current stack against disk-only `fs_native` with the planned
   64-prompt, concurrency-four workload, including latency, throughput, actual
   AIO concurrency, queue depth, and GPU/resource usage.
5. Expand ordinary allocator, shutdown/fault, and long-running resource-pressure
   qualification beyond the tested H100/MPS configuration. Cross-node P2P work
   remains deferred.

Keep native, core, driver, Python-head identity and test commands together when
recording new evidence. Preserve the A2 service, `scada_*` containers, existing
Graid/MPS services, and unrelated `/mnt/kvcache` data during qualification.

## Documentation validation

A clean strict Sphinx build (`make -C docs html SPHINXOPTS="-W --keep-going"`)
generates HTML but fails on the same 20 baseline warnings: duplicate labels and
unreachable external inventories. None point to the changed Graid documents or
`mp/configuration.rst`. Python lint/format/import checks and focused adapter
type checking pass.
