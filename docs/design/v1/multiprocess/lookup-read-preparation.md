# GPU read preparation between LOOKUP and RETRIEVE

`read_preparation.py` is an optional MP control plane for preparing locked storage
hits in reserved GPU workspaces. It does not change the common L1 GDS interface
or turn a transient workspace into a persistent cache tier. The optional
[shared workspace](gds-workspace.md) puts GPU admission and consumer fences
in MP. The storage backend owns native IO and its completion receipts.

LOOKUP submits the final retained object keys, request generation, model/world,
L1 owners and original deadline. A shared pool reserves destinations for the request before submission.
Temporary pressure rolls back reservations and keeps status pending. Oversized
requests keep the full hit length and stream the tail at RETRIEVE.
The service acquires exact allocation IO pins
before asking a platform provider to prepare each object. RETRIEVE claims matching
keys and scatters from the returned workspace; prepared objects skip ordinary
storage reads. Resource pressure leaves unprepared objects on the existing path.

Rank registration uses explicit STORE/RETRIEVE worker IDs. Matching an object
requires the canonical `ObjectKey.ComputeKVRank` packed identity, not a comparison
of its integer `kv_rank` with the plain worker ID. Replicated objects are prepared
on their representative rank; other consuming replicas retain ordinary reads.
Unknown or ambiguous GPU placement skips preparation.

The source target and any compatible consumer registration remain owned until
native storage and final scatter retire. Cancel, session expiry and lock release
stop unclaimed work without releasing accepted DMA. Unregister closes admission
before collecting reads; it waits for ongoing publication and physical retirement.
The service saves the storage result before releasing the native receipt so
terminal callbacks can still validate it. Uncertain cleanup retains ownership.
The GPU module checks registration identity after draining, so a stale cleanup
cannot remove a newer registration with the same instance ID.

`ReadPreparationTarget` and `ReadPreparationBackend` are optional capabilities.
The shared CUDA provider uses standard `GDSContext.transfer_async` and
requires no `ReadPreparationBackend` factory. The original CUDA provider
translates `MemoryObj` into a native slab range when no shared budget is
configured. General lookup and transfer code contain no backend-name checks
or filesystem offsets. Unsupported
providers retain normal LOOKUP and RETRIEVE behavior. The EventBus remains optional
telemetry and is never an ownership signal.

See [the Graid preparation contract](../gpu_connector/gds_backends/graid-lookup-prefetch.md)
for signatures, resource budgets, sequence diagram and validation evidence.
