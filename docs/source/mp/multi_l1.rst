.. _mp-local-hierarchy:

Multiple L1 Managers
====================

The MP server can serve KV objects from independently configured DRAM,
Device-DAX, and GDS L1 managers. Each manager has its own capacity, eviction
controller, and store controller. Each L2 adapter is bound to one L1 chosen
automatically from the managers' memory types.

Configuration
-------------

Repeat ``--l1-manager`` in write-placement order. Each JSON object requires
``type``, a unique non-empty ``tag``, and ``size_gb`` (GiB). The types are
``DRAM``, ``DEVDAX``, ``GDS``, and ``SHADOW``, which takes no ``size_gb``.
The ``_default`` tag is reserved for DRAM in this interface.

For example, use a dedicated Device-DAX device and a GDS-capable directory:

.. code-block:: bash

   lmcache server --chunk-size 256 --eviction-policy LRU \
       --l1-manager '{"type":"DRAM","tag":"_default","size_gb":8}' \
       --l1-manager '{"type":"DEVDAX","tag":"dax","size_gb":16,"path":"/dev/dax0.0"}' \
       --l1-manager '{"type":"GDS","tag":"gds","size_gb":32,"path":"/mnt/nvme/lmcache"}' \
       --l2-adapter '{"type":"fs","base_path":"/mnt/archive/lmcache"}'

For an end-to-end CXL / Device-DAX deployment walkthrough see
:ref:`mp-devdax-l1`.
A Device-DAX L1 in this interface has no implicit DRAM pool. Its size applies
to the mapped device. Use dedicated, physically disjoint regions: different
Device-DAX paths can alias the same CXL memory. Independent managers must not
write those aliases concurrently. GDS uses
an ephemeral slab that is cleared at initialization; it does not restore
cached objects after a server restart.

Use these combinations of ``--l1-manager`` arguments for the six profiles:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Profile
     - Managers in placement order
   * - DRAM only
     - ``DRAM``
   * - GDS only
     - ``GDS``
   * - Device-DAX only
     - ``DEVDAX``
   * - DRAM + GDS
     - ``DRAM``, ``GDS``
   * - DRAM + Device-DAX
     - ``DRAM``, ``DEVDAX``
   * - DRAM + Device-DAX + GDS
     - ``DRAM``, ``DEVDAX``, ``GDS``

Common optional JSON fields are ``align_bytes`` (4096),
``read_ttl_seconds`` (300), ``write_ttl_seconds`` (600), and ``eviction``.
Alignment must be a positive power of two; GDS requires at least 4096 bytes.
TTLs must be positive integers. Unknown fields are rejected.

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Type
     - Backend fields
   * - ``DRAM``
     - ``use_lazy`` (true), ``init_size_gb`` (20, capped at capacity),
       ``shm_name`` (empty), ``use_hugepages`` (false), ``mlock`` (false,
       see :doc:`configuration`). Shared memory and
       hugepages require eager allocation. Shared-memory names must be unique.
   * - ``DEVDAX``
     - Required ``path``; optional ``offset_gb`` (0), the offset into the
       device where the mapping starts, so several servers can share one
       device with disjoint ranges. The allocator checks that the range fits
       the device and that the offset is page aligned.
   * - ``GDS``
     - Required ``path``. Optional ``backend`` (``auto``), ``direct_io`` (true),
       and ``backend_config`` (a JSON object for the selected backend).
       See :doc:`configuration` for backend requirements and location semantics.
   * - ``SHADOW``
     - Required ``segment`` (``dram``, ``cxl`` or ``gds``): an index of a
       peer's KV bytes served in place by a borrowing L2 adapter, such as
       GPU-direct P2P (see :doc:`p2p`). It owns no memory, so it takes no
       ``size_gb`` or ``eviction``, costs nothing while no borrower is
       attached, and cannot be the first manager, which receives the
       engine's writes.

For an optional index of borrowed CXL bytes, add a ``SHADOW`` entry after
an L1 that owns memory:

.. code-block:: bash

   lmcache server --chunk-size 256 --eviction-policy LRU \
       --l1-manager '{"type":"DRAM","tag":"_default","size_gb":8}' \
       --l1-manager '{"type":"SHADOW","tag":"cxl-views","segment":"cxl"}'

This configures the index only. It does not map a Device-DAX region or discover
peer objects; a borrowing L2 adapter must bind views and leases through the
``(CXL, SHADOW)`` affinity. A ``DEVDAX`` entry remains a separate owner.
Shadow entries report zero local memory usage and capacity, so they do not
double-count the borrowed bytes in status or Prometheus metrics.

The global eviction flags supply defaults. Override them per manager with,
for example, ``"eviction":{"eviction_policy":"LRU","trigger_watermark":0.9,
"eviction_ratio":0.1}``. Without global defaults each manager must specify
an eviction policy. ``noop`` is useful for controlled placement tests; an LRU
manager may free space before a later write would otherwise fail.

Legacy single-L1 flags, including ``--l1-size-gb``, remain supported. Do not
combine ``--l1-manager`` with legacy capacity or backend-selection flags.
Python callers can use ``DRAML1ManagerConfig``, ``DevDaxL1ManagerConfig``,
``GDSL1ManagerConfig`` and ``ShadowL1ManagerConfig``; their ``from_dict``
methods implement the JSON schema.

Opt-in RAM → GDS → P2P hierarchy
----------------------------------------------------------------

The ordinary multi-L1 configuration above uses a write policy to choose one
manager. Add ``--local-hierarchy`` to enable RAM-first placement with GDS
fallback and local-first peer retrieval. This mode requires **exactly two**
``--l1-manager`` entries, **DRAM first and GDS second**, whose tags match the
hierarchy JSON. Set ``--supported-transfer-mode lmcache_driven`` explicitly;
``engine_driven`` and ``auto`` are rejected for this mode because their
engine-driven transfer path cannot access GDS objects.

Use the default engine (``--engine-type default``). CacheBlend, non-peer L2
adapters, and serialization wrappers are not supported by this initial
hierarchy implementation and fail explicitly at startup or adapter addition.

For example, on each node, replace ``<NODE_IP>`` with its routable address:

.. code-block:: bash

   lmcache server --host 0.0.0.0 --port 5555 --http-port 8080 \
       --supported-transfer-mode lmcache_driven --eviction-policy LRU \
       --l1-manager '{"type":"DRAM","tag":"ram","size_gb":16,"use_lazy":false,"align_bytes":65536}' \
       --l1-manager '{"type":"GDS","tag":"gds","size_gb":128,"path":"/mnt/nvme/lmcache","backend":"auto"}' \
       --local-hierarchy '{"ram_tag":"ram","gds_tag":"gds","p2p_receive_reserve_gb":2,"demotion":false}' \
       --coordinator-url http://10.0.0.1:9300 \
       --coordinator-advertise-ip <NODE_IP> \
       --p2p-advertise-url <NODE_IP>:8500

Start the coordinator with ``lmcache coordinator --host 0.0.0.0 --port 9300``.
See :doc:`p2p` for peer networking and engine connector setup. The coordinator
and P2P flags can be omitted for a local RAM/GDS hierarchy without peers.

``"backend":"auto"`` selects the platform's GDS backend. For uGDS, replace
only the GDS manager entry with a raw device entry, for example:

.. code-block:: bash

   --l1-manager '{"type":"GDS","tag":"gds","size_gb":128,"path":"/dev/ugds_drv0","backend":"ugds"}'

The uGDS device must be dedicated to this slab and at least as large as
``size_gb``; it is not a filesystem directory. Backend libraries and driver
requirements still apply; see :doc:`configuration` under *GDS L1 Tier*.

The hierarchy JSON requires ``ram_tag``, ``gds_tag``, and
``p2p_receive_reserve_gb``; ``demotion`` defaults to ``false``. The reserve is
in GiB, is part of the configured RAM capacity, and must be smaller than that
capacity. P2P requires a positive reserve; a hierarchy without P2P may use
zero. In the example, ordinary writes can use 14 GiB of the 16 GiB RAM pool,
leaving 2 GiB for peer receives. Physical allocations, including alignment,
consume this budget.

Writes try ordinary RAM first and then GDS when RAM cannot admit them. The
placement transaction prevents simultaneous RAM/GDS copies of the same key.
Retrieval selects local RAM, then local GDS, and asks peers only about keys
missing locally. Peer reads serve and receive through registered RAM only:
remote GDS objects are misses, and peers never recursively fetch from another
peer to answer a lookup.

Peer loads remain cached when ordinary RAM capacity is available. Loads that
need the reserved capacity are temporary until their consumers finish; the
reserve bounds all retained receive buffers, not merely one transfer batch.

GDS operations validate completed byte counts before admitting stored data or
reporting a successful read. Their request worker waits for the stream-terminal
validation callback; this does not synchronize the entire GPU, but reduces
enqueue pipelining for GDS operations. RAM-only response timing is unchanged.
A failed terminal-event or callback enqueue quarantines the affected cache
context and blocks further transfers or replacement until server recovery.

A request that cannot fit can return a partial prefix or a miss instead of
waiting for its whole batch to fit. A concurrent local arrival is used in
place of an unnecessary peer copy when it is already readable.

With ``"demotion":false`` (the default), GDS receives new writes that cannot
fit in ordinary RAM; RAM eviction discards existing objects. Set
``"demotion":true`` to preserve eligible RAM victims in GDS instead:

.. code-block:: bash

   --local-hierarchy '{"ram_tag":"ram","gds_tag":"gds","p2p_receive_reserve_gb":0,"demotion":true}'

This example needs no peer endpoints. Demotion uses the RAM manager's eviction
policy and watermark, measured against RAM capacity excluding the receive
reserve. ``noop`` and a zero eviction ratio are rejected for RAM. GDS retains
its independent eviction policy; when a destination cannot fit, demotion tries
one GDS eviction batch before backing off and retaining RAM.

With ``"backend":"graid"``, LMCache always writes directly from RAM and lets
Graid handle parity and journaling. Existing explicit
``"demotion_write_path":"host_direct"`` settings remain valid. Remove
``"demotion_write_path":"gpu_staged"`` and any nonzero
``demotion_cuda_device`` from Graid configurations before upgrading.

For other GDS backends, one background operation copies RAM through up to
16 MiB of GPU staging. The MP server defaults to visible accelerator
index zero and uses a dedicated lowest-priority stream. Objects larger than
the buffer are copied in chunks. Each chunk's completion and byte count are
checked before reuse.
This bounds staging memory, but does not guarantee foreground latency because
demand streams can share the same priority. Logical lengths must be multiples
of 4096 bytes; unaligned objects remain in RAM.

RAM remains readable during copying. Publication waits up to five seconds for
logical read reservations to finish, then either publishes GDS and retires RAM
or discards the unpublished destination and retries later. Existing physical
I/O pins delay freeing retired RAM. Failed copies preserve RAM and retry no
sooner than one second later. Unknown physical completion quarantines the
operation and its allocations; server recovery is required before reclaiming
them. Temporary receive objects are excluded from demotion. No GDS-to-RAM
promotion or restart persistence is added.

Remove ``graid_producer_parity`` from existing hierarchy JSON before upgrading.
LMCache rejects the removed field at startup. For Graid GPU-resident
foreground writes, set
``"backend_config":{"foreground_write_policy":"producer_only"}`` on the GDS
manager. Add ``"write_windows_per_rank"`` inside the same object to override
the default of 32. Set ``"read_max_bytes_in_flight"`` to a 4 KiB-aligned
byte budget to overlap native reads across objects in each rank's batch.
Zero keeps per-object reads. Staged reads are capped at 16 MiB per rank.
For a shared pin within each rank, set ``"read_workspace_bytes":167772160``
to reserve 160 MiB of that rank's GPU memory for direct restores.

Placement, affinity, and reads
------------------------------

A write policy (``StorageManagerConfig.write_policy``, default ``default``;
there is no CLI flag yet) picks one manager per key before any allocation.
Without ``--local-hierarchy``, the default policy sends every key to the
first manager in argument order. An ``OUT_OF_MEMORY`` from the selected
manager is the key's result; nothing is retried on another manager. Allocation
remains atomic within each batch. This ordinary mode does not add cross-L1
deduplication or migration.

Each L2 adapter stores from and reloads into one L1, chosen at startup:
the first ``DRAM`` manager in argument order, or the first ``DEVDAX`` manager
when there is no ``DRAM`` manager. An adapter sees completed stores from that
manager only, so objects a write policy places in Device-DAX are not
archived to ``fs``. A server whose only L1 is ``GDS`` cannot use the
existing L2 adapters and fails at startup. Runtime adapter additions follow
the same rule. The ``affinity_tag`` field of earlier releases is rejected; each
adapter's chosen L1 is logged at startup.

Lookups visit L1 managers synchronously. Prefetch selects one owner per key
and keeps that selection in the request's result. GPU completion releases
locks on those exact owners, including when another request finds a different
copy of the same key. A read or release that arrives without owners is
served by the first manager, in argument order, that holds the key
read-locked (logged as a warning). Every manager has independent read and
write locks.

Status and Prometheus
---------------------

``GET /status`` includes these fields under ``storage_manager``:

- ``l1_managers``: status keyed by L1 tag, including object/lock counts,
  staging bytes, used/allocated/configured memory, and the manager's
  ``backend`` (``dram``, ``devdax`` or ``gds``).
- ``store_controllers`` and ``l1_eviction_controllers``: controller health
  and progress keyed by tag.
- ``l1_usage``: aggregate ``[used_bytes, allocated_bytes]``. For lazy DRAM,
  allocated bytes can be below configured capacity.
- ``l1_capacity_bytes_by_backend``: configured/live capacity summed by
  ``dram``, ``devdax``, and ``gds``. Draining Device-DAX arenas are excluded.
- ``demotion``: enabled state, in-flight bytes, success/failure counts,
  retry backoff, quarantine reason, and cumulative retired RAM bytes.
  ``copy_provider`` reports the GPU device, staging allocation/capacity, and
  validated copy bytes. Current retired allocations still held by physical
  pins are reported in the corresponding ``l1_managers`` entry.

The legacy singular status fields remain available when there is one manager.
``GET /config`` includes every L1 configuration.

Prometheus exports ``lmcache_mp_l1_memory_usage_bytes``,
``lmcache_mp_l1_usage_ratio``, and ``lmcache_mp_l1_staging_bytes`` with
``l1_tag`` and ``backend`` labels. L1 read, write, and eviction counters carry
``l1_tag`` alongside existing cache-salt labels. Optional lifecycle histograms
also use ``l1_tag`` and track each manager's copy independently. Sum across
``l1_tag`` for server totals; do not sum usage ratios. Each manager has one
medium, so ``backend`` is ``dram``, ``devdax`` or ``gds``.

Limits and serving validation
-----------------------------

Only **one GDS slab per process** is supported. The native GDS libraries
register CUDA streams process-wide; adding a second slab currently conflicts
with that registration. This limit permits every profile listed above.
A successful cuFile compatibility-mode transfer does not establish native
GPUDirect DMA support; check the deployment's driver and filesystem.

L1 topology is fixed at startup. The legacy single-region descriptor,
shared-memory transfer channel, and Device-DAX hotplug API require a single
compatible L1. P2P instead requires exactly one registerable local DRAM L1;
it can coexist with a local GDS manager. Multi-L1 GPU serving uses the
existing LMCache-driven IPC transfer path. The opt-in hierarchy requires
``--supported-transfer-mode lmcache_driven``. Hybrid models additionally require their
engine's supported recurrent-state connector and matching block/chunk
geometry; see :doc:`hybrid_models`.

Direct Python consumers of a hierarchy prefetch must retain both
``PrefetchResult.l1_owners`` and ``PrefetchResult.read_deadline``. Pass the
deadline to ``read_prefetched_results`` / ``acquire_io_pins`` and
``finish_read_prefetched``. It ties read access and cleanup to the original
lookup lifetime; a delayed completion must not release another request's
newer lease after the old TTL expires. Ordinary engine callers have this
provenance recorded in their server-local session automatically.

Storage profiles alone do not qualify an engine/model/TP combination. Validate
external-cache hits after clearing engine-local prefix state, token outputs,
per-tag writes and reads, and zero remaining locks. Exercise every configured
backend under pressure, and restart the engine and server for a second run.
