# SPDX-License-Identifier: Apache-2.0
"""P2PController: peer discovery, adapter lifecycle, lookup and write serving."""

# Standard
from contextlib import ExitStack
from dataclasses import dataclass
from enum import Enum
from functools import partial
import secrets
import threading
import time

# Third Party
import httpx

# First Party
from lmcache.logging import init_logger
from lmcache.v1.common.transfer_channel.api import TransferChannelAddress
from lmcache.v1.distributed.api import (
    MemoryLayoutDesc,
    MemoryResidency,
    MemorySegment,
    MemoryTags,
    ObjectKey,
)
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.internal_api import L1IOPin, L1ManagerInterface
from lmcache.v1.distributed.l2_adapters.p2p_l2_adapter import P2PL2AdapterConfig
from lmcache.v1.distributed.transfer_channel import (
    delete_transfer_channel_context,
    initialize_transfer_channel_context,
)
from lmcache.v1.mp_observability.event import Event, EventType
from lmcache.v1.mp_observability.event_bus import get_event_bus
from lmcache.v1.mp_observability.otel_init import register_gauge
from lmcache.v1.multiprocess.config import CoordinatorConfig, P2PConfig
from lmcache.v1.multiprocess.engine_context import MPCacheServerContext
from lmcache.v1.multiprocess.engine_module import (
    DiscoverableModule,
    EngineModule,
    ModuleBuildContext,
)
from lmcache.v1.multiprocess.request_handler import HandlerType, request_handler
from lmcache.v1.periodic_thread import (
    PeriodicThread,
    ThreadLevel,
    ThreadRunSummary,
    create_periodic_thread,
)

logger = init_logger(__name__)

# Sentinel address for keys that were not found (or fell past the L1 prefix).
_INVALID_ADDRESS = TransferChannelAddress(offset=-1, size=0)

# Consecutive missed polls a peer may be absent before its adapter is removed.
_MAX_MISSES = 3

# The L1 registered with the transfer channel: the one peers read and write.
_P2P_L1_TAGS = MemoryTags(segment=MemorySegment.DRAM, residency=MemoryResidency.LOCAL)

# L1 writer tag of objects a peer writes into this instance.
_P2P_WRITE_TAG = "p2p"


_MAX_PINNED_LEASES = 1024


class _P2PState(Enum):
    """Registration state of this instance as seen by the coordinator."""

    REGISTERED = "registered"
    DISCONNECTED = "disconnected"
    UNREGISTERED = "unregistered"


@dataclass
class _PeerInstance:
    """A peer's P2P-relevant connection info parsed from ``GET /instances``."""

    instance_id: str
    ip: str
    p2p_advertised_url: str
    mq_port: int


@dataclass
class _PeerAdapter:
    """Bookkeeping for a P2P L2 adapter created for a single peer."""

    adapter_id: int
    ip: str
    p2p_advertised_url: str
    mq_port: int
    consecutive_misses: int = 0


@dataclass
class _P2PLookupJob:
    addresses: list[TransferChannelAddress]
    """RAM addresses in the original flat request order."""

    pins: dict[ObjectKey, L1IOPin]
    queried: bool
    pin_sizes: dict[ObjectKey, int]

    submitted_at: float
    """ ``time.monotonic()`` when the lookup was submitted; a job older than
    the lookup timeout is treated as abandoned by its requester """

    @property
    def pin_bytes(self) -> int:
        """Return current physical bytes charged to this source lease."""
        return sum(self.pin_sizes.values())


class P2PController(DiscoverableModule):
    """Serves peers' lookup and write requests and keeps one L2 adapter per peer.

    P2P is enabled when ``p2p_config`` carries an advertise URL; otherwise the
    controller only answers the peer RPCs.

    Args:
        ctx: Shared engine context providing the storage manager and friends.
        p2p_config: Peer-to-peer configuration; inert when its advertise URL is
            empty.
        coordinator_config: Coordinator connection used for peer discovery.
        instance_id: Stable id of this instance, used to exclude itself from the
            discovered peer set.
    """

    module_name = "p2p_controller"
    rpc_service = "p2p"

    @classmethod
    def create(cls, build_ctx: ModuleBuildContext) -> EngineModule | None:
        """Build the controller; it applies to every configuration."""
        return cls(
            build_ctx.engine_context,
            build_ctx.mp_config.p2p_config,
            build_ctx.coordinator_config,
            build_ctx.mp_config.instance_id,
        )

    def __init__(
        self,
        ctx: MPCacheServerContext,
        p2p_config: P2PConfig,
        coordinator_config: CoordinatorConfig,
        instance_id: str,
    ) -> None:
        if ctx.storage_manager.hierarchy_enabled and p2p_config.enable_write:
            raise ValueError("Hierarchy peers do not support peer writes")
        self._ctx = ctx
        self._p2p_config = p2p_config
        self._instance_id = instance_id
        self._next_task_id = 0
        self._jobs: dict[int, _P2PLookupJob] = {}
        self._job_lock = threading.Lock()
        # Last abandoned-job scan time; unlocked, as a race only adds a scan.
        self._last_drop_time = time.monotonic()

        # Orchestration state (guarded by _orch_lock; written only by the poll
        # thread, read by report_status).
        self._orch_lock = threading.Lock()
        self._state = _P2PState.UNREGISTERED
        self._adapters: dict[str, _PeerAdapter] = {}

        self._instances_url = ""
        self._http_client: httpx.Client | None = None
        self._poll_thread: PeriodicThread | None = None

        if p2p_config.enabled:
            self._start_orchestration(coordinator_config)

        self._setup_metrics()

    def _start_orchestration(self, coordinator_config: CoordinatorConfig) -> None:
        """Initialize the transfer channel and start the peer-poll thread.

        Args:
            coordinator_config: Coordinator connection used for peer discovery.

        Raises:
            ValueError: There is not exactly one local DRAM L1, or it exposes
                no registerable memory buffer.
        """
        # Peers read the L1 registered with the transfer channel: the one
        # local DRAM L1.
        try:
            l1_manager = self._ctx.storage_manager.get_l1_manager_by_tags(_P2P_L1_TAGS)
        except ValueError as e:
            raise ValueError(f"P2P requires exactly one local DRAM L1: {e}") from e
        l1_memory_desc = l1_manager.get_l1_memory_desc()
        if l1_memory_desc is None:
            raise ValueError(
                f"P2P requires a registerable L1 buffer; L1 "
                f"{l1_manager.config.tag!r} exposes none"
            )
        initialize_transfer_channel_context(
            self._p2p_config.transfer_engine,
            l1_memory_desc,
            listen_url=self._p2p_config.effective_listen_url,
            advertise_url=self._p2p_config.advertise_url,
        )
        self._instances_url = coordinator_config.url.rstrip("/") + "/instances"
        timeout = max(1.0, coordinator_config.heartbeat_interval)
        self._http_client = httpx.Client(timeout=timeout)
        self._poll_thread = create_periodic_thread(
            name="p2p-controller-thread",
            interval=coordinator_config.heartbeat_interval,
            execute_fn=self._poll_cycle,
            level=ThreadLevel.MEDIUM,
        )
        self._poll_thread.start()

    @property
    def context(self) -> MPCacheServerContext:
        """Return the shared engine context. Exposed for testing only."""
        return self._ctx

    def report_status(self) -> dict[str, object]:
        """Return module-specific status information.

        Returns:
            Dictionary with the active lookup-job count, the P2P registration
            state, and the set of connected peer instance ids.
        """
        with self._orch_lock:
            state = self._state.value
            peers = sorted(self._adapters.keys())
        with self._job_lock:
            pin_leases = sum(bool(job.pins) for job in self._jobs.values())
            pin_bytes = sum(job.pin_bytes for job in self._jobs.values() if job.pins)
        return {
            "p2p_outstanding_pin_leases": pin_leases,
            "p2p_outstanding_pin_bytes": pin_bytes,
            "active_p2p_lookup_jobs": self._active_job_count(),
            "p2p_enabled": self._p2p_config.enabled,
            "p2p_pin_protocol_version": 1,
            "p2p_state": state,
            "p2p_peer_count": len(peers),
            "p2p_peers": peers,
        }

    def close(self) -> None:
        """Stop the poll thread and release peer adapters and the channel."""
        if self._poll_thread is not None:
            self._poll_thread.stop()
            self._poll_thread = None

        for peer_id in list(self._adapters.keys()):
            self._remove_adapter(peer_id)

        if self._http_client is not None:
            self._http_client.close()
            self._http_client = None

        with self._job_lock:
            if any(job.pins for job in self._jobs.values()):
                raise RuntimeError(
                    "Cannot close P2P context with outstanding source I/O pins"
                )
        if self._p2p_config.enabled:
            delete_transfer_channel_context()

    # -----------------------------------------------------------------
    # RPC Handlers
    # -----------------------------------------------------------------

    @request_handler(HandlerType.BLOCKING)
    def p2p_lookup_and_lock(
        self,
        keys: list[ObjectKey],
        group_layout_descs: dict[int, MemoryLayoutDesc],
    ) -> int:
        """Submit a lookup and lock.

        Read-locks every L1-resident key (sparse; gaps allowed), not only
        the contiguous prefix.

        Args:
            keys: the list of object keys to look up and lock.
            group_layout_descs: memory layout of the objects, per object
                group.

        Returns:
            A unique task id (int) for querying the lookup status later.

        Raises:
            ValueError: Hierarchy sources require the scoped pinned protocol.
        """
        if self._ctx.storage_manager.hierarchy_enabled:
            raise ValueError(
                "Hierarchy sources require reservation-scoped P2P pin leases"
            )
        # Scan at most once per lookup timeout; abandoned jobs live <= 2 timeouts.
        now = time.monotonic()
        if now - self._last_drop_time >= self._p2p_config.lookup_timeout:
            self._last_drop_time = now
            self._drop_abandoned_jobs(now)
        with self._job_lock:
            if len(self._jobs) >= _MAX_PINNED_LEASES:
                return -1
            task_id = self._next_task_id
            while task_id in self._jobs:
                task_id += 1
            self._next_task_id = task_id + 1

        manager = self._ctx.storage_manager.get_l1_manager_by_tags(
            MemoryTags(MemorySegment.DRAM, MemoryResidency.LOCAL)
        )
        if any(key.object_group_id not in group_layout_descs for key in keys):
            addresses = [_INVALID_ADDRESS] * len(keys)
        else:
            memory_desc = manager.get_l1_memory_desc()
            if memory_desc is None:
                raise ValueError("Peer serving requires registered RAM")
            results = manager.reserve_read(list(dict.fromkeys(keys)))
            addresses = []
            for key in keys:
                error, obj = results[key]
                layout = group_layout_descs[key.object_group_id]
                if error != L1Error.SUCCESS or obj is None:
                    addresses.append(_INVALID_ADDRESS)
                elif (
                    obj.get_shapes() != layout.shapes
                    or obj.get_dtypes() != layout.dtypes
                    or obj.shm_offset < 0
                    or obj.shm_byte_length <= 0
                    or obj.shm_offset + obj.shm_byte_length > memory_desc.size
                ):
                    manager.finish_read([key])
                    addresses.append(_INVALID_ADDRESS)
                else:
                    addresses.append(
                        TransferChannelAddress(
                            offset=obj.shm_offset, size=obj.shm_byte_length
                        )
                    )
        with self._job_lock:
            self._jobs[task_id] = _P2PLookupJob(
                addresses=addresses,
                pins={},
                queried=False,
                pin_sizes={},
                submitted_at=time.monotonic(),
            )

        return task_id

    @request_handler(HandlerType.BLOCKING)
    def p2p_protocol_handshake(self, client_version: int) -> tuple[int, bool]:
        """Advertise reservation-scoped I/O pin protocol support.

        Args:
            client_version: Protocol version understood by the requester.

        Returns:
            Server protocol version and whether the versions are compatible.
        """
        return 1, client_version == 1

    @request_handler(HandlerType.BLOCKING)
    def p2p_lookup_and_pin(
        self,
        keys: list[ObjectKey],
        group_layout_descs: dict[int, MemoryLayoutDesc],
    ) -> int:
        """Reserve RAM allocations until reservation-scoped explicit release.

        Args:
            keys: Flat keys in request order, allowing unequal object groups.
            group_layout_descs: Expected layout of each requested object group.

        Returns:
            Opaque positive random 63-bit lease ID, or -1 at the record limit.
            IDs are not monotonic and active collisions are retried. Missing,
            incompatible,
            or over-limit objects have invalid addresses in the query result.
        """
        manager = self._ctx.storage_manager.get_l1_manager_by_tags(
            MemoryTags(MemorySegment.DRAM, MemoryResidency.LOCAL)
        )
        now = time.monotonic()
        self._drop_abandoned_jobs(now)
        with self._job_lock:
            if len(self._jobs) >= _MAX_PINNED_LEASES:
                return -1
            task_id = secrets.randbits(63)
            while task_id == 0 or task_id in self._jobs:
                task_id = secrets.randbits(63)
            pins: dict[ObjectKey, L1IOPin] = {}
            pin_bytes = 0
            pin_sizes: dict[ObjectKey, int] = {}
            existing_pin_bytes = sum(job.pin_bytes for job in self._jobs.values())
            addresses = [_INVALID_ADDRESS] * len(keys)
            if sum(
                bool(job.pins) for job in self._jobs.values()
            ) < _MAX_PINNED_LEASES and all(
                key.object_group_id in group_layout_descs for key in keys
            ):
                unique_keys = list(dict.fromkeys(keys))
                memory_desc = manager.get_l1_memory_desc()
                if memory_desc is None:
                    raise ValueError("Peer serving requires registered RAM")
                results = manager.reserve_read(unique_keys)
                by_key: dict[ObjectKey, TransferChannelAddress] = {}
                successful_keys = [
                    key
                    for key, (error, _obj) in results.items()
                    if error == L1Error.SUCCESS
                ]
                try:
                    with ExitStack() as cleanup:
                        for key, (error, obj) in results.items():
                            if error != L1Error.SUCCESS or obj is None:
                                continue
                            layout = group_layout_descs[key.object_group_id]
                            if (
                                obj.get_shapes() == layout.shapes
                                and obj.get_dtypes() == layout.dtypes
                                and obj.shm_offset >= 0
                                and obj.shm_byte_length > 0
                                and obj.shm_offset + obj.shm_byte_length
                                <= memory_desc.size
                                and existing_pin_bytes
                                + pin_bytes
                                + obj.get_physical_size()
                                <= manager.get_capacity_bytes()
                            ):
                                pin = manager.acquire_io_pin(key, memory_obj=obj)
                                if pin is not None:
                                    cleanup.callback(manager.release_io_pin, pin)
                                    pins[key] = pin
                                    pin_sizes[key] = obj.get_physical_size()
                                    pin_bytes += obj.get_physical_size()
                                    by_key[key] = TransferChannelAddress(
                                        obj.shm_offset, obj.shm_byte_length
                                    )
                        cleanup.pop_all()
                finally:
                    manager.finish_read(successful_keys)
                addresses = [by_key.get(key, _INVALID_ADDRESS) for key in keys]
            self._jobs[task_id] = _P2PLookupJob(addresses, pins, False, pin_sizes, now)
        return task_id

    @request_handler(HandlerType.BLOCKING)
    def p2p_release_pins(self, task_id: int, keys: list[ObjectKey]) -> None:
        """Release only this lease's pins; repeated subset releases are harmless.

        Args:
            task_id: Lease returned by ``p2p_lookup_and_pin``.
            keys: Subset whose transfer has reached a terminal state.
        """
        manager = self._ctx.storage_manager.get_l1_manager_by_tags(
            MemoryTags(MemorySegment.DRAM, MemoryResidency.LOCAL)
        )
        with self._job_lock:
            job = self._jobs.get(task_id)
            if job is None:
                return
            for key in keys:
                pin = job.pins.pop(key, None)
                job.pin_sizes.pop(key, None)
                if pin is not None:
                    manager.release_io_pin(pin)
            if not job.pins:
                self._jobs.pop(task_id, None)

    @request_handler(HandlerType.BLOCKING)
    def p2p_query_lookup_results(
        self,
        task_id: int,
    ) -> list[TransferChannelAddress] | None:
        """Query the results of the lookup request specified by the task ID.

        Returning a list of TransferChannelAddress objects indicates when the
        lookup is completed. None indicates the lookup has not completed yet.

        The returned list will always have the same length as the number of
        keys submitted in the corresponding p2p_lookup_and_lock call. For
        objects that is not found, the corresponding TransferChannelAddress
        will have an invalid offset (negative value).

        Args:
            task_id: The unique task ID returned by p2p_lookup_and_lock.

        Returns:
            A list of TransferChannelAddress objects if the lookup is complete,
            or None if the lookup is still in progress or the result has been
            queried. (Exactly once request)
        """
        with self._job_lock:
            job = self._jobs.get(task_id)
            if job is None:
                logger.debug("P2P lookup job %d not found", task_id)
                return None
            job.queried = True
            if not job.pins:
                self._jobs.pop(task_id, None)
            return job.addresses

    @request_handler(HandlerType.BLOCKING)
    def p2p_unlock_objects(
        self,
        keys: list[ObjectKey],
    ) -> None:
        """Unlock the specified object keys.

        Args:
            keys: the list of object keys to unlock.

        Raises:
            ValueError: Hierarchy sources reject unscoped key-only releases.
        """
        if self._ctx.storage_manager.hierarchy_enabled:
            raise ValueError(
                "Hierarchy sources require reservation-scoped P2P pin releases"
            )
        if not keys:
            return
        manager = self._ctx.storage_manager.get_l1_manager_by_tags(
            MemoryTags(MemorySegment.DRAM, MemoryResidency.LOCAL)
        )
        manager.finish_read(keys)

    @request_handler(HandlerType.BLOCKING)
    def p2p_reserve_write(
        self,
        keys: list[ObjectKey],
        layout_desc: MemoryLayoutDesc,
    ) -> list[TransferChannelAddress]:
        """Reserve a write buffer per key in the L1 that peers transfer into.

        Args:
            keys: Keys the requester wants to write.
            layout_desc: Memory layout of each object.

        Returns:
            Exactly one address per key, in request order. A valid address
            is a buffer of ``layout_desc``'s size reserved for that key. An
            invalid address means nothing was reserved for it: the L1 is out
            of memory, the key is already resident here, or another peer
            write of the key is in progress.
        """
        if self._ctx.storage_manager.hierarchy_enabled:
            raise ValueError("Hierarchy sources do not support peer writes")
        results = self._p2p_write_l1().reserve_write(
            keys,
            is_temporary=[False] * len(keys),
            layout_desc=layout_desc,
            tag=_P2P_WRITE_TAG,
        )
        addresses: list[TransferChannelAddress] = []
        oom_keys: list[ObjectKey] = []
        for key in keys:
            err, obj = results[key]
            if obj is None:
                addresses.append(_INVALID_ADDRESS)
                if err == L1Error.OUT_OF_MEMORY:
                    oom_keys.append(key)
                continue
            addresses.append(
                TransferChannelAddress(offset=obj.shm_offset, size=obj.shm_byte_length)
            )
        if oom_keys:
            get_event_bus().publish(
                Event(
                    event_type=EventType.L1_ALLOCATION_FAILED,
                    metadata={"during": "p2p_store", "keys": oom_keys},
                )
            )
        return addresses

    @request_handler(HandlerType.BLOCKING)
    def p2p_finish_write(
        self,
        keys: list[ObjectKey],
        succeeded: list[bool],
    ) -> list[bool]:
        """Commit or discard reservations made by ``p2p_reserve_write``.

        Args:
            keys: Keys that got a valid address from ``p2p_reserve_write``.
            succeeded: Parallel to ``keys``: whether the requester's write of
                that key completed. ``True`` commits the reservation, so the
                object becomes readable here. ``False`` discards it and frees
                its memory; the object never becomes readable.

        Returns:
            Exactly one flag per key, in request order: ``True`` iff the key
            was committed, so it is resident here when this call returns. It
            is ``False`` for every key passed with ``succeeded=False``, and
            for a key passed with ``succeeded=True`` that has no live
            reservation (never reserved, or expired with the L1 write TTL).

        Raises:
            ValueError: If ``keys`` and ``succeeded`` differ in length.
        """
        if self._ctx.storage_manager.hierarchy_enabled:
            raise ValueError("Hierarchy sources do not support peer writes")
        written: list[ObjectKey] = []
        failed: list[ObjectKey] = []
        for key, ok in zip(keys, succeeded, strict=True):
            (written if ok else failed).append(key)

        l1_manager = self._p2p_write_l1()
        commit_results = l1_manager.finish_write(written, tag=_P2P_WRITE_TAG)
        l1_manager.finish_write_and_delete(failed, tag=_P2P_WRITE_TAG)
        return [
            ok and commit_results[key] == L1Error.SUCCESS
            for key, ok in zip(keys, succeeded, strict=True)
        ]

    # -----------------------------------------------------------------
    # Internal helpers
    # -----------------------------------------------------------------

    def _p2p_write_l1(self) -> L1ManagerInterface:
        """Return the L1 that peers write into.

        Raises:
            ValueError: There is not exactly one local DRAM L1.
        """
        # TODO(ApostaC): go through StorageManager once it can reserve in an
        # L1 chosen by memory tags, discard a reservation without admitting
        # it, and report per-key commit results.
        return self._ctx.storage_manager.get_l1_manager_by_tags(_P2P_L1_TAGS)

    def _drop_abandoned_jobs(self, now: float) -> None:
        """Drop finished jobs older than the lookup timeout, draining results.

        Args:
            now: ``time.monotonic()`` at the call; jobs submitted more than
                one lookup timeout before it are abandoned.

        Note:
            Read locks are left to the L1 read TTL; unlocking after expiry
            could release a later reader's lock.
        """
        cutoff = now - self._p2p_config.lookup_timeout
        with self._job_lock:
            stale = [
                task_id
                for task_id, job in self._jobs.items()
                if job.submitted_at < cutoff and not (job.pins and job.queried)
            ]
            jobs = [(task_id, self._jobs.pop(task_id)) for task_id in stale]
        manager = self._ctx.storage_manager.get_l1_manager_by_tags(
            MemoryTags(MemorySegment.DRAM, MemoryResidency.LOCAL)
        )
        for _task_id, job in jobs:
            for pin in job.pins.values():
                manager.release_io_pin(pin)
        if jobs:
            logger.debug("Dropped %d abandoned P2P lookup jobs", len(jobs))

    # -----------------------------------------------------------------
    # Orchestration (poll thread)
    # -----------------------------------------------------------------

    def _poll_cycle(self) -> ThreadRunSummary:
        """Run one discovery cycle: poll the coordinator and reconcile adapters.

        Returns:
            A summary of the cycle's resulting state and adapter changes.
        """
        try:
            instances = self._fetch_instances()
        except httpx.TimeoutException:
            return self._apply_state(_P2PState.DISCONNECTED, {})
        except (httpx.HTTPError, ValueError) as e:
            logger.warning("P2P instance discovery failed: %s", e)
            return self._apply_state(_P2PState.UNREGISTERED, {})
        except Exception:
            logger.exception("Unexpected error during P2P instance discovery")
            return self._apply_state(_P2PState.UNREGISTERED, {})

        if not self._is_self_registered(instances):
            return self._apply_state(_P2PState.UNREGISTERED, {})

        upstream = {
            inst.instance_id: inst
            for inst in instances
            if inst.instance_id != self._instance_id
            and inst.p2p_advertised_url
            and inst.ip
            and inst.mq_port
        }
        return self._apply_state(_P2PState.REGISTERED, upstream)

    def _fetch_instances(self) -> list[_PeerInstance]:
        """Fetch and parse the coordinator's active-instance list.

        Returns:
            The parsed peer instances.

        Raises:
            httpx.HTTPError: If the request fails or returns a non-2xx status.
            ValueError: If the response body is not the expected shape.
        """
        assert self._http_client is not None
        response = self._http_client.get(self._instances_url)
        response.raise_for_status()
        body = response.json()
        if not isinstance(body, dict) or not isinstance(body.get("instances"), list):
            raise ValueError("malformed /instances response")
        instances: list[_PeerInstance] = []
        for raw in body["instances"]:
            instance_id = raw.get("instance_id", "")
            if not instance_id:
                continue
            instances.append(
                _PeerInstance(
                    instance_id=instance_id,
                    ip=raw.get("ip", ""),
                    p2p_advertised_url=raw.get("p2p_advertised_url", ""),
                    mq_port=int(raw.get("mq_port", 0) or 0),
                )
            )
        return instances

    def _is_self_registered(self, instances: list[_PeerInstance]) -> bool:
        """Return whether this instance appears in ``instances`` with our URL.

        Args:
            instances: The peer instances parsed from the coordinator.

        Returns:
            ``True`` if our instance id is present and advertises our URL.
        """
        return any(
            inst.instance_id == self._instance_id
            and inst.p2p_advertised_url == self._p2p_config.advertise_url
            for inst in instances
        )

    def _apply_state(
        self,
        state: _P2PState,
        upstream: dict[str, _PeerInstance],
    ) -> ThreadRunSummary:
        """Record the new state and reconcile adapters against ``upstream``.

        Args:
            state: The registration state derived from this cycle.
            upstream: Peer instances to maintain adapters for (empty unless
                registered).

        Returns:
            A summary describing the state and adapter changes this cycle.
        """
        with self._orch_lock:
            self._state = state
        added, removed = self._reconcile(upstream)
        return ThreadRunSummary(
            success=True,
            message=(
                f"state={state.value} peers={len(upstream)} "
                f"added={added} removed={removed}"
            ),
        )

    def _reconcile(self, upstream: dict[str, _PeerInstance]) -> tuple[int, int]:
        """Bring the local peer adapters in line with ``upstream``.

        Args:
            upstream: The peers that should each have a live adapter.

        Returns:
            A ``(added, removed)`` count of adapter changes this cycle.
        """
        added = 0
        removed = 0
        for peer_id, inst in upstream.items():
            current = self._adapters.get(peer_id)
            if current is None:
                if self._add_adapter(inst):
                    added += 1
            elif self._peer_changed(current, inst):
                self._remove_adapter(peer_id)
                removed += 1
                if self._add_adapter(inst):
                    added += 1
            else:
                current.consecutive_misses = 0

        for peer_id in list(self._adapters.keys()):
            if peer_id in upstream:
                continue
            adapter = self._adapters[peer_id]
            adapter.consecutive_misses += 1
            if adapter.consecutive_misses > _MAX_MISSES:
                self._remove_adapter(peer_id)
                removed += 1
        return added, removed

    @staticmethod
    def _peer_changed(adapter: _PeerAdapter, inst: _PeerInstance) -> bool:
        """Return whether a peer's advertised connection info changed.

        Args:
            adapter: The currently tracked adapter for the peer.
            inst: The peer's freshly discovered info.

        Returns:
            ``True`` if any connection field differs.
        """
        return (
            adapter.p2p_advertised_url != inst.p2p_advertised_url
            or adapter.ip != inst.ip
            or adapter.mq_port != inst.mq_port
        )

    def _add_adapter(self, inst: _PeerInstance) -> bool:
        """Create and register a peer L2 adapter for ``inst``.

        Args:
            inst: The peer to connect to.

        Returns:
            ``True`` if the adapter was created and tracked.
        """
        # First Party

        config = P2PL2AdapterConfig(
            peer_mq_server_url=f"grpc://{inst.ip}:{inst.mq_port}",
            peer_transfer_channel_server_url=inst.p2p_advertised_url,
            lookup_timeout_s=self._p2p_config.lookup_timeout,
            load_timeout_s=self._p2p_config.load_timeout,
            write_enabled=self._p2p_config.enable_write,
            store_timeout_s=self._p2p_config.store_timeout,
            write_l1_usage_threshold=self._p2p_config.write_l1_usage_threshold,
            use_io_pins=self._ctx.storage_manager.hierarchy_enabled,
        )
        try:
            adapter_id = self._ctx.storage_manager.add_l2_adapter(config)
        except Exception:
            logger.exception("Failed to add P2P adapter for peer %s", inst.instance_id)
            return False
        with self._orch_lock:
            self._adapters[inst.instance_id] = _PeerAdapter(
                adapter_id=adapter_id,
                ip=inst.ip,
                p2p_advertised_url=inst.p2p_advertised_url,
                mq_port=inst.mq_port,
            )
        logger.debug(
            "Added P2P adapter %d for peer %s (%s)",
            adapter_id,
            inst.instance_id,
            inst.p2p_advertised_url,
        )
        return True

    def _remove_adapter(self, peer_id: str) -> None:
        """Drain and remove the peer L2 adapter for ``peer_id``.

        Args:
            peer_id: Instance id of the peer whose adapter to remove.
        """
        with self._orch_lock:
            adapter = self._adapters.pop(peer_id, None)
        if adapter is None:
            return
        try:
            self._ctx.storage_manager.delete_l2_adapter(adapter.adapter_id)
        except Exception:
            logger.exception("Failed to remove P2P adapter for peer %s", peer_id)
            return
        logger.debug("Removed P2P adapter for peer %s", peer_id)

    def _active_job_count(self) -> int:
        """Return the number of active P2P lookup jobs (thread-safe)."""
        with self._job_lock:
            return len(self._jobs)

    def _setup_metrics(self) -> None:
        """Register OTel observable gauges for P2P controller metrics."""
        _gauge = partial(register_gauge, "lmcache.mp_server")
        _gauge(
            "lmcache_mp.active_p2p_lookup_jobs",
            "Number of active P2P lookup jobs",
            self._active_job_count,
        )
