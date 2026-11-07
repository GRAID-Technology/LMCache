# SPDX-License-Identifier: Apache-2.0
"""P2P L2 adapter: reads KV objects from, and optionally writes them to, a
single peer cache server.

Control RPCs are sent to the peer's P2P controller over its independent gRPC
service; located objects are pulled from the peer's L1 over the transfer
channel. With ``write_enabled`` a store reserves buffers in the peer's L1,
pushes the objects over the transfer channel and commits them. Without it a
store is a no-op. The adapter never evicts or deletes on the peer.

Because neither the RPCs nor the transfer channel expose a completion fd, the
lookup and load event fds (and the store fd when writes are enabled) are
pulsed by the ``PeriodicEventNotifier`` singleton so the controllers re-poll
periodically. A store does not wait for a pulse to act on an RPC answer: the
answer's callback moves the store on.

Thread model: the lookup / load / unlock calls all come from the single
prefetch-controller loop thread, and the store calls come from the
store-controller loop thread. The two paths share no mutable state of this
class (each owns its own task-id counter and bookkeeping dicts). With writes
enabled, the answer to a store's reservation is handled on the request
client's receive thread, so the store bookkeeping is guarded by a lock. The
request client and the transfer-channel client lock internally.
"""

# Standard
from abc import abstractmethod
from contextlib import ExitStack
from dataclasses import dataclass, field
from typing import Any
import functools
import threading
import time

# First Party
from lmcache.lmcache_native import Bitmap, PeriodicEventNotifier
from lmcache.logging import init_logger
from lmcache.v1.client.transport.errors import REQUEST_FAILURES
from lmcache.v1.common.transfer_channel.api import (
    TransferChannelAddress,
    TransferChannelUncertainError,
)
from lmcache.v1.distributed.api import (
    L1AllocationPurpose,
    MemoryLayoutDesc,
    MemoryResidency,
    MemorySegment,
    MemoryTags,
    ObjectKey,
)
from lmcache.v1.distributed.internal_api import L1MemoryDesc, L2StoreResult
from lmcache.v1.distributed.l2_adapters.base import L2AdapterInterface, L2TaskId
from lmcache.v1.distributed.l2_adapters.config import (
    L2AdapterConfigBase,
    register_l2_adapter_type,
)
from lmcache.v1.distributed.l2_adapters.factory import register_l2_adapter_factory
from lmcache.v1.distributed.p2p import P2PClient
from lmcache.v1.distributed.transfer_channel import get_transfer_channel_context
from lmcache.v1.memory_management import GDSMemoryObject, MemoryObj
from lmcache.v1.platform import HAS_EVENTFD, create_event_notifier
from lmcache.v1.transport.futures import MessagingFuture
from lmcache.v1.transport.grpc.endpoint import parse_grpc_target

logger = init_logger(__name__)

_LOOKUP_RPC_TIMEOUT_S = 3.0
_PERIODIC_NOTIFIER_INTERVAL_MS = 5
_PIN_RELEASE_RETRY_S = 0.1
_MAX_UNRESOLVED_RELEASE_ATTEMPTS = 3


@dataclass
class _LookupTask:
    keys: list[ObjectKey]
    remote_task_id: int
    deadline: float
    failed: bool = False


@dataclass
class _LoadTask:
    keys: list[ObjectKey]
    read_task_id: int
    deadline: float
    failed: bool = False
    uncertainty: str = ""


@dataclass
class _PinRelease:
    """Bounded unresolved RPCs; acknowledgment separates source and control cleanup."""

    futures: list[MessagingFuture[None]] = field(default_factory=list)
    retry_at: float = 0.0
    acknowledged: bool = False


@dataclass
class _StoreTask:
    """One store in flight; the fields set so far tell how far it got."""

    keys: list[ObjectKey]
    objects: list[MemoryObj]
    deadline: float
    reserve_future: MessagingFuture[list[TransferChannelAddress]]
    reserved_keys: list[ObjectKey] = field(default_factory=list)
    """ Keys the peer reserved a buffer for, in request order. """
    write_task_id: int | None = None
    """ Transfer-channel task writing ``reserved_keys``; set once submitted. """
    commit_future: MessagingFuture[list[bool]] | None = None
    """ Set once the peer was asked to commit a fully written task. """


class PeerL2AdapterConfigBase(L2AdapterConfigBase):
    """Fields shared by every adapter that looks up and locks keys on one peer.

    Fields:
    - peer_mq_server_url: Peer request server URL (lookup/unlock RPCs).
    - lookup_timeout_s: deadline for a lookup result before it counts as a miss.
    """

    def __init__(
        self,
        peer_mq_server_url: str,
        lookup_timeout_s: float,
        use_io_pins: bool = False,
    ) -> None:
        self.peer_mq_server_url = peer_mq_server_url
        self.lookup_timeout_s = lookup_timeout_s
        self.use_io_pins = use_io_pins


class P2PL2AdapterConfig(PeerL2AdapterConfigBase):
    """Config for the P2P L2 adapter.

    Fields:
    - peer_mq_server_url: Peer request server URL (lookup/unlock RPCs).
    - peer_transfer_channel_server_url: the peer's transfer-channel server url.
    - lookup_timeout_s: deadline for a lookup result before it counts as a miss.
    - load_timeout_s: deadline for a load before it counts as a failure.
    - write_enabled: store objects into the peer's L1; off makes stores no-ops.
    - store_timeout_s: deadline for a store before it counts as a failure.
    - write_l1_usage_threshold: used fraction of the local DRAM L1 at which
      the ``p2p`` store policy starts storing objects into this peer.
    """

    def __init__(
        self,
        peer_mq_server_url: str,
        peer_transfer_channel_server_url: str,
        lookup_timeout_s: float = 10.0,
        load_timeout_s: float = 10.0,
        write_enabled: bool = False,
        store_timeout_s: float = 10.0,
        write_l1_usage_threshold: float = 0.7,
        use_io_pins: bool = False,
    ) -> None:
        super().__init__(peer_mq_server_url, lookup_timeout_s, use_io_pins)
        self.peer_transfer_channel_server_url = peer_transfer_channel_server_url
        self.load_timeout_s = load_timeout_s
        self.write_enabled = write_enabled
        self.store_timeout_s = store_timeout_s
        self.write_l1_usage_threshold = write_l1_usage_threshold

    @classmethod
    def from_dict(cls, d: dict) -> "P2PL2AdapterConfig":
        peer_mq_server_url = d.get("peer_mq_server_url")
        if not isinstance(peer_mq_server_url, str) or not peer_mq_server_url:
            raise ValueError("peer_mq_server_url must be a non-empty string")
        parse_grpc_target(peer_mq_server_url)

        peer_tc_url = d.get("peer_transfer_channel_server_url")
        if not isinstance(peer_tc_url, str) or not peer_tc_url:
            raise ValueError(
                "peer_transfer_channel_server_url must be a non-empty string"
            )

        lookup_timeout_s = d.get("lookup_timeout_s", 10.0)
        load_timeout_s = d.get("load_timeout_s", 10.0)
        if not isinstance(lookup_timeout_s, (int, float)) or lookup_timeout_s <= 0:
            raise ValueError("lookup_timeout_s must be a positive number")
        if not isinstance(load_timeout_s, (int, float)) or load_timeout_s <= 0:
            raise ValueError("load_timeout_s must be a positive number")

        write_enabled = d.get("write_enabled", False)
        if not isinstance(write_enabled, bool):
            raise ValueError("write_enabled must be a boolean")
        store_timeout_s = d.get("store_timeout_s", 10.0)
        if not isinstance(store_timeout_s, (int, float)) or store_timeout_s <= 0:
            raise ValueError("store_timeout_s must be a positive number")
        write_l1_usage_threshold = d.get("write_l1_usage_threshold", 0.7)
        if (
            not isinstance(write_l1_usage_threshold, (int, float))
            or isinstance(write_l1_usage_threshold, bool)
            or not 0 < write_l1_usage_threshold <= 1
        ):
            raise ValueError("write_l1_usage_threshold must be a number in (0, 1]")
        use_io_pins = d.get("use_io_pins", False)
        if not isinstance(use_io_pins, bool):
            raise ValueError("use_io_pins must be a boolean")

        return cls(
            peer_mq_server_url=peer_mq_server_url,
            peer_transfer_channel_server_url=peer_tc_url,
            lookup_timeout_s=float(lookup_timeout_s),
            load_timeout_s=float(load_timeout_s),
            write_enabled=write_enabled,
            store_timeout_s=float(store_timeout_s),
            write_l1_usage_threshold=float(write_l1_usage_threshold),
            use_io_pins=use_io_pins,
        )

    @classmethod
    def help(cls) -> str:
        return (
            "P2P L2 adapter config fields:\n"
            "- peer_mq_server_url (str): peer request server URL (required)\n"
            "- peer_transfer_channel_server_url (str): the peer's transfer channel "
            "server url (required)\n"
            "- lookup_timeout_s (float): lookup result deadline in seconds "
            "(optional, default 10)\n"
            "- load_timeout_s (float): load deadline in seconds "
            "(optional, default 10)\n"
            "- write_enabled (bool): store objects into the peer's L1 "
            "(optional, default false)\n"
            "- store_timeout_s (float): store deadline in seconds "
            "(optional, default 10)\n"
            "- write_l1_usage_threshold (float): used fraction of the local "
            "DRAM L1 at which the p2p store policy stores into this peer "
            "(optional, default 0.7)"
        )


class PeerL2AdapterBase(L2AdapterInterface):
    """Shared control plane for adapters that read one peer's region.

    Owns the lookup/unlock RPC client, the event fds, and the no-op store
    path. Construction calls :meth:`_register_peer_region`; ``close`` calls
    :meth:`_unregister_peer_region` after the controllers drain reads.
    Subclasses decide how a locked lookup hit becomes readable data
    (:meth:`_process_lookup_result`) and implement the load interface: a
    copying adapter records each hit's address for a later load, while a
    lending adapter keeps the reservation and hands L1 a borrowed view of
    the peer's bytes instead of copying them.

    Constructor contract: the region hook runs inside this constructor,
    after the base state is set but before the subclass's own ``__init__``
    body, so a subclass sets every attribute its hook needs before calling
    ``super().__init__()`` and acquires nothing that needs releasing after
    it returns; a failure in the subclass after that point is not unwound
    here.

    Args:
        config: Peer RPC endpoint and lookup deadline.
    """

    def __init__(self, config: PeerL2AdapterConfigBase) -> None:
        super().__init__(max_capacity_bytes=0)
        self._config = config
        # Prefetch-loop-thread state (lookup / load).
        self._next_task_id: L2TaskId = 0
        self._lookup_tasks: dict[L2TaskId, _LookupTask] = {}
        self._leases_by_key: dict[ObjectKey, set[int]] = {}
        self._references_by_key: dict[ObjectKey, int] = {}
        self._active_reads_by_key: dict[ObjectKey, int] = {}
        self._pending_pin_releases: dict[tuple[int, ObjectKey], _PinRelease] = {}
        self._data_quarantine_reason = ""

        # Store-loop-thread state (store no-op completions).
        self._next_store_task_id: L2TaskId = 0
        self._completed_store_tasks: dict[L2TaskId, L2StoreResult] = {}

        self._closed = False
        self._control_reconnect_at = 0.0

        with ExitStack() as resources:
            self._req_client: P2PClient = P2PClient(
                config.peer_mq_server_url,
            )
            self._control_client_open = True
            resources.callback(self._close_request_client)
            if config.use_io_pins:
                version, accepted = self._req_client.p2p_protocol_handshake(1).result(
                    timeout=_LOOKUP_RPC_TIMEOUT_S
                )
                if version != 1 or not accepted:
                    raise ValueError(
                        "Peer does not support reservation-scoped I/O pins"
                    )
            self._store_efd = create_event_notifier()
            resources.callback(self._store_efd.close)
            self._lookup_efd = create_event_notifier()
            resources.callback(self._lookup_efd.close)
            self._load_efd = create_event_notifier()
            resources.callback(self._load_efd.close)

            PeriodicEventNotifier.create(
                interval_ms=_PERIODIC_NOTIFIER_INTERVAL_MS, use_eventfd=HAS_EVENTFD
            )
            notifier = PeriodicEventNotifier.get()
            if notifier is None:
                raise RuntimeError(
                    "PeriodicEventNotifier is unavailable after create()"
                )
            polled_events = [self._lookup_efd, self._load_efd]
            if self._stores_need_polling():
                polled_events.append(self._store_efd)
            for event in polled_events:
                notifier.register_fd(event.fileno())
                resources.callback(notifier.unregister_fd, event.fileno())
            self._register_peer_region()
            self._resources = resources.pop_all()

    # --------------------
    # Event Fd Interface
    # --------------------

    def get_load_allocation_purpose(self) -> L1AllocationPurpose:
        """Return the dedicated peer receive allocation intent."""
        return L1AllocationPurpose.PEER_RECEIVE

    def get_store_event_fd(self) -> int:
        return self._store_efd.fileno()

    def get_lookup_and_lock_event_fd(self) -> int:
        return self._lookup_efd.fileno()

    def get_load_event_fd(self) -> int:
        return self._load_efd.fileno()

    # --------------------
    # Store Interface (no-op here; a subclass may write to the peer)
    # --------------------

    def submit_store_task(
        self,
        keys: list[ObjectKey],
        objects: list[MemoryObj],
    ) -> L2TaskId:
        """Record a 0-byte success and signal the store fd immediately.

        This base never writes to a peer, but the store controller still
        tracks every submitted task (and the L1 read locks it reserved) until
        the result is popped. Completing the task right away lets the
        controller finalize that bookkeeping instead of leaking it.
        """
        task_id = self._next_store_task_id
        self._next_store_task_id += 1
        self._completed_store_tasks[task_id] = L2StoreResult(True, 0)
        self._store_efd.notify()
        return task_id

    def pop_completed_store_tasks(self) -> dict[L2TaskId, L2StoreResult]:
        completed = self._completed_store_tasks
        self._completed_store_tasks = {}
        return completed

    # --------------------
    # Lookup and Lock Interface
    # --------------------

    def submit_lookup_and_lock_task(
        self,
        keys: list[ObjectKey],
        group_layout_descs: dict[int, MemoryLayoutDesc],
    ) -> L2TaskId:
        task_id = self._next_task_id
        self._next_task_id += 1

        self.poll_background_tasks()
        if (
            self._closed
            or self._pending_pin_releases
            or not self._control_client_open
            or self._data_quarantine_reason
        ):
            self._lookup_tasks[task_id] = _LookupTask(
                keys=keys, remote_task_id=-1, deadline=0.0, failed=True
            )
            return task_id

        future = (
            self._req_client.p2p_lookup_and_pin(keys, group_layout_descs)
            if self._config.use_io_pins
            else self._req_client.p2p_lookup_and_lock(keys, group_layout_descs)
        )
        failed = False
        remote_task_id = -1
        try:
            remote_task_id = future.result(timeout=_LOOKUP_RPC_TIMEOUT_S)
        except TimeoutError:
            logger.warning(
                "P2P lookup submit to %s timed out; treating as a miss",
                self._config.peer_mq_server_url,
            )
            failed = True

        self._lookup_tasks[task_id] = _LookupTask(
            keys=keys,
            remote_task_id=remote_task_id,
            deadline=time.monotonic() + self._config.lookup_timeout_s,
            failed=failed or remote_task_id < 0,
        )
        return task_id

    def query_lookup_and_lock_result(self, task_id: L2TaskId) -> Bitmap | None:
        self.poll_background_tasks()
        task = self._lookup_tasks.get(task_id)
        if task is None:
            return None
        if task.failed:
            del self._lookup_tasks[task_id]
            return Bitmap(len(task.keys))
        if time.monotonic() > task.deadline:
            del self._lookup_tasks[task_id]
            if self._config.use_io_pins:
                self._queue_pin_release(task.remote_task_id, task.keys)
                self.poll_background_tasks()
            logger.warning("P2P lookup task %d timed out; treating as a miss", task_id)
            return Bitmap(len(task.keys))

        future = self._req_client.p2p_query_lookup_results(task.remote_task_id)
        try:
            addresses = future.result(timeout=_LOOKUP_RPC_TIMEOUT_S)
        except TimeoutError:
            return None

        if addresses is None:
            return None

        processed = False
        try:
            if len(addresses) != len(task.keys):
                raise ValueError("Peer lookup address length does not match its keys")
            bitmap = self._process_lookup_result(task.keys, addresses)
            if len(bitmap) != len(task.keys):
                raise ValueError("Peer lookup bitmap length does not match its keys")
            processed = True
        finally:
            if not processed and self._config.use_io_pins:
                self._queue_pin_release(task.remote_task_id, task.keys)
                self._lookup_tasks.pop(task_id)
                self.poll_background_tasks()
        if self._config.use_io_pins:
            for key in bitmap.gather(task.keys):
                self._leases_by_key.setdefault(key, set()).add(task.remote_task_id)
                self._references_by_key[key] = self._references_by_key.get(key, 0) + 1
        del self._lookup_tasks[task_id]
        return bitmap

    def submit_unlock(self, keys: list[ObjectKey]) -> None:
        if not keys:
            return
        if not self._config.use_io_pins:
            self._req_client.p2p_unlock_objects(keys)
            return
        for key in keys:
            count = self._references_by_key.get(key, 0)
            if count > 1:
                self._references_by_key[key] = count - 1
            else:
                self._references_by_key.pop(key, None)
            self._release_unused_pin(key)
        self.poll_background_tasks()

    # --------------------
    # Lifecycle / status
    # --------------------

    def close(self) -> None:
        """Unregister the drained peer region, then close shared RPC resources.

        Outstanding pinned lookups first queue scoped release acknowledgments.
        Pending cleanup or region teardown failure leaves resources owned so
        periodic cleanup or a later close can retry. Idempotent after success.
        Once the region is released the adapter counts as closed: closing the
        RPC and fd resources is attempted for every one of them, the first
        error propagates, and a retry is a no-op.
        """
        if self._closed:
            return
        if self._config.use_io_pins:
            for task in self._lookup_tasks.values():
                if task.remote_task_id >= 0:
                    self._queue_pin_release(task.remote_task_id, task.keys)
            self._lookup_tasks.clear()
        self.poll_background_tasks()
        if self._pending_pin_releases or not self._control_client_open:
            raise RuntimeError(
                "Cannot close a peer with pending pin release acknowledgments"
            )
        self._unregister_peer_region()
        self._closed = True
        self._resources.close()

    def report_status(self) -> dict[str, Any]:
        """Return health, peer endpoint, lookup count, and pending cleanup counts."""
        releases = list(self._pending_pin_releases.copy().values())
        now = time.monotonic()
        return {
            "is_healthy": not releases
            and self._control_client_open
            and not self._data_quarantine_reason,
            "data_path_quarantine_reason": self._data_quarantine_reason,
            "control_client_connected": self._control_client_open,
            "pending_pin_releases": sum(not task.acknowledged for task in releases),
            "pending_pin_release_rpcs": sum(len(task.futures) for task in releases),
            "quarantined_pin_releases": sum(
                task.acknowledged
                or (
                    len(task.futures) >= _MAX_UNRESOLVED_RELEASE_ATTEMPTS
                    and now >= task.retry_at
                )
                for task in releases
            ),
            "peer_mq_server_url": self._config.peer_mq_server_url,
            "in_flight_lookups": len(self._lookup_tasks),
        }

    def _stores_need_polling(self) -> bool:
        """Whether store completions are found by polling.

        Called once during construction. When it returns True the store event
        fd is pulsed periodically, like the lookup and load fds, so the store
        controller keeps calling ``pop_completed_store_tasks`` while stores
        are in flight. The no-op store of this class signals the fd itself
        and needs no pulse.
        """
        return False

    def poll_background_tasks(self) -> None:
        """Observe source-release acknowledgments and advance bounded retries.

        Each lease/key holds at most three unresolved control RPCs. Terminal
        failures can retry after a delay; lost responses retain their futures
        so a late acknowledgment can be observed. Once release is acknowledged,
        remaining unanswered RPCs still block admission and teardown. An idle
        control connection can be recycled to reset bounded retry slots while
        retaining every unacknowledged lease identity.
        """
        now = time.monotonic()
        if not self._control_client_open:
            if self._data_quarantine_reason:
                return
            if now < self._control_reconnect_at:
                return
            self._recycle_idle_control_client(now)
            if not self._control_client_open:
                return
        for identity, pending in list(self._pending_pin_releases.items()):
            lease_id, key = identity
            for future in list(pending.futures):
                if not future.query():
                    continue
                try:
                    future.result(timeout=0)
                except (
                    TimeoutError,
                    ConnectionError,
                    RuntimeError,
                    ValueError,
                ):
                    logger.exception(
                        "Peer pin release failed; retaining lease %d for retry",
                        lease_id,
                    )
                    pending.retry_at = min(pending.retry_at, now + _PIN_RELEASE_RETRY_S)
                else:
                    pending.acknowledged = True
                    leases = self._leases_by_key.get(key)
                    if leases is not None:
                        leases.discard(lease_id)
                        if not leases:
                            self._leases_by_key.pop(key)
                pending.futures.remove(future)
            if pending.acknowledged:
                if not pending.futures:
                    del self._pending_pin_releases[identity]
                continue
            if (
                now < pending.retry_at
                or len(pending.futures) >= _MAX_UNRESOLVED_RELEASE_ATTEMPTS
            ):
                continue
            try:
                future = self._req_client.p2p_release_pins(lease_id, [key])
            except (
                TimeoutError,
                ConnectionError,
                RuntimeError,
                ValueError,
            ):
                logger.exception(
                    "Peer pin release submission failed; retaining lease %d", lease_id
                )
                pending.retry_at = now + _PIN_RELEASE_RETRY_S
            else:
                pending.futures.append(future)
                pending.retry_at = now + _LOOKUP_RPC_TIMEOUT_S + _PIN_RELEASE_RETRY_S

        if (
            self._pending_pin_releases
            and not self._data_quarantine_reason
            and not self._lookup_tasks
            and not self._references_by_key
            and not self._active_reads_by_key
            and not self._has_pending_load_tasks()
            and all(
                (lease_id, key) in self._pending_pin_releases
                for key, leases in self._leases_by_key.items()
                for lease_id in leases
            )
            and any(
                task.acknowledged
                or (
                    len(task.futures) >= _MAX_UNRESOLVED_RELEASE_ATTEMPTS
                    and now >= task.retry_at
                )
                for task in self._pending_pin_releases.values()
            )
            and now >= self._control_reconnect_at
        ):
            self._recycle_idle_control_client(now)

    def has_pending_background_tasks(self) -> bool:
        """Return whether unresolved release acknowledgments prevent detach."""
        return bool(self._pending_pin_releases) or not self._control_client_open

    def _close_request_client(self) -> None:
        """Close the currently owned client, including a recycled replacement."""
        if self._control_client_open:
            self._req_client.close()
            self._control_client_open = False

    def _recycle_idle_control_client(self, now: float) -> None:
        """Recycle idle control bookkeeping while preserving unacknowledged leases."""
        self._control_reconnect_at = now + _PIN_RELEASE_RETRY_S
        self._close_request_client()
        for identity, pending in list(self._pending_pin_releases.items()):
            if pending.acknowledged:
                del self._pending_pin_releases[identity]
            else:
                pending.futures.clear()
                pending.retry_at = now + _PIN_RELEASE_RETRY_S
        try:
            with ExitStack() as cleanup:
                client = P2PClient(self._config.peer_mq_server_url)
                cleanup.callback(client.close)
                version, accepted = client.p2p_protocol_handshake(1).result(
                    timeout=_LOOKUP_RPC_TIMEOUT_S
                )
                if version != 1 or not accepted:
                    raise ValueError(
                        "Peer pin protocol changed during control reconnect"
                    )
                self._req_client = client
                self._control_client_open = True
                cleanup.pop_all()
        except (TimeoutError, ConnectionError, RuntimeError, ValueError):
            logger.exception("Peer control reconnect failed; retaining orphan cleanup")

    def _has_pending_load_tasks(self) -> bool:
        """Keep control recovery behind the read strategy's load completion."""
        return bool(self._active_reads_by_key)

    def _queue_pin_release(self, lease_id: int, keys: list[ObjectKey]) -> None:
        """Keep lease identity until an idempotent subset release is acknowledged."""
        for key in keys:
            self._pending_pin_releases.setdefault((lease_id, key), _PinRelease())

    def _release_unused_pin(self, key: ObjectKey) -> None:
        """Release source leases only after consumers and physical reads drain."""
        if key in self._references_by_key or self._active_reads_by_key.get(key, 0):
            return
        for lease_id in self._leases_by_key.get(key, set()):
            self._queue_pin_release(lease_id, [key])

    @abstractmethod
    def _register_peer_region(self) -> None:
        """Make the configured peer's region readable by this adapter.

        Lifecycle hook called once during construction, after the RPC client
        and event fds exist and before serving requests. The adapter owns the
        resulting region access until ``close`` calls
        :meth:`_unregister_peer_region`. If it raises, everything acquired
        before it is released and construction fails.

        Region access that is shared per peer (for example a transfer-channel
        client keyed by the peer's URL) must not be re-acquired for the same
        peer while an adapter whose close failed still holds it: that
        adapter's later successful close would release the shared access
        under the new adapter.
        """

    @abstractmethod
    def _unregister_peer_region(self) -> None:
        """Release the region access acquired by :meth:`_register_peer_region`.

        Lifecycle hook called by ``close`` after controllers stop submissions
        and drain reads. If it raises, ``close`` leaves the adapter open,
        with its RPC resources, so teardown can be retried.
        """

    @abstractmethod
    def _process_lookup_result(
        self,
        keys: list[ObjectKey],
        addresses: list[TransferChannelAddress],
    ) -> Bitmap:
        """Turn a completed lookup's addresses into a hit bitmap.

        Called once per completed lookup, before the task is forgotten. This
        is where the read strategy diverges: record the addresses for a copy
        load, or keep the reservations to lend borrowed views.

        Args:
            keys: Keys of the lookup, in request order.
            addresses: The peer's address per key; invalid for a miss.

        Returns:
            A bitmap with bit ``i`` set when ``keys[i]`` is readable.
        """


class P2PL2Adapter(PeerL2AdapterBase):
    """Copy objects from, and optionally to, one peer's registered region.

    Args:
        config: Peer RPC/transfer endpoints, deadlines and the write switch.
    """

    _config: P2PL2AdapterConfig

    def __init__(self, config: P2PL2AdapterConfig) -> None:
        if config.use_io_pins and config.write_enabled:
            raise ValueError("Hierarchy peers do not support peer writes")
        # Prefetch-loop-thread state (load), set before the base constructor
        # runs the region hook so nothing is acquired after it returns.
        self._load_tasks: dict[L2TaskId, _LoadTask] = {}
        self._remote_addresses: dict[ObjectKey, TransferChannelAddress] = {}
        # Stores in flight to the peer. With writes enabled this, the store
        # task-id counter and the completed stores are shared between the
        # store loop thread and the request client's receive thread.
        self._store_tasks: dict[L2TaskId, _StoreTask] = {}
        self._store_lock = threading.Lock()
        super().__init__(config)

    def _register_peer_region(self) -> None:
        """Get or create the transfer-channel client for the configured peer.

        The client performs the handshake that imports the peer's registered
        region, or reuses one the peer's own connection already created.
        """
        self._tc_context = get_transfer_channel_context()
        self._tc_client = self._tc_context.get_transfer_channel_client(
            self._config.peer_transfer_channel_server_url
        )

    def _unregister_peer_region(self) -> None:
        """Drop the peer's transfer-channel client through the context.

        Called by ``close`` after controllers stop submissions and drain reads.
        """
        if self._load_tasks:
            raise RuntimeError("Cannot detach a peer with undrained physical reads")
        if self._data_quarantine_reason:
            raise TransferChannelUncertainError(self._data_quarantine_reason)
        if self._leases_by_key:
            raise RuntimeError(
                "Cannot detach a peer with unreleased source reservations"
            )
        self._tc_context.remove_transfer_channel_client(
            self._config.peer_transfer_channel_server_url
        )

    def submit_unlock(self, keys: list[ObjectKey]) -> None:
        """Release peer reservations and discard their cached transfer addresses.

        Args:
            keys: Object keys to unlock. Empty input is a no-op.
        """
        super().submit_unlock(keys)
        for key in keys:
            if key not in self._references_by_key and not self._active_reads_by_key.get(
                key, 0
            ):
                self._remote_addresses.pop(key, None)

    # --------------------
    # Store Interface
    # --------------------

    def submit_store_task(
        self,
        keys: list[ObjectKey],
        objects: list[MemoryObj],
    ) -> L2TaskId:
        """Start storing the objects into the peer's L1.

        Only asks the peer to reserve buffers. The transfer starts as soon
        as the peer answers, and the commit follows the transfer. With
        writes disabled the task completes at once as a 0-byte success.

        Args:
            keys: Keys to store.
            objects: The objects to store, parallel to ``keys``, all with
                the same memory layout.

        Returns:
            The id of the store task.

        Note:
            Never waits for the peer.
        """
        if not self._config.write_enabled:
            return super().submit_store_task(keys, objects)

        with self._store_lock:
            task_id = self._next_store_task_id
            self._next_store_task_id += 1
            if self._closed:
                self._completed_store_tasks[task_id] = L2StoreResult(False, 0)
                return task_id

            layout_desc = MemoryLayoutDesc(
                shapes=objects[0].get_shapes(), dtypes=objects[0].get_dtypes()
            )
            reserve_future = self._req_client.p2p_reserve_write(keys, layout_desc)
            self._store_tasks[task_id] = _StoreTask(
                keys=keys,
                objects=objects,
                deadline=time.monotonic() + self._config.store_timeout_s,
                reserve_future=reserve_future,
            )
        # Registered outside the lock: an already answered request runs the
        # callback right here, and the callback takes the lock.
        reserve_future.add_done_callback(
            functools.partial(self._on_reservation_answered, task_id, keys)
        )
        return task_id

    def pop_completed_store_tasks(self) -> dict[L2TaskId, L2StoreResult]:
        """Advance the stores in flight and return the ones that finished.

        Returns:
            The result per finished task. A task succeeds only when every
            one of its keys is resident on the peer; any other outcome is a
            failure with 0 bytes.

        Note:
            Never waits: a store whose next step is not ready stays in
            flight until a later call.
        """
        with self._store_lock:
            completed = super().pop_completed_store_tasks()
            now = time.monotonic()
            for task_id, task in list(self._store_tasks.items()):
                result = self._advance_store_task(task, now)
                if result is not None:
                    del self._store_tasks[task_id]
                    completed[task_id] = result
        return completed

    # --------------------
    # Load Interface
    # --------------------

    def submit_load_task(
        self,
        keys: list[ObjectKey],
        objects: list[MemoryObj],
    ) -> L2TaskId:
        if len(keys) != len(objects):
            raise ValueError("P2P keys and destination objects must have equal lengths")
        if any(isinstance(obj, GDSMemoryObject) for obj in objects):
            raise ValueError("P2P destinations must be registered RAM, not GDS offsets")
        task_id = self._next_task_id
        self._next_task_id += 1

        if self._data_quarantine_reason:
            self._load_tasks[task_id] = _LoadTask(keys, -1, 0.0, failed=True)
            return task_id

        remote_addresses: list[TransferChannelAddress] = []
        for key in keys:
            addr = self._remote_addresses.get(key)
            if addr is None or not addr.is_valid():
                logger.warning(
                    "P2P load task %d has a missing/invalid remote address; "
                    "treating as a failure",
                    task_id,
                )
                self._load_tasks[task_id] = _LoadTask(
                    keys=keys, read_task_id=-1, deadline=0.0, failed=True
                )
                return task_id
            remote_addresses.append(addr)

        if any(obj.shm_offset < 0 or obj.shm_byte_length <= 0 for obj in objects):
            raise ValueError("P2P destination has an invalid registered RAM range")
        local_addresses = self._tc_context.get_transfer_channel_address(
            [(obj.shm_offset, obj.shm_byte_length) for obj in objects]
        )
        task = _LoadTask(
            keys=keys,
            read_task_id=-1,
            deadline=time.monotonic() + self._config.load_timeout_s,
            uncertainty="Peer transfer submission has unknown physical completion",
        )
        self._load_tasks[task_id] = task
        if self._config.use_io_pins:
            for key in keys:
                self._active_reads_by_key[key] = (
                    self._active_reads_by_key.get(key, 0) + 1
                )
        submitted = False
        try:
            task.read_task_id = self._tc_client.submit_read(
                local_addresses, remote_addresses
            )
            submitted = True
        finally:
            if not submitted:
                self._data_quarantine_reason = task.uncertainty
        task.uncertainty = ""
        return task_id

    def query_load_result(self, task_id: L2TaskId) -> Bitmap | None:
        self.poll_background_tasks()
        task = self._load_tasks.get(task_id)
        if task is None:
            return None
        if task.failed:
            del self._load_tasks[task_id]
            return Bitmap(len(task.keys))

        if task.uncertainty:
            raise TransferChannelUncertainError(task.uncertainty)
        task.uncertainty = (
            "Peer transfer status query did not prove physical completion"
        )
        queried = False
        try:
            result = self._tc_client.query_status(task.read_task_id)
            queried = True
        finally:
            if not queried:
                self._data_quarantine_reason = task.uncertainty
        task.uncertainty = ""
        if not result.is_finished():
            return None

        if self._config.use_io_pins:
            for key in task.keys:
                self._active_reads_by_key[key] -= 1
                if not self._active_reads_by_key[key]:
                    del self._active_reads_by_key[key]
                self._release_unused_pin(key)
            self.poll_background_tasks()
        bitmap = Bitmap(len(task.keys))
        if time.monotonic() > task.deadline:
            del self._load_tasks[task_id]
            logger.warning("P2P load task %d drained after deadline", task_id)
            return bitmap
        for i, succeeded in enumerate(result.succeeded_mask):
            if succeeded:
                bitmap.set(i)
        del self._load_tasks[task_id]
        return bitmap

    # --------------------
    # Lifecycle / status
    # --------------------

    def get_memory_tags(self) -> MemoryTags:
        """Return the memory tags of this adapter: a peer's DRAM L1."""
        return MemoryTags(MemorySegment.DRAM, MemoryResidency.REMOTE)

    def report_status(self) -> dict:
        with self._store_lock:
            in_flight_stores = len(self._store_tasks)
        return {
            **super().report_status(),
            "type": "P2PL2Adapter",
            "peer_transfer_channel_server_url": (
                self._config.peer_transfer_channel_server_url
            ),
            "in_flight_loads": len(self._load_tasks),
            "write_enabled": self._config.write_enabled,
            "in_flight_stores": in_flight_stores,
        }

    def _stores_need_polling(self) -> bool:
        """Poll for store completions only when stores reach the peer."""
        return self._config.write_enabled

    def _on_reservation_answered(
        self,
        task_id: L2TaskId,
        keys: list[ObjectKey],
        reserve_future: MessagingFuture[list[TransferChannelAddress]],
    ) -> None:
        """Start a store's transfer as soon as the peer answered its reservation.

        Args:
            task_id: The store the reservation belongs to.
            keys: The keys the reservation was requested for.
            reserve_future: The answered reservation request.

        Note:
            Runs on the thread that completed the request, normally the
            request client's receive thread, so the store does not wait for
            the next pulse of the store loop. When the store already failed
            at its deadline, the buffers a late answer reserved are handed
            back to the peer at once instead of staying reserved until the
            peer's write TTL.
        """
        with self._store_lock:
            if self._closed:
                return
            task = self._store_tasks.get(task_id)
            if task is None:
                self._discard_late_reservation(keys, reserve_future)
                return
            result = self._start_transfer(task, reserve_future)
            if result is None:
                return
            del self._store_tasks[task_id]
            self._completed_store_tasks[task_id] = result
        self._store_efd.notify()

    def _discard_late_reservation(
        self,
        keys: list[ObjectKey],
        reserve_future: MessagingFuture[list[TransferChannelAddress]],
    ) -> None:
        """Tell the peer to drop the buffers of a reservation nobody will use.

        Args:
            keys: The keys the reservation was requested for.
            reserve_future: The reservation, answered after its store failed.
        """
        try:
            addresses = reserve_future.result()
        except REQUEST_FAILURES:
            # The request itself failed, so the peer reserved nothing.
            return
        reserved = [
            key for key, addr in zip(keys, addresses, strict=True) if addr.is_valid()
        ]
        if reserved:
            self._req_client.p2p_finish_write(reserved, [False] * len(reserved))

    def _on_commit_answered(self, commit_future: MessagingFuture[list[bool]]) -> None:
        """Wake the store loop to collect a store whose commit was answered.

        Args:
            commit_future: The answered commit request.
        """
        if not self._closed:
            self._store_efd.notify()

    def _advance_store_task(self, task: _StoreTask, now: float) -> L2StoreResult | None:
        """Take one store as far as it can go without waiting.

        Args:
            task: The store to advance.
            now: ``time.monotonic()`` of this poll.

        Returns:
            The store's result once it is known, else None.
        """
        if task.commit_future is not None:
            return self._check_commit(task, task.commit_future, now)
        if task.write_task_id is not None:
            return self._check_write(task, task.write_task_id, now)
        # Still waiting for the reservation; its callback starts the transfer.
        return self._fail_store_if_expired(task, now, "reservation")

    def _start_transfer(
        self,
        task: _StoreTask,
        reserve_future: MessagingFuture[list[TransferChannelAddress]],
    ) -> L2StoreResult | None:
        """Write the task's objects into the buffers the peer reserved.

        Args:
            task: The store whose reservation was answered.
            reserve_future: The answered reservation request.

        Returns:
            A failure when the request failed or the peer reserved nothing,
            else None: the transfer is in flight.
        """
        try:
            addresses = reserve_future.result()
        except REQUEST_FAILURES:
            logger.exception(
                "P2P store to %s failed: the reservation request failed",
                self._config.peer_mq_server_url,
            )
            return L2StoreResult(False, 0)

        local_extents: list[tuple[int, int]] = []
        remote_addresses: list[TransferChannelAddress] = []
        for key, obj, addr in zip(task.keys, task.objects, addresses, strict=True):
            if addr.is_valid():
                task.reserved_keys.append(key)
                local_extents.append((obj.shm_offset, obj.shm_byte_length))
                remote_addresses.append(addr)
        if not task.reserved_keys:
            logger.debug(
                "P2P store to %s failed: the peer reserved none of %d keys",
                self._config.peer_mq_server_url,
                len(task.keys),
            )
            return L2StoreResult(False, 0)

        task.write_task_id = self._tc_client.submit_write(
            self._tc_context.get_transfer_channel_address(local_extents),
            remote_addresses,
        )
        return None

    def _check_write(
        self, task: _StoreTask, write_task_id: int, now: float
    ) -> L2StoreResult | None:
        """Once the transfer finished, tell the peer what to commit."""
        result = self._tc_client.query_status(write_task_id)
        if not result.is_finished():
            expired = self._fail_store_if_expired(task, now, "transfer")
            if expired is not None:
                self._req_client.p2p_finish_write(
                    task.reserved_keys, [False] * len(task.reserved_keys)
                )
            return expired

        # The peer keeps the keys that were written and drops the rest, but
        # the task only succeeds if every one of its keys made it.
        future = self._req_client.p2p_finish_write(
            task.reserved_keys, result.succeeded_mask
        )
        if len(task.reserved_keys) < len(task.keys) or not all(result.succeeded_mask):
            logger.debug(
                "P2P store to %s failed: %d of %d keys were written",
                self._config.peer_mq_server_url,
                sum(result.succeeded_mask),
                len(task.keys),
            )
            return L2StoreResult(False, 0)
        task.commit_future = future
        future.add_done_callback(self._on_commit_answered)
        return None

    def _check_commit(
        self,
        task: _StoreTask,
        commit_future: MessagingFuture[list[bool]],
        now: float,
    ) -> L2StoreResult | None:
        """Once the peer answered the commit, report the store's result."""
        if not commit_future.query():
            return self._fail_store_if_expired(task, now, "commit")
        try:
            committed = commit_future.result()
        except REQUEST_FAILURES:
            logger.exception(
                "P2P store to %s failed: the commit request failed",
                self._config.peer_mq_server_url,
            )
            return L2StoreResult(False, 0)
        if not all(committed):
            logger.warning(
                "P2P store to %s failed: the peer committed %d of %d keys",
                self._config.peer_mq_server_url,
                sum(committed),
                len(task.keys),
            )
            return L2StoreResult(False, 0)
        return L2StoreResult(True, sum(obj.shm_byte_length for obj in task.objects))

    def _fail_store_if_expired(
        self, task: _StoreTask, now: float, step: str
    ) -> L2StoreResult | None:
        """Return a failure when the store's deadline passed, else None."""
        if now <= task.deadline:
            return None
        logger.warning(
            "P2P store to %s timed out waiting for the %s",
            self._config.peer_mq_server_url,
            step,
        )
        return L2StoreResult(False, 0)

    def _has_pending_load_tasks(self) -> bool:
        """Include terminal results not yet consumed by the prefetch controller."""
        return bool(self._load_tasks)

    def _process_lookup_result(
        self,
        keys: list[ObjectKey],
        addresses: list[TransferChannelAddress],
    ) -> Bitmap:
        """Cache each hit's transfer address for the following load."""
        bitmap = Bitmap(len(keys))
        for i, (key, addr) in enumerate(zip(keys, addresses, strict=True)):
            if addr.is_valid():
                bitmap.set(i)
                self._remote_addresses[key] = addr
        return bitmap


# Self-register config type and adapter factory
register_l2_adapter_type("p2p", P2PL2AdapterConfig)


def _create_p2p_adapter(
    config: L2AdapterConfigBase,
    l1_memory_desc: L1MemoryDesc | None = None,
) -> L2AdapterInterface:
    """Create a P2PL2Adapter from config (l1_memory_desc is unused)."""
    return P2PL2Adapter(config)  # type: ignore[arg-type]


register_l2_adapter_factory("p2p", _create_p2p_adapter)
