# SPDX-License-Identifier: Apache-2.0
"""P2P L2 adapter: reads KV objects from a single peer cache server.

Lookups and unlocks are sent to the peer's P2P controller over the MQ; the
located objects are pulled from the peer's L1 over the transfer channel. The
adapter never stores, evicts, or deletes -- a peer's cache is read-only here.

Because neither the lookup RPC nor the transfer-channel read exposes a
completion fd, the lookup and load event fds are pulsed by the
``PeriodicEventNotifier`` singleton so the prefetch controller re-polls
``query_*`` periodically.

Thread model: the lookup / load / unlock calls all come from the single
prefetch-controller loop thread, and the store calls come from the
store-controller loop thread. The P2P load submit/status calls can block inside
the NIXL agent, so they are offloaded to background workers; adapter
bookkeeping still remains owned by the prefetch-controller loop thread.
"""

# Standard
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import threading
import time

# Third Party
import zmq

# First Party
from lmcache.logging import init_logger
from lmcache.native_storage_ops import Bitmap, PeriodicEventNotifier
from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
from lmcache.v1.distributed.internal_api import L1MemoryDesc, L2StoreResult
from lmcache.v1.distributed.l2_adapters.base import L2AdapterInterface, L2TaskId
from lmcache.v1.distributed.l2_adapters.config import (
    L2AdapterConfigBase,
    register_l2_adapter_type,
)
from lmcache.v1.distributed.l2_adapters.factory import register_l2_adapter_factory
from lmcache.v1.distributed.transfer_channel import get_transfer_channel_context
from lmcache.v1.distributed.transfer_channel.api import (
    TransferChannelAddress,
    TransferChannelReadResult,
)
from lmcache.v1.memory_management import MemoryObj
from lmcache.v1.multiprocess.futures import MessagingFuture
from lmcache.v1.multiprocess.mq import MessageQueueClient
from lmcache.v1.multiprocess.protocol import RequestType, get_response_class
from lmcache.v1.platform import HAS_EVENTFD, create_event_notifier

logger = init_logger(__name__)

_LOOKUP_RPC_TIMEOUT_S = 3.0
_PERIODIC_NOTIFIER_INTERVAL_MS = 5
_P2P_LOAD_STATUS_INITIAL_POLL_INTERVAL_S = 0.1
_P2P_LOAD_STATUS_MAX_POLL_INTERVAL_S = 1.0


@dataclass
class _LookupTask:
    keys: list[ObjectKey]
    remote_task_id: int | None
    deadline: float = 0.0
    failed: bool = False
    submit_future: MessagingFuture[int] | None = None
    submit_start_time: float = 0.0
    query_future: MessagingFuture[list[TransferChannelAddress] | None] | None = None


@dataclass
class _LoadTask:
    keys: list[ObjectKey]
    read_task_id: int | None
    deadline: float
    failed: bool = False
    submit_time: float = 0.0
    submit_future: Future[int] | None = None
    status_future: Future[TransferChannelReadResult] | None = None
    next_status_query_time: float = 0.0
    status_poll_interval_s: float = _P2P_LOAD_STATUS_INITIAL_POLL_INTERVAL_S


class P2PL2AdapterConfig(L2AdapterConfigBase):
    """Config for the P2P L2 adapter.

    Fields:
    - peer_mq_server_url: ZMQ url of the peer's MQ server (lookup/unlock RPCs).
    - peer_transfer_channel_server_url: the peer's transfer-channel server url.
    - lookup_timeout_s: deadline for a lookup result before it counts as a miss.
    - load_timeout_s: deadline for a load before it counts as a failure.
    - load_workers: number of background workers for P2P load submit/status calls.
    """

    def __init__(
        self,
        peer_mq_server_url: str,
        peer_transfer_channel_server_url: str,
        lookup_timeout_s: float = 10.0,
        load_timeout_s: float = 10.0,
        load_workers: int = 1,
    ) -> None:
        self.peer_mq_server_url = peer_mq_server_url
        self.peer_transfer_channel_server_url = peer_transfer_channel_server_url
        self.lookup_timeout_s = lookup_timeout_s
        self.load_timeout_s = load_timeout_s
        self.load_workers = load_workers

    @classmethod
    def from_dict(cls, d: dict) -> "P2PL2AdapterConfig":
        peer_mq_server_url = d.get("peer_mq_server_url")
        if not isinstance(peer_mq_server_url, str) or not peer_mq_server_url:
            raise ValueError("peer_mq_server_url must be a non-empty string")

        peer_tc_url = d.get("peer_transfer_channel_server_url")
        if not isinstance(peer_tc_url, str) or not peer_tc_url:
            raise ValueError(
                "peer_transfer_channel_server_url must be a non-empty string"
            )

        lookup_timeout_s = d.get("lookup_timeout_s", 10.0)
        load_timeout_s = d.get("load_timeout_s", 10.0)
        load_workers = d.get("load_workers", 1)
        if not isinstance(lookup_timeout_s, (int, float)) or lookup_timeout_s <= 0:
            raise ValueError("lookup_timeout_s must be a positive number")
        if not isinstance(load_timeout_s, (int, float)) or load_timeout_s <= 0:
            raise ValueError("load_timeout_s must be a positive number")
        if not isinstance(load_workers, int) or load_workers <= 0:
            raise ValueError("load_workers must be a positive integer")

        return cls(
            peer_mq_server_url=peer_mq_server_url,
            peer_transfer_channel_server_url=peer_tc_url,
            lookup_timeout_s=float(lookup_timeout_s),
            load_timeout_s=float(load_timeout_s),
            load_workers=load_workers,
        )

    @classmethod
    def help(cls) -> str:
        return (
            "P2P L2 adapter config fields:\n"
            "- peer_mq_server_url (str): ZMQ url of the peer's MQ server (required)\n"
            "- peer_transfer_channel_server_url (str): the peer's transfer channel "
            "server url (required)\n"
            "- lookup_timeout_s (float): lookup result deadline in seconds "
            "(optional, default 10)\n"
            "- load_timeout_s (float): load deadline in seconds "
            "(optional, default 10)\n"
            "- load_workers (int): background worker count for load submit/status "
            "calls (optional, default 1)"
        )


class P2PL2Adapter(L2AdapterInterface):
    """L2 adapter that reads KV objects from a single peer cache server."""

    def __init__(self, config: P2PL2AdapterConfig) -> None:
        super().__init__(max_capacity_bytes=0)
        self._config = config

        self._mq_client = MessageQueueClient(
            config.peer_mq_server_url, zmq.Context.instance()
        )
        self._tc_context = get_transfer_channel_context()
        self._tc_client = self._tc_context.get_transfer_channel_client(
            config.peer_transfer_channel_server_url
        )
        self._submit_executor = ThreadPoolExecutor(
            max_workers=config.load_workers,
            thread_name_prefix="p2p-load-submit",
        )
        self._status_executor = ThreadPoolExecutor(
            max_workers=config.load_workers,
            thread_name_prefix="p2p-load-status",
        )
        self._status_query_slots_lock = threading.Lock()
        self._outstanding_status_queries = 0

        self._store_efd = create_event_notifier()
        self._lookup_efd = create_event_notifier()
        self._load_efd = create_event_notifier()

        PeriodicEventNotifier.create(
            interval_ms=_PERIODIC_NOTIFIER_INTERVAL_MS, use_eventfd=HAS_EVENTFD
        )
        notifier = PeriodicEventNotifier.get()
        if notifier is None:
            raise RuntimeError("PeriodicEventNotifier is unavailable after create()")
        self._notifier = notifier
        self._notifier.register_fd(self._lookup_efd.fileno())
        self._notifier.register_fd(self._load_efd.fileno())

        # Prefetch-loop-thread state (lookup / load).
        self._next_task_id: L2TaskId = 0
        self._lookup_tasks: dict[L2TaskId, _LookupTask] = {}
        self._load_tasks: dict[L2TaskId, _LoadTask] = {}
        self._remote_addresses: dict[ObjectKey, TransferChannelAddress] = {}
        self._remote_address_refcounts: dict[ObjectKey, int] = {}

        # Store-loop-thread state (store no-op completions).
        self._next_store_task_id: L2TaskId = 0
        self._completed_store_tasks: dict[L2TaskId, L2StoreResult] = {}

        self._closed = False

    # --------------------
    # Event Fd Interface
    # --------------------

    def get_store_event_fd(self) -> int:
        return self._store_efd.fileno()

    def get_lookup_and_lock_event_fd(self) -> int:
        return self._lookup_efd.fileno()

    def get_load_event_fd(self) -> int:
        return self._load_efd.fileno()

    # --------------------
    # Store Interface (no-op: a peer's cache is read-only)
    # --------------------

    def submit_store_task(
        self,
        keys: list[ObjectKey],
        objects: list[MemoryObj],
    ) -> L2TaskId:
        """Record a 0-byte success and signal the store fd immediately.

        The P2P adapter never writes to a peer, but the store controller still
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
        layout_desc: MemoryLayoutDesc,
    ) -> L2TaskId:
        return self.submit_lookup_and_lock_task_with_layout_descs(
            keys,
            layout_desc,
            {0: layout_desc},
        )

    def submit_lookup_and_lock_task_with_layout_descs(
        self,
        keys: list[ObjectKey],
        layout_desc: MemoryLayoutDesc,
        layout_descs: dict[int, MemoryLayoutDesc],
    ) -> L2TaskId:
        """Submit a peer lookup with per-object-group layout descriptors.

        Args:
            keys: Object keys to look up on the peer.
            layout_desc: Default memory layout description for compatibility
                with callers that only understand one layout.
            layout_descs: Memory layout descriptions keyed by object group id.

        Returns:
            Local task id for polling the peer lookup result.
        """
        task_id = self._next_task_id
        self._next_task_id += 1

        if self._closed:
            self._lookup_tasks[task_id] = _LookupTask(
                keys=keys, remote_task_id=None, failed=True
            )
            return task_id

        submit_start_time = time.monotonic()
        future = self._mq_client.submit_request(
            RequestType.P2P_LOOKUP_AND_LOCK,
            [keys, layout_desc, layout_descs],
            get_response_class(RequestType.P2P_LOOKUP_AND_LOCK),
        )
        self._lookup_tasks[task_id] = _LookupTask(
            keys=keys,
            remote_task_id=None,
            submit_future=future,
            submit_start_time=submit_start_time,
        )
        return task_id

    def query_lookup_and_lock_result(self, task_id: L2TaskId) -> Bitmap | None:
        task = self._lookup_tasks.get(task_id)
        if task is None:
            return None
        if task.failed:
            del self._lookup_tasks[task_id]
            return Bitmap(len(task.keys))
        now = time.monotonic()
        if task.remote_task_id is None:
            if task.submit_future is None:
                del self._lookup_tasks[task_id]
                return Bitmap(len(task.keys))
            submit_ms = (now - task.submit_start_time) * 1000
            if submit_ms > _LOOKUP_RPC_TIMEOUT_S * 1000:
                del self._lookup_tasks[task_id]
                logger.warning(
                    "P2P lookup submit to %s timed out after %.1f ms; "
                    "treating as a miss",
                    self._config.peer_mq_server_url,
                    submit_ms,
                )
                return Bitmap(len(task.keys))
            if not task.submit_future.query():
                return None
            try:
                task.remote_task_id = task.submit_future.result(timeout=0)
            except TimeoutError:
                del self._lookup_tasks[task_id]
                logger.warning(
                    "P2P lookup submit to %s completed with timeout; "
                    "treating as a miss",
                    self._config.peer_mq_server_url,
                )
                return Bitmap(len(task.keys))
            task.submit_future = None
            task.deadline = time.monotonic() + self._config.lookup_timeout_s

        if time.monotonic() > task.deadline:
            del self._lookup_tasks[task_id]
            logger.warning("P2P lookup task %d timed out; treating as a miss", task_id)
            return Bitmap(len(task.keys))

        assert task.remote_task_id is not None
        if task.query_future is None:
            task.query_future = self._mq_client.submit_request(
                RequestType.P2P_QUERY_LOOKUP_RESULTS,
                [task.remote_task_id],
                get_response_class(RequestType.P2P_QUERY_LOOKUP_RESULTS),
            )

        if not task.query_future.query():
            return None

        addresses = task.query_future.result(timeout=0)
        task.query_future = None

        if addresses is None:
            return None

        bitmap = Bitmap(len(task.keys))
        for i, (key, addr) in enumerate(zip(task.keys, addresses, strict=True)):
            if addr.is_valid():
                bitmap.set(i)
                self._remote_addresses[key] = addr
                self._remote_address_refcounts[key] = (
                    self._remote_address_refcounts.get(key, 0) + 1
                )
        del self._lookup_tasks[task_id]
        return bitmap

    def submit_unlock(self, keys: list[ObjectKey]) -> None:
        if not keys:
            return
        self._mq_client.submit_request(
            RequestType.P2P_UNLOCK_OBJECTS,
            [keys],
            get_response_class(RequestType.P2P_UNLOCK_OBJECTS),
        )
        for key in keys:
            refcount = self._remote_address_refcounts.get(key, 0)
            if refcount <= 1:
                self._remote_address_refcounts.pop(key, None)
                self._remote_addresses.pop(key, None)
            else:
                self._remote_address_refcounts[key] = refcount - 1

    # --------------------
    # Load Interface
    # --------------------

    def submit_load_task(
        self,
        keys: list[ObjectKey],
        objects: list[MemoryObj],
    ) -> L2TaskId:
        task_id = self._next_task_id
        self._next_task_id += 1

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

        local_addresses = self._tc_context.get_transfer_channel_address(
            [(obj.shm_offset, obj.shm_byte_length) for obj in objects]
        )
        submit_future = self._submit_executor.submit(
            self._submit_read_in_background,
            local_addresses,
            remote_addresses,
        )

        self._load_tasks[task_id] = _LoadTask(
            keys=keys,
            read_task_id=None,
            deadline=0.0,
            submit_time=0.0,
            submit_future=submit_future,
        )
        return task_id

    def query_load_result(self, task_id: L2TaskId) -> Bitmap | None:
        task = self._load_tasks.get(task_id)
        if task is None:
            return None
        if task.failed:
            del self._load_tasks[task_id]
            return Bitmap(len(task.keys))

        if task.submit_future is not None:
            if not task.submit_future.done():
                return None
            try:
                task.read_task_id = task.submit_future.result(timeout=0)
            except Exception:
                logger.exception(
                    "P2P load submit to %s failed: local_task_id=%d keys=%d",
                    self._config.peer_transfer_channel_server_url,
                    task_id,
                    len(task.keys),
                )
                del self._load_tasks[task_id]
                return Bitmap(len(task.keys))
            task.submit_future = None
            task.submit_time = time.monotonic()
            task.deadline = task.submit_time + self._config.load_timeout_s

        assert task.read_task_id is not None
        if time.monotonic() > task.deadline:
            del self._load_tasks[task_id]
            logger.warning("P2P load task %d timed out; treating as a failure", task_id)
            return Bitmap(len(task.keys))

        now = time.monotonic()
        if task.status_future is None:
            if now < task.next_status_query_time:
                return None
            if not self._try_reserve_status_query_slot():
                return None
            try:
                task.status_future = self._status_executor.submit(
                    self._query_read_status_in_background, task.read_task_id
                )
            except Exception:
                self._release_status_query_slot()
                raise
            task.status_future.add_done_callback(
                lambda _: self._release_status_query_slot()
            )
            return None

        if not task.status_future.done():
            return None

        try:
            result = task.status_future.result(timeout=0)
        except Exception:
            logger.exception(
                "P2P load query to %s failed: local_task_id=%d read_task_id=%d",
                self._config.peer_transfer_channel_server_url,
                task_id,
                task.read_task_id,
            )
            del self._load_tasks[task_id]
            return Bitmap(len(task.keys))
        task.status_future = None

        if not result.is_finished():
            next_poll_interval_s = task.status_poll_interval_s
            task.next_status_query_time = time.monotonic() + next_poll_interval_s
            task.status_poll_interval_s = min(
                next_poll_interval_s * 2,
                _P2P_LOAD_STATUS_MAX_POLL_INTERVAL_S,
            )
            return None

        bitmap = Bitmap(len(task.keys))
        for i, succeeded in enumerate(result.succeeded_mask):
            if succeeded:
                bitmap.set(i)
        del self._load_tasks[task_id]
        return bitmap

    # --------------------
    # Lifecycle / status
    # --------------------

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True

        self._notifier.unregister_fd(self._lookup_efd.fileno())
        self._notifier.unregister_fd(self._load_efd.fileno())
        self._submit_executor.shutdown(wait=True, cancel_futures=True)
        self._status_executor.shutdown(wait=True, cancel_futures=True)
        # Release the peer's transfer-channel client now that this adapter no
        # longer reads from it.
        self._tc_context.remove_transfer_channel_client(
            self._config.peer_transfer_channel_server_url
        )
        self._mq_client.close()
        self._store_efd.close()
        self._lookup_efd.close()
        self._load_efd.close()

    def report_status(self) -> dict:
        return {
            "is_healthy": True,
            "type": "P2PL2Adapter",
            "peer_mq_server_url": self._config.peer_mq_server_url,
            "peer_transfer_channel_server_url": (
                self._config.peer_transfer_channel_server_url
            ),
            "load_workers": self._config.load_workers,
            "in_flight_lookups": len(self._lookup_tasks),
            "in_flight_loads": len(self._load_tasks),
            "outstanding_status_queries": self._get_outstanding_status_queries(),
        }

    def _submit_read_in_background(
        self,
        local_addresses: list[TransferChannelAddress],
        remote_addresses: list[TransferChannelAddress],
    ) -> int:
        """Submit a transfer-channel read from a background worker."""
        return self._tc_client.submit_read(local_addresses, remote_addresses)

    def _query_read_status_in_background(
        self, read_task_id: int
    ) -> TransferChannelReadResult:
        """Query transfer-channel read status from a background worker."""
        return self._tc_client.query_read_status(read_task_id)

    def _try_reserve_status_query_slot(self) -> bool:
        """Reserve capacity for one outstanding load-status query."""
        with self._status_query_slots_lock:
            if self._outstanding_status_queries >= self._config.load_workers:
                return False
            self._outstanding_status_queries += 1
            return True

    def _release_status_query_slot(self) -> None:
        """Release one outstanding load-status query slot."""
        with self._status_query_slots_lock:
            self._outstanding_status_queries = max(
                0, self._outstanding_status_queries - 1
            )

    def _get_outstanding_status_queries(self) -> int:
        """Return the number of status queries currently submitted."""
        with self._status_query_slots_lock:
            return self._outstanding_status_queries


# Self-register config type and adapter factory
register_l2_adapter_type("p2p", P2PL2AdapterConfig)


def _create_p2p_adapter(
    config: L2AdapterConfigBase,
    l1_memory_desc: L1MemoryDesc | None = None,
) -> L2AdapterInterface:
    """Create a P2PL2Adapter from config (l1_memory_desc is unused)."""
    return P2PL2Adapter(config)  # type: ignore[arg-type]


register_l2_adapter_factory("p2p", _create_p2p_adapter)
