# SPDX-License-Identifier: Apache-2.0
"""One lookup-time native AIO restore workspace per registered rank."""

# Standard
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from itertools import count
from threading import Lock
import time

# Third Party
import torch

# First Party
from lmcache.logging import init_logger
from lmcache.v1.common.custom_types import IPCCacheServerKey
from lmcache.v1.distributed.api import L1BackendType, ObjectKey, ShardReplicationDesc
from lmcache.v1.distributed.internal_api import L1IOPin
from lmcache.v1.distributed.storage_manager import StorageManager
from lmcache.v1.gpu_connector.gds_backends.base import GDSUncertainCompletionError
from lmcache.v1.gpu_connector.gds_context import (
    GDSCompletion,
    GDSContext,
    get_l1_gds_context,
)
from lmcache.v1.memory_management import GDSMemoryObject, MemoryObj
from lmcache.v1.platform import stream as platform_stream

logger = init_logger(__name__)

_ALIGNMENT = 4096


@dataclass(frozen=True)
class PrefetchedRead:
    """A checked read whose GPU views are reserved through scatter completion."""

    ticket: int
    buffers: dict[MemoryObj, torch.Tensor]
    receipts: list[GDSCompletion]


@dataclass
class _Read:
    ticket: int
    request_id: str
    future: Future[PrefetchedRead | None]
    expires_at: float
    claimed: bool = False
    discarded: bool = False


@dataclass
class _Rank:
    model: str
    world_size: int
    worker_id: int
    context: GDSContext
    owner: int
    workspace: torch.Tensor
    stream: object
    read_ttl_seconds: int
    read: _Read | None = None
    retiring: bool = False


class LookupReadPrefetch:
    """Start direct reads without waiting for an engine's destination blocks."""

    def __init__(self, storage: StorageManager) -> None:
        """Initialize with the storage manager that owns resident read pins."""
        self._storage = storage
        self._ranks: dict[int, _Rank] = {}
        self._tickets = count()
        self._lock = Lock()
        self._closed = False
        self._executor = ThreadPoolExecutor(
            max_workers=8, thread_name_prefix="gds-lookup"
        )

    def register(
        self,
        instance_id: int,
        model: str,
        world_size: int,
        worker_id: int,
        device: torch.device,
    ) -> bool:
        """Register one workspace for the engine instance and logical worker rank.

        MP serializes registrations for a given instance. A retiring instance
        retains its workspace until its native reads have drained.
        Returns whether direct native AIO is available for this worker.
        """
        if not 0 <= worker_id < world_size:
            return False
        with self._lock:
            if self._closed or instance_id in self._ranks:
                return False
        for manager in self._storage.l1_managers():
            if manager.backend_type is not L1BackendType.GDS:
                continue
            owner = manager.l1_manager_id
            context = get_l1_gds_context(owner)
            if not context.supports_lookup_prefetch:
                return False
            try:
                stream = platform_stream.create_background_stream(device)
                with platform_stream.stream_context(device, stream):
                    workspace = context.allocate_lookup_prefetch_workspace(device)
            except (OSError, torch.OutOfMemoryError):
                logger.exception("Cannot register lookup read workspace on %s", device)
                return False
            if workspace is None:
                return False
            with self._lock:
                self._ranks[instance_id] = _Rank(
                    model,
                    world_size,
                    worker_id,
                    context,
                    owner,
                    workspace,
                    stream,
                    manager.config.read_ttl_seconds,
                )
            return True
        return False

    def start(
        self,
        key: IPCCacheServerKey,
        owners: dict[ObjectKey, int],
        replication: ShardReplicationDesc,
        deadline: float | None,
    ) -> None:
        """Schedule DMA for retained objects on idle, unambiguous local ranks.

        The keys and allocation owners must come from this lookup's read locks.
        The caller's deadline is the original resident read deadline, if any.
        Closing the prefetcher disables admission before it waits for workers.
        """
        with self._lock:
            if self._closed:
                return
            ranks: dict[int, list[_Rank]] = {}
            for rank in self._ranks.values():
                if (rank.model, rank.world_size) == (key.model_name, key.world_size):
                    ranks.setdefault(rank.worker_id, []).append(rank)
            for workers in ranks.values():
                # Worker ranks can repeat when several engine replicas share MP.
                # The model-wide lookup has no routing information for those ranks.
                if len(workers) != 1:
                    continue
                (rank,) = workers
                if rank.retiring or self._busy(rank):
                    continue
                keys = [
                    obj_key
                    for obj_key, owner in owners.items()
                    if owner == rank.owner and self._owns(rank, obj_key, replication)
                ]
                if keys:
                    self._submit(rank, key.request_id, keys, owners, deadline)

    def take(self, instance_id: int, request_id: str) -> PrefetchedRead | None:
        """Join the matching rank read and take ownership of its checked views.

        The caller must release a returned ticket only after scatter drains.
        Uncertain DMA propagates with the workspace and source pins retained.
        """
        with self._lock:
            rank = self._ranks.get(instance_id)
            read = rank.read if rank is not None else None
            if (
                read is None
                or read.request_id != request_id
                or read.claimed
                or read.discarded
                or time.monotonic() >= read.expires_at
            ):
                return None
            read.claimed = True
        result = read.future.result()
        if result is None:
            self.release(instance_id, read.ticket)
        return result

    def release(self, instance_id: int, ticket: int) -> None:
        """Release a claimed workspace after the matching scatter is complete."""
        with self._lock:
            rank = self._ranks[instance_id]
            if rank.read is not None and rank.read.ticket == ticket:
                rank.read = None

    def discard(self, request_id: str) -> None:
        """Discard unclaimed reads after terminal I/O, including on cancellation."""
        with self._lock:
            for rank in self._ranks.values():
                if rank.read is not None and rank.read.request_id == request_id:
                    rank.read.discarded = True

    def unregister(self, instance_id: int) -> None:
        """Drain and free a rank's workspace after its scatter callbacks drain."""
        with self._lock:
            rank = self._ranks[instance_id]
            rank.retiring = True
            read = rank.read
        if read is not None:
            read.future.result()
        with platform_stream.stream_context(rank.workspace.device, rank.stream):
            rank.context.release_direct_read_workspace(rank.workspace)
        with self._lock:
            del self._ranks[instance_id]

    def close(self) -> None:
        """Stop admission and drain the background workers before storage closes."""
        with self._lock:
            self._closed = True
        self._executor.shutdown(wait=True)

    def _busy(self, rank: _Rank) -> bool:
        read = rank.read
        if read is None:
            return False
        if (
            read.claimed
            or not read.future.done()
            or read.future.exception() is not None
        ):
            return True
        expired = time.monotonic() >= read.expires_at
        return not (read.discarded or expired or read.future.result() is None)

    @staticmethod
    def _owns(rank: _Rank, key: ObjectKey, replication: ShardReplicationDesc) -> bool:
        replicas = replication.tp_replicas(key.object_group_id)
        shards = replication.dcp_shards(key.object_group_id)
        shard = rank.worker_id - rank.worker_id % replicas + rank.worker_id % shards
        return key.kv_rank == ObjectKey.ComputeKVRank(
            rank.world_size, shard, rank.world_size, shard
        )

    def _submit(
        self,
        rank: _Rank,
        request_id: str,
        keys: list[ObjectKey],
        owners: dict[ObjectKey, int],
        deadline: float | None,
    ) -> None:
        found, objects = self._storage.unsafe_read(keys, l1_owners=owners)
        if found != keys:
            return
        buffers: dict[MemoryObj, torch.Tensor] = {}
        pairs: list[tuple[GDSMemoryObject, torch.Tensor]] = []
        cursor = 0
        for obj in objects:
            if not isinstance(obj, GDSMemoryObject):
                return
            size = obj.get_size()
            end = cursor + ((size + _ALIGNMENT - 1) & -_ALIGNMENT)
            if end > rank.workspace.numel():
                return
            view = rank.workspace[cursor : cursor + size]
            buffers[obj] = view
            pairs.append((obj, view))
            cursor = end
        try:
            pins = self._storage.acquire_io_pins(
                dict(zip(keys, objects, strict=True)), read_deadline=deadline
            )
        except RuntimeError:
            logger.exception("Cannot pin lookup read for request %s", request_id)
            return
        ticket = next(self._tickets)
        future = self._executor.submit(self._read, rank, ticket, pairs, buffers, pins)
        expires_at = (
            deadline
            if deadline is not None
            else time.monotonic() + rank.read_ttl_seconds
        )
        rank.read = _Read(ticket, request_id, future, expires_at)

    def _read(
        self,
        rank: _Rank,
        ticket: int,
        pairs: list[tuple[GDSMemoryObject, torch.Tensor]],
        buffers: dict[MemoryObj, torch.Tensor],
        pins: list[L1IOPin],
    ) -> PrefetchedRead | None:
        drained = False
        try:
            with platform_stream.stream_context(rank.workspace.device, rank.stream):
                receipts = rank.context.prefetch_reads(pairs)
            for receipt in receipts:
                receipt.validate()
            drained = True
            return PrefetchedRead(ticket, buffers, receipts)
        except (OSError, ValueError):
            drained = True
            logger.exception("Lookup read failed on %s", rank.workspace.device)
            return None
        except GDSUncertainCompletionError:
            logger.exception("Lookup DMA did not drain on %s", rank.workspace.device)
            raise
        finally:
            if drained:
                self._storage.release_io_pins(pins)
