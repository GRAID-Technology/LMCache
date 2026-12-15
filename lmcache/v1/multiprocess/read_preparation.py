# SPDX-License-Identifier: Apache-2.0
"""Optional MP read preparation; ownership is independent of lookup TTL locks."""

# Future
from __future__ import annotations

# Standard
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, ExitStack
from dataclasses import dataclass, field
from functools import partial
from typing import Protocol, runtime_checkable
import threading
import time

# Third Party
import torch

# First Party
from lmcache.logging import init_logger
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.distributed.internal_api import L1IOPin
from lmcache.v1.memory_management import MemoryObj


class NativeReadProgress(Protocol):
    """Atomic native storage status and final DMA/GPU retirement."""

    @property
    def bytes_done(self) -> int:
        """Return zero pending, bytes, or negative native status."""
        ...

    @property
    def retired(self) -> bool:
        """Whether all physical consumers have retired."""
        ...


class PreparedOperation(Protocol):
    """Native-owned workspace; cleanup succeeds only after physical retirement."""

    def query(self) -> NativeReadProgress:
        """Return storage progress and whether every native consumer retired."""
        ...

    def claim(self, raw_stream: int, device: torch.device) -> torch.Tensor:
        """Order the consumer stream and expose the same GPU allocation."""
        ...

    def retire(self, raw_stream: int) -> None:
        """Record the consumer's terminal event after scatter submission."""
        ...

    def cancel(self) -> None:
        """Stop unclaimed work without dropping outstanding DMA ownership."""
        ...

    def release(self) -> None:
        """Drop the client lease after native retirement; otherwise raise."""
        ...


class ReadPreparationPool(Protocol):
    """Resource-bounded native GPU workspace pool."""

    def prepare(self, memory_obj: MemoryObj) -> PreparedOperation | None:
        """Prepare an object, or return None on resource pressure."""
        ...

    def close(self) -> None:
        """Close only after all leases retire; failure preserves ownership."""
        ...


@runtime_checkable
class ReservablePool(Protocol):
    """Optional request admission for devices sharing a workspace."""

    def reserve_reads(
        self, objects: Sequence[MemoryObj]
    ) -> AbstractContextManager[list[Callable[[], PreparedOperation]] | None]:
        """Yield submissions for a prefix, or None to retry without issuing IO."""
        ...


class NativePreparationPool(Protocol):
    """Concrete native ABI factory result; the platform translates object offsets."""

    def prepare(self, size: int, file_offset: int) -> PreparedOperation | None:
        """Submit a logical native slab range."""
        ...

    def close(self) -> None:
        """Close only a fully drained native pool."""
        ...


@runtime_checkable
class ReadPreparationBackend(Protocol):
    """Optional concrete backend capability, separate from GDSBackend."""

    def create_read_pool(
        self, target_stream: int, workspace_bytes: int, budget_bytes: int
    ) -> NativePreparationPool:
        """Create a pool in a registered stream's GPU context without fencing it."""
        ...


@runtime_checkable
class ReadPreparationTarget(Protocol):
    """Optional platform capability; default platform interfaces stay unchanged."""

    @property
    def device(self) -> torch.device:
        """Return the workspace/scatter device."""
        ...

    @property
    def read_preparation_stream(self) -> int:
        """Return the registered consumer stream selecting the GPU context."""
        ...

    def create_read_preparation_pool(
        self, memory_obj: MemoryObj
    ) -> ReadPreparationPool | None:
        """Create a supported pool, or decline without IO or a GPU copy."""
        ...


class PreparationStorage(Protocol):
    """Existing storage operations required to preserve physical object lifetime."""

    def unsafe_read(
        self, keys: list[ObjectKey], l1_owners: dict[ObjectKey, int] | None = None
    ) -> tuple[list[ObjectKey], list[MemoryObj]]:
        """Resolve the exact lookup-held objects."""
        ...

    def acquire_io_pins(
        self, objects: Mapping[ObjectKey, MemoryObj], read_deadline: float | None = None
    ) -> list[L1IOPin]:
        """Pin exact allocation generations before submitting native DMA."""
        ...

    def release_io_pins(self, pins: list[L1IOPin]) -> None:
        """Release only physically retired allocation generations."""
        ...


@dataclass(frozen=True)
class ReadPreparationSpec:
    """Lookup identity, immutable retained keys and original read deadline.

    Args:
        request_id: Request session identity.
        generation: Consume-once prefetch request generation.
        model_name: Model whose registered targets may consume the data.
        world_size: Registered KV world size.
        keys: Final locked full-chunk keys, in object-group order.
        owners: Original L1 manager per key.
        deadline: Original monotonic read expiry, or None for legacy topology.
    """

    request_id: str
    generation: int
    model_name: str
    world_size: int
    keys: tuple[ObjectKey, ...]
    owners: Mapping[ObjectKey, int]
    deadline: float | None


@dataclass(frozen=True)
class PreparedReadHandle:
    """Unique identity of one preparation, including repeated lookup generations."""

    request_id: str
    generation: int


@dataclass(frozen=True)
class ReadPreparationProgress:
    """Counts of pending, ready and failed admitted objects, without consuming them."""

    pending: int
    ready: int
    failed: int


logger = init_logger(__name__)


@dataclass
class _Target:
    instance_id: int
    model: str
    world_size: int
    provider: ReadPreparationTarget
    rank: int | None
    pools: dict[int, ReadPreparationPool | None] = field(default_factory=dict)
    pool_lock: threading.Lock = field(default_factory=threading.Lock)
    close_lock: threading.Lock = field(default_factory=threading.Lock)
    closing: bool = False
    active_admissions: int = 0


@dataclass
class _Read:
    key: ObjectKey
    memory_obj: MemoryObj
    target: _Target
    pins: list[L1IOPin]
    consumer: _Target | None = None
    operation: PreparedOperation | None = None
    preparing: bool = True
    claimed: bool = False
    retiring: bool = False
    cancelled: bool = False
    uncertain: bool = False
    result: int = 0
    released: bool = False


@dataclass
class _Preparation:
    spec: ReadPreparationSpec
    handle: PreparedReadHandle
    reads: list[_Read] = field(default_factory=list)
    claimed_ranks: set[int] = field(default_factory=set)
    cancelled: bool = False


class PreparedReadLease:
    """Rank buffers retained through storage completion and terminal scatter.

    Construction is service-owned. The tensors borrow native allocations;
    callers must enqueue scatter before retire and validate after stream
    completion. Native ownership is independent of this Python receipt.
    """

    def __init__(
        self,
        service: ReadPreparationService,
        reads: list[_Read],
        buffers: Mapping[ObjectKey, torch.Tensor],
        raw_stream: int,
    ) -> None:
        self._service = service
        self._reads = reads
        self._buffers = dict(buffers)
        self._raw_stream = raw_stream
        self._retired = False

    @property
    def buffers(self) -> Mapping[ObjectKey, torch.Tensor]:
        """Return borrowed views of the actual native DMA destinations."""
        return self._buffers

    def retire(self) -> None:
        """Record scatter completion; native retirement still controls release.

        Raises:
            RuntimeError, OSError: Native retirement failed; owners remain held.
        """
        if self._retired:
            raise RuntimeError("prepared scatter was already retired")
        self._service.retire_reads(self._reads, self._raw_stream)
        self._retired = True

    def validate(self) -> None:
        """Validate prepared bytes after consumer stream completion.

        Raises:
            OSError: A prepared read failed or has an incomplete byte count.
        """
        self._service.validate_reads(self._reads)


class ReadPreparationService:
    """Optional MP scheduling with native IO and resource retirement.

    Registering never starts IO. Unknown or ambiguous device/rank bindings
    retain the ordinary direct RETRIEVE path; no rank-order guesses are used.
    """

    def __init__(
        self,
        storage: PreparationStorage,
        clock: Callable[[], float] = time.monotonic,
        background: bool = True,
    ) -> None:
        """Create bookkeeping and an optional retirement-only polling thread.

        Args:
            storage: Manager owning exact allocation IO pins.
            clock: Monotonic lookup-expiry source.
            background: Start retirement polling on first admitted operation.
        """
        self._storage = storage
        self._clock = clock
        self._background = background
        self._targets: dict[int, _Target] = {}
        self._jobs: dict[PreparedReadHandle, _Preparation] = {}
        self._current: dict[str, PreparedReadHandle] = {}
        self._lock = threading.RLock()
        self._admission_changed = threading.Condition(self._lock)
        self._active_submissions = 0
        self._closing = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._closed = False

    def register_target(
        self,
        instance_id: int,
        model_name: str,
        world_size: int,
        target: ReadPreparationTarget,
    ) -> None:
        """Register a native workspace provider without allocation or disk IO.

        Raises:
            RuntimeError: Registration is duplicated or service is closed.
        """
        with self._lock:
            if self._closed or self._closing or instance_id in self._targets:
                raise RuntimeError(
                    "read preparation target is already registered or closed"
                )
            self._targets[instance_id] = _Target(
                instance_id,
                model_name,
                world_size,
                target,
                0 if world_size == 1 else None,
            )

    def bind_rank(self, instance_id: int, rank: int) -> None:
        """Bind the known wire KV rank without guessing registration order.

        Args:
            instance_id: Registered worker identity.
            rank: KV rank received in STORE or RETRIEVE.
        Raises:
            ValueError: A known rank is outside the world or changes identity.
        """
        with self._lock:
            target = self._targets.get(instance_id)
            if target is None:
                return
            if not 0 <= rank < target.world_size or target.rank not in (None, rank):
                raise ValueError("read preparation rank mismatch")
            target.rank = rank

    def unregister_target(self, instance_id: int) -> None:
        """Close only drained pools and preserve claimed/uncertain owners.

        Raises:
            RuntimeError, OSError: A target still owns physical consumers.
        """
        with self._lock:
            target = self._targets.get(instance_id)
            if target is None:
                return
            target.closing = True
        with target.close_lock:
            with self._lock:
                if self._targets.get(instance_id) is not target:
                    return
            self._wait_for_admissions(lambda: target.active_admissions == 0)
            with self._lock:
                reads = [
                    r
                    for job in self._jobs.values()
                    for r in job.reads
                    if (r.target is target or r.consumer is target) and not r.released
                ]
                if any(r.claimed and not r.retiring for r in reads):
                    raise RuntimeError("prepared scatter still owns this target")
            for read in reads:
                self._cancel_read(read)
            self._drain(lambda: all(r.released for r in reads))
            for pool in target.pools.values():
                if pool is not None:
                    pool.close()
            with self._lock:
                if self._targets.get(instance_id) is target:
                    self._targets.pop(instance_id)

    def submit(self, spec: ReadPreparationSpec) -> PreparedReadHandle | None:
        """Start resource-admitted reads after exact object generation pinning.

        Args:
            spec: Final storage hit keys and original lookup identity/deadline.
        Returns:
            Stable handle, or None to retry after temporary workspace pressure.
        Raises:
            RuntimeError, OSError: Pin or native submission failed. Uncertain
                native admission retains pins rather than guessing retirement.
        """
        with self._admission_changed:
            if self._closed or self._closing:
                raise RuntimeError("read preparation is closing or closed")
            self._active_submissions += 1
        try:
            return self._submit(spec)
        finally:
            try:
                self._start_reaper()
            finally:
                with self._admission_changed:
                    self._active_submissions -= 1
                    self._admission_changed.notify_all()

    def query(self, handle: PreparedReadHandle) -> ReadPreparationProgress:
        """Return admitted object progress without consuming storage hit results."""
        with self._lock:
            job = self._jobs.get(handle)
            reads = [] if job is None else list(job.reads)
        pending = ready = failed = 0
        for read in reads:
            with self._lock:
                if read.released:
                    continue
                if read.uncertain:
                    failed += 1
                elif read.operation is not None:
                    value = read.operation.query().bytes_done
                    if value < 0:
                        failed += 1
                    elif value == read.memory_obj.get_size():
                        ready += 1
                    else:
                        pending += 1
        return ReadPreparationProgress(pending, ready, failed)

    def claim(
        self,
        handle: PreparedReadHandle,
        rank: int,
        instance_id: int,
        keys: Sequence[ObjectKey] | None = None,
    ) -> PreparedReadLease:
        """Claim prepared keys and order their registered consumer stream.

        Args:
            handle: Current lookup preparation identity.
            rank: Requested KV rank.
            instance_id: Registered consumer identity.
            keys: Requested object keys; None consumes the whole remaining rank
                once. Explicit keys allow disjoint partial retrievals and return
                an empty lease for unprepared or previously claimed keys.

        Raises:
            ValueError: Generation, rank, model or device does not match.
            RuntimeError: Preparation expired, failed, or was already claimed.
        """
        with self._lock:
            job = self._jobs.get(handle)
            target = self._targets.get(instance_id)
            if (
                job is None
                or self._current.get(handle.request_id) != handle
                or target is None
                or target.closing
                or target.rank != rank
                or target.model != job.spec.model_name
                or target.world_size != job.spec.world_size
            ):
                raise ValueError("prepared request or rank registration mismatch")
            if job.cancelled or (keys is None and rank in job.claimed_ranks):
                raise RuntimeError("prepared request is cancelled or already claimed")
            if job.spec.deadline is not None and self._clock() >= job.spec.deadline:
                raise RuntimeError("prepared lookup expired")
            requested_keys = None if keys is None else set(keys)
            reads = [
                r
                for r in job.reads
                if r.target.rank == rank
                and not r.released
                and not r.claimed
                and not r.cancelled
                and not r.target.closing
                and (requested_keys is None or r.key in requested_keys)
            ]
            if any(r.preparing or r.uncertain for r in reads):
                raise RuntimeError(
                    "native preparation admission is incomplete or uncertain"
                )
            if any(r.target.provider.device != target.provider.device for r in reads):
                raise ValueError(
                    "prepared GPU does not match the retrieve registration"
                )
            for read in reads:
                operation = read.operation
                assert operation is not None
                if operation.query().bytes_done < 0:
                    raise RuntimeError("native prepared read failed")
            if keys is None:
                job.claimed_ranks.add(rank)
            for read in reads:
                read.claimed = True
                read.consumer = target
        tensors: dict[ObjectKey, torch.Tensor] = {}
        stream = target.provider.read_preparation_stream
        for read in reads:
            operation = read.operation
            assert operation is not None
            try:
                tensors[read.key] = operation.claim(stream, target.provider.device)
            except (OSError, RuntimeError, ValueError, MemoryError):
                read.uncertain = True
                raise
        return PreparedReadLease(self, reads, tensors, stream)

    def current_handle(self, request_id: str) -> PreparedReadHandle | None:
        """Return the active preparation generation, or None."""
        with self._lock:
            return self._current.get(request_id)

    def cancel(self, handle: PreparedReadHandle) -> None:
        """Stop unclaimed work; a claimed scatter retains its consumer lease."""
        with self._lock:
            job = self._jobs.get(handle)
            if job is None:
                return
            job.cancelled = True
            if self._current.get(handle.request_id) == handle:
                del self._current[handle.request_id]
            reads = list(job.reads)
        for read in reads:
            self._cancel_read(read)

    def cancel_request(self, request_id: str) -> None:
        """Cancel the active generation on session destruction or another lookup."""
        handle = self.current_handle(request_id)
        if handle is not None:
            self.cancel(handle)

    def retire_reads(self, reads: list[_Read], raw_stream: int) -> None:
        """Record terminal scatter dependencies; internal lease handoff.

        Args:
            reads: Admitted records held by the service-owned public lease.
            raw_stream: Consumer stream after its last scatter.
        """
        for read in reads:
            operation = read.operation
            assert operation is not None
            try:
                operation.retire(raw_stream)
                read.retiring = True
            except (OSError, RuntimeError, ValueError):
                read.uncertain = True
                raise

    def validate_reads(self, reads: list[_Read]) -> None:
        """Validate native bytes after the GPU completion event.

        Raises:
            OSError: Native result is failed or incomplete.
        """
        for read in reads:
            with self._lock:
                if read.operation is not None:
                    read.result = read.operation.query().bytes_done
                result = read.result
            if result != read.memory_obj.get_size():
                raise OSError(
                    -result if -4096 < result < 0 else 5,
                    "prepared native read failed or is incomplete",
                )

    def reap(self) -> None:
        """Reclaim only native-retired leases and original generation IO pins."""
        with self._lock:
            jobs = list(self._jobs.values())
        for job in jobs:
            if job.spec.deadline is not None and self._clock() >= job.spec.deadline:
                self.cancel(job.handle)
            for read in list(job.reads):
                if read.preparing or read.released or read.uncertain:
                    continue
                operation = read.operation
                if operation is None or not (read.cancelled or read.retiring):
                    continue
                with self._lock:
                    if read.released or read.operation is None:
                        continue
                    progress = read.operation.query()
                    read.result = progress.bytes_done
                    if not progress.retired:
                        continue
                    read.operation.release()
                    self._storage.release_io_pins(read.pins)
                    read.operation = None
                    read.released = True
            with self._lock:
                # Completed receipts keep their result in the consumer lease;
                # the service need not retain a closed platform registration.
                job.reads[:] = [r for r in job.reads if not r.released]
                if job.cancelled and not job.reads:
                    self._jobs.pop(job.handle, None)

    def close(self) -> None:
        """Drain cancelled work; retain uncertain ownership when close fails.

        Raises:
            RuntimeError, OSError: Claimed or uncertain consumers remain.
        """
        with self._lock:
            self._closing = True
        self._wait_for_admissions(lambda: self._active_submissions == 0)
        with self._lock:
            handles = list(self._jobs)
        for handle in handles:
            self.cancel(handle)
        with self._lock:
            reads = [r for job in self._jobs.values() for r in job.reads]
            if any(r.claimed and not r.retiring and not r.released for r in reads):
                raise RuntimeError("prepared scatter ownership has not retired")
        self._drain(lambda: all(r.released for r in reads))
        with self._lock:
            targets = list(self._targets)
        for instance_id in targets:
            self.unregister_target(instance_id)
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        with self._lock:
            self._closed = True

    def _target_for(self, spec: ReadPreparationSpec, rank: int) -> _Target | None:
        with self._lock:
            if self._closing:
                return None
            targets = [
                t
                for t in self._targets.values()
                if not t.closing
                and t.model == spec.model_name
                and t.world_size == spec.world_size
                and t.rank is not None
                and ObjectKey.ComputeKVRank(
                    world_size=t.world_size,
                    global_rank=t.rank,
                    local_world_size=t.world_size,
                    local_rank=t.rank,
                )
                == rank
            ]
            if not targets or len({t.provider.device for t in targets}) != 1:
                return None
            target = targets[0]
            target.active_admissions += 1
            return target

    def _cancel_read(self, read: _Read) -> None:
        with self._lock:
            if read.preparing or read.released or read.uncertain or read.claimed:
                return
            if not read.cancelled and read.operation is not None:
                read.operation.cancel()
                read.cancelled = True

    def _start_reaper(self) -> None:
        with self._lock:
            if (
                self._background
                and self._thread is None
                and any(not r.released for j in self._jobs.values() for r in j.reads)
            ):
                self._thread = threading.Thread(
                    target=self._run_reaper,
                    name="mp-read-preparation-retire",
                    daemon=True,
                )
                self._thread.start()

    def _run_reaper(self) -> None:
        while not self._stop.wait(0.01):
            try:
                self.reap()
            except Exception:
                logger.exception("Prepared read retirement failed; retaining owners")

    def _drain(self, done: Callable[[], bool]) -> None:
        # This bounds a lifecycle wait, never the DMA lifetime. Failure leaves
        # owners registered so a later call can retry.
        deadline = time.monotonic() + 5
        while not done():
            self.reap()
            with self._lock:
                if any(r.uncertain for j in self._jobs.values() for r in j.reads):
                    raise RuntimeError(
                        "uncertain prepared DMA requires retained ownership"
                    )
            if time.monotonic() >= deadline:
                raise RuntimeError("prepared DMA has not drained")
            self._stop.wait(0.001)

    def _wait_for_admissions(self, done: Callable[[], bool]) -> None:
        """Wait for published admission owners without holding their progress lock."""
        deadline = time.monotonic() + 5
        with self._admission_changed:
            while not done():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RuntimeError("prepared read admission has not drained")
                self._admission_changed.wait(remaining)

    def _submit(self, spec: ReadPreparationSpec) -> PreparedReadHandle | None:
        """Publish a lookup inside the globally reserved submission lifetime."""
        self.cancel_request(spec.request_id)
        frozen = ReadPreparationSpec(
            spec.request_id,
            spec.generation,
            spec.model_name,
            spec.world_size,
            tuple(spec.keys),
            dict(spec.owners),
            spec.deadline,
        )
        handle = PreparedReadHandle(spec.request_id, spec.generation)
        job = _Preparation(frozen, handle)
        with self._lock:
            if self._closed:
                raise RuntimeError("read preparation is closed")
            if handle in self._jobs:
                raise ValueError("lookup preparation generation was reused")
            self._jobs[handle] = job
            self._current[spec.request_id] = handle
        if spec.deadline is not None and self._clock() >= spec.deadline:
            self.cancel(handle)
            return handle
        found, objects = self._storage.unsafe_read(
            list(spec.keys), l1_owners=dict(spec.owners)
        )
        targets: list[_Target] = []
        groups: dict[int, list[tuple[ObjectKey, MemoryObj, _Target]]] = {}
        pools: dict[int, ReadPreparationPool] = {}
        try:
            for key, obj in zip(found, objects, strict=True):
                target = self._target_for(frozen, key.kv_rank)
                if target is None:
                    continue
                targets.append(target)
                owner = spec.owners.get(key, -1)
                with target.pool_lock:
                    if owner not in target.pools:
                        target.pools[owner] = (
                            target.provider.create_read_preparation_pool(obj)
                        )
                    pool = target.pools[owner]
                if pool is not None:
                    pools[id(pool)] = pool
                    groups.setdefault(id(pool), []).append((key, obj, target))

            # Reserve every participating device before the first IO pin or DMA.
            # A busy rank rolls back earlier ranks without holding a partial lease.
            with ExitStack() as stack:
                work: list[
                    tuple[
                        ObjectKey,
                        MemoryObj,
                        _Target,
                        Callable[[], PreparedOperation | None],
                    ]
                ] = []
                for identity, members in groups.items():
                    pool = pools[identity]
                    if isinstance(pool, ReservablePool):
                        reserved = stack.enter_context(
                            pool.reserve_reads([obj for _, obj, _ in members])
                        )
                        if reserved is None:
                            return None
                        for (key, obj, target), start in zip(
                            members[: len(reserved)], reserved, strict=True
                        ):
                            work.append((key, obj, target, start))
                    else:
                        for key, obj, target in members:
                            work.append((key, obj, target, partial(pool.prepare, obj)))
                for key, obj, target, start in work:
                    self._submit_object(job, key, obj, target, spec, start)
        finally:
            with self._admission_changed:
                for target in targets:
                    target.active_admissions -= 1
                self._admission_changed.notify_all()
                if all(r.released for r in job.reads):
                    self._jobs.pop(handle, None)
                    if self._current.get(spec.request_id) == handle:
                        self._current.pop(spec.request_id)
        return handle

    def _submit_object(
        self,
        job: _Preparation,
        key: ObjectKey,
        obj: MemoryObj,
        target: _Target,
        spec: ReadPreparationSpec,
        start: Callable[[], PreparedOperation | None],
    ) -> None:
        """Keep target admission reserved through pinning and native publication."""
        pins = self._storage.acquire_io_pins({key: obj}, read_deadline=spec.deadline)
        read = _Read(key, obj, target, pins)
        with self._lock:
            if job.cancelled:
                self._storage.release_io_pins(pins)
                return
            job.reads.append(read)
        try:
            operation = start()
        except (OSError, RuntimeError, MemoryError):
            # Native admission may already own a DMA request. Without its
            # returned token, only a later verified pool close can retire it.
            with self._lock:
                read.preparing = False
                read.uncertain = True
            raise
        with self._lock:
            read.operation = operation
            read.preparing = False
            cancelled = job.cancelled
        if operation is None:
            with self._lock:
                self._storage.release_io_pins(pins)
                read.released = True
        elif cancelled:
            self._cancel_read(read)
