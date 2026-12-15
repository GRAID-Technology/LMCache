# SPDX-License-Identifier: Apache-2.0
"""Public read-preparation ownership contracts, with deterministic native progress."""

# Future
from __future__ import annotations

# Standard
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from typing import cast
import threading

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.distributed.internal_api import L1IOPin
from lmcache.v1.memory_management import GDSMemoryObject, MemoryObj, MemoryObjMetadata
from lmcache.v1.multiprocess.read_preparation import (
    ReadPreparationService,
    ReadPreparationSpec,
)


@dataclass
class Progress:
    """Controllable storage completion and independent GPU retirement state."""

    bytes_done: int = 0
    retired: bool = False


class Operation:
    """Fake native receipt retaining its allocation until explicit retirement."""

    def __init__(self, pool: Pool, size: int, offset: int) -> None:
        """Create a CPU workspace for a logical native read.

        Args:
            pool: Owner retaining this receipt until release.
            size: Workspace byte length.
            offset: Logical slab byte offset.
        """
        self.pool = pool
        self.size = size
        self.offset = offset
        self.progress = Progress()
        self.tensor = torch.zeros(size, dtype=torch.uint8)
        self.claims: list[tuple[int, torch.device]] = []
        self.retire_calls: list[int] = []
        self.cancelled = False

    def query(self) -> Progress:
        """Return the controllable storage and retirement result."""
        return self.progress

    def claim(self, raw_stream: int, device: torch.device) -> torch.Tensor:
        """Record the consumer identity and return the exact CPU workspace.

        Args:
            raw_stream: Consumer stream handle.
            device: Consumer device identity.

        Returns:
            The existing workspace tensor without copying.
        """
        self.claims.append((raw_stream, device))
        return self.tensor

    def retire(self, raw_stream: int) -> None:
        """Record scatter retirement without automatically completing it.

        Args:
            raw_stream: Stream following the last scatter consumer.
        """
        self.retire_calls.append(raw_stream)

    def cancel(self) -> None:
        """Record cancellation independently from physical retirement."""
        self.cancelled = True

    def release(self) -> None:
        """Drop native ownership only after the test marks DMA retired.

        Raises:
            RuntimeError: Physical consumers have not retired.
        """
        if not self.progress.retired:
            raise RuntimeError("DMA has not retired")
        self.pool.live.remove(self)


class Pool:
    """Native resource pool admitting a bounded number of simultaneous reads."""

    def __init__(self, capacity: int = 8) -> None:
        """Set the available receipt capacity.

        Args:
            capacity: Maximum simultaneous admitted operations.
        """
        self.capacity = capacity
        self.live: list[Operation] = []
        self.submissions: list[Operation] = []
        self.closed = False

    def prepare(self, size: int, file_offset: int) -> Operation | None:
        """Admit a logical slab range when a workspace is available.

        Args:
            size: Read byte length.
            file_offset: Logical slab offset.

        Returns:
            A retained native receipt, or None under resource pressure.
        """
        if len(self.live) == self.capacity:
            return None
        operation = Operation(self, size, file_offset)
        self.live.append(operation)
        self.submissions.append(operation)
        return operation

    def close(self) -> None:
        """Close only after every native receipt has released ownership.

        Raises:
            RuntimeError: Live DMA owners remain.
        """
        if self.live:
            raise RuntimeError("pool still has DMA owners")
        self.closed = True


class ObjectPool:
    """Adapt generic object preparation to the fake native slab-range pool."""

    def __init__(self, pool: Pool) -> None:
        """Retain the fake native pool.

        Args:
            pool: Resource-bounded native pool.
        """
        self.pool = pool

    def prepare(self, obj: MemoryObj) -> Operation | None:
        """Translate a test slab object's public geometry into native arguments.

        Args:
            obj: Slab-backed allocation whose IO lifetime is pinned.

        Returns:
            Native receipt, or None when no workspace is available.
        """
        return self.pool.prepare(obj.get_size(), cast(GDSMemoryObject, obj).slab_offset)

    def close(self) -> None:
        """Delegate cleanup while preserving native ownership on failure.

        Raises:
            RuntimeError: Native receipts remain live.
        """
        self.pool.close()


class Target:
    """Registered CPU target exposing the optional object-preparation factory."""

    device = torch.device("cpu")
    read_preparation_stream = 19

    def __init__(self, pool: Pool | None) -> None:
        """Configure supported or unsupported preparation capability.

        Args:
            pool: Native pool, or None to decline preparation.
        """
        self.pool = pool

    def create_read_preparation_pool(self, memory_obj: MemoryObj) -> ObjectPool | None:
        """Create a generic pool without issuing a storage operation.

        Args:
            memory_obj: Object selecting the backend; all test objects share it.

        Returns:
            The object adapter, or None for an unsupported backend.
        """
        if self.pool is None:
            return None
        return ObjectPool(self.pool)


class Storage:
    """Track real slab metadata and exact per-admission allocation IO pins."""

    def __init__(self, keys: Sequence[ObjectKey]) -> None:
        """Create one 4 KiB slab allocation for each lookup key.

        Args:
            keys: Lookup keys in logical slab order.
        """
        self.objects: dict[ObjectKey, GDSMemoryObject] = {
            key: GDSMemoryObject(
                MemoryObjMetadata(
                    shape=torch.Size([4096]),
                    dtype=torch.uint8,
                    address=i * 4096,
                    phy_size=4096,
                    ref_count=1,
                )
            )
            for i, key in enumerate(keys)
        }
        self.pinned: dict[int, ObjectKey] = {}
        self.released: list[ObjectKey] = []
        self.next_pin = 0
        self.fail_pin = False

    def unsafe_read(
        self,
        keys: list[ObjectKey],
        l1_owners: Mapping[ObjectKey, int] | None = None,
    ) -> tuple[list[ObjectKey], list[MemoryObj]]:
        """Resolve exact objects without claiming allocation ownership.

        Args:
            keys: Locked keys to resolve.
            l1_owners: Original L1 owners; all test objects belong to owner 7.

        Returns:
            The requested keys and their corresponding slab objects.
        """
        return keys, [self.objects[key] for key in keys]

    def acquire_io_pins(
        self,
        objects: Mapping[ObjectKey, MemoryObj],
        read_deadline: float | None = None,
    ) -> list[L1IOPin]:
        """Pin each exact allocation independently of ordinary lookup lifetime.

        Args:
            objects: Allocations requiring physical IO lifetime protection.
            read_deadline: Original lookup deadline; fail_pin simulates its expiry.

        Returns:
            Distinct IO pin receipts for the allocations.

        Raises:
            RuntimeError: The test configures lookup allocation expiry.
        """
        if self.fail_pin:
            raise RuntimeError("lookup allocation expired")
        pins: list[L1IOPin] = []
        for key in objects:
            self.next_pin += 1
            pin = L1IOPin(owner_id=7, token_id=self.next_pin)
            self.pinned[pin.token_id] = key
            pins.append(pin)
        return pins

    def release_io_pins(self, pins: list[L1IOPin]) -> None:
        """Release receipts and retain the keys as observable lifetime evidence.

        Args:
            pins: Previously acquired receipts whose native consumers retired.
        """
        for pin in pins:
            self.released.append(self.pinned.pop(pin.token_id))


def keys(
    count: int = 1,
    rank: int = 0,
    world_size: int = 1,
) -> tuple[ObjectKey, ...]:
    """Create distinct lookup keys for one rank.

    Args:
        count: Number of chunks.
        rank: Global worker rank encoded in each key.
        world_size: IPC world size; this test models a single local node.

    Returns:
        Ordered immutable lookup keys.
    """
    return tuple(
        ObjectKey(
            chunk_hash=ObjectKey.IntHash2Bytes(i),
            model_name="m",
            kv_rank=ObjectKey.ComputeKVRank(world_size, rank, world_size, rank),
            object_group_id=0,
        )
        for i in range(count)
    )


def spec(
    objects: tuple[ObjectKey, ...],
    generation: int = 1,
    deadline: float | None = 20.0,
) -> ReadPreparationSpec:
    """Build a generation-specific preparation request for the fixed test model.

    Args:
        objects: Retained lookup keys.
        generation: Unique generation for the request identity.
        deadline: Original monotonic expiry, or None for no timeout.

    Returns:
        The immutable service submission contract.
    """
    return ReadPreparationSpec(
        "request", generation, "m", 1, objects, dict.fromkeys(objects, 7), deadline
    )


def setup(
    objects: tuple[ObjectKey, ...],
    capacity: int = 8,
) -> tuple[ReadPreparationService, Storage, Pool, list[float]]:
    """Create a single-rank service with manually controlled time and retirement.

    Args:
        objects: Lookup keys backed by real slab metadata.
        capacity: Maximum concurrent native operations.

    Returns:
        Service, storage owner, native pool, and mutable monotonic clock value.
    """
    storage = Storage(objects)
    pool = Pool(capacity)
    now = [1.0]
    service = ReadPreparationService(storage, clock=lambda: now[0], background=False)
    service.register_target(100, "m", 1, Target(pool))
    return service, storage, pool, now


def retire_all(service: ReadPreparationService, pool: Pool) -> None:
    """Complete all fake consumers and close the service after physical retirement.

    Args:
        service: Service retaining native receipts and allocation pins.
        pool: Native pool whose consumers are being completed.
    """
    for operation in list(pool.live):
        operation.progress.retired = True
    service.reap()
    service.close()


def test_lookup_submission_and_direct_workspace_handoff_hold_pins_through_scatter() -> (
    None
):
    """LOOKUP starts reads, and RETRIEVE borrows their bytes until scatter retires."""
    objects = keys(2)
    service, storage, pool, _ = setup(objects)
    handle = service.submit(spec(objects))
    assert [(o.offset, o.size) for o in pool.submissions] == [(0, 4096), (4096, 4096)]
    assert len(storage.pinned) == 2
    assert service.query(handle).pending == 2
    for operation in pool.live:
        operation.progress.bytes_done = 4096
    assert service.query(handle).ready == 2
    lease = service.claim(handle, 0, 100)
    assert lease.buffers[objects[0]] is pool.submissions[0].tensor
    assert len(pool.submissions) == 2
    lease.retire()
    assert all(o.retire_calls == [19] for o in pool.live)
    service.reap()
    assert len(storage.pinned) == 2
    with pytest.raises(RuntimeError):
        service.claim(handle, 0, 100)
    retire_all(service, pool)
    assert not storage.pinned and pool.closed


def test_abandoned_lookup_cancels_without_unpinning_pending_dma() -> None:
    """Abandonment never treats cancellation as proof that DMA has retired."""
    objects = keys()
    service, storage, pool, _ = setup(objects)
    handle = service.submit(spec(objects))
    service.cancel(handle)
    assert pool.submissions[0].cancelled
    service.reap()
    assert storage.pinned
    with pytest.raises((ValueError, RuntimeError)):
        service.claim(handle, 0, 100)
    retire_all(service, pool)
    assert storage.released == list(objects)


def test_resource_pressure_leaves_unprepared_keys_on_direct_path() -> None:
    """Partial admission keeps only admitted allocations physically pinned."""
    objects = keys(3)
    service, storage, pool, _ = setup(objects, capacity=1)
    handle = service.submit(spec(objects))
    assert len(pool.submissions) == 1
    lease = service.claim(handle, 0, 100)
    assert set(lease.buffers) == {objects[0]}
    assert len(storage.pinned) == 1
    lease.retire()
    retire_all(service, pool)
    assert not storage.pinned


def test_expiry_never_reattaches_old_generation_or_releases_live_dma() -> None:
    """Expired generations cannot claim buffers belonging to a replacement lookup."""
    objects = keys()
    service, storage, pool, now = setup(objects)
    old = service.submit(spec(objects, generation=1))
    now[0] = 21.0
    service.reap()
    assert pool.submissions[0].cancelled and storage.pinned
    new = service.submit(spec(objects, generation=2, deadline=40.0))
    assert service.current_handle("request") == new
    with pytest.raises((ValueError, RuntimeError)):
        service.claim(old, 0, 100)
    lease = service.claim(new, 0, 100)
    lease.retire()
    retire_all(service, pool)
    assert not storage.pinned


def test_unknown_tp_rank_is_not_inferred_from_registration_order() -> None:
    """TP preparation requires an explicitly learned wire rank."""
    objects = keys(rank=1, world_size=2)
    storage = Storage(objects)
    pool = Pool()
    service = ReadPreparationService(storage, background=False)
    service.register_target(100, "m", 2, Target(pool))
    request = ReadPreparationSpec(
        "request", 1, "m", 2, objects, dict.fromkeys(objects, 7), None
    )
    first = service.submit(request)
    assert not pool.submissions
    service.cancel(first)
    service.bind_rank(100, 1)
    handle = service.submit(
        ReadPreparationSpec(
            "request", 2, "m", 2, objects, dict.fromkeys(objects, 7), None
        )
    )
    assert len(pool.submissions) == 1
    with pytest.raises(ValueError):
        service.claim(handle, 0, 100)
    service.cancel(handle)
    retire_all(service, pool)


def test_unregister_keeps_claimed_target_until_scatter_retires() -> None:
    """Worker teardown cannot close a pool still owned by scatter."""
    objects = keys()
    service, storage, pool, _ = setup(objects)
    handle = service.submit(spec(objects))
    lease = service.claim(handle, 0, 100)
    with pytest.raises(RuntimeError):
        service.unregister_target(100)
    assert storage.pinned and not pool.closed
    lease.retire()
    for operation in pool.live:
        operation.progress.retired = True
    service.reap()
    service.unregister_target(100)
    assert pool.closed and not storage.pinned
    service.close()


def test_failed_native_read_cannot_be_claimed_and_retains_uncertain_pins() -> None:
    """Storage failure prevents claim while retaining live physical owners."""
    objects = keys()
    service, storage, pool, _ = setup(objects)
    handle = service.submit(spec(objects))
    pool.submissions[0].progress.bytes_done = -5
    assert service.query(handle).failed == 1
    with pytest.raises(RuntimeError):
        service.claim(handle, 0, 100)
    with pytest.raises(RuntimeError):
        service.close()
    assert storage.pinned
    retire_all(service, pool)
    assert not storage.pinned


def test_failed_object_pin_precedes_native_io() -> None:
    """An expired lookup allocation is rejected before native admission."""
    objects = keys()
    service, storage, pool, _ = setup(objects)
    storage.fail_pin = True
    with pytest.raises(RuntimeError, match="expired"):
        service.submit(spec(objects))
    assert not pool.submissions
    service.close()


def test_unsupported_provider_does_not_issue_io_or_leak_pins() -> None:
    """Unsupported providers preserve the ordinary retrieval path without IO pins."""
    objects = keys()
    service, storage, pool, _ = setup(objects)
    service.unregister_target(100)
    service.register_target(100, "m", 1, Target(None))
    handle = service.submit(spec(objects))
    assert service.query(handle).pending == service.query(handle).ready == 0
    assert not storage.pinned and not pool.submissions
    service.cancel(handle)
    service.close()


def test_partial_retrieves_claim_disjoint_keys_once() -> None:
    """Disjoint retrieval ranges claim their own workspaces exactly once."""
    objects = keys(3)
    service, storage, pool, _ = setup(objects)
    handle = service.submit(spec(objects))
    first = service.claim(handle, 0, 100, keys=[objects[0]])
    second = service.claim(handle, 0, 100, keys=[objects[1], objects[2]])
    duplicate = service.claim(handle, 0, 100, keys=[objects[0]])
    assert set(first.buffers) == {objects[0]}
    assert set(second.buffers) == set(objects[1:])
    assert not duplicate.buffers
    assert all(len(operation.claims) == 1 for operation in pool.submissions)
    first.retire()
    second.retire()
    duplicate.retire()
    retire_all(service, pool)
    assert not storage.pinned


def test_unregister_waits_for_pool_creation_and_cancels_its_admission(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unregister waits for pool publication before canceling and draining reads."""
    entered = threading.Event()
    proceed = threading.Event()
    objects = keys()
    storage = Storage(objects)
    pool = Pool()
    original_prepare = pool.prepare

    def prepare(size: int, offset: int) -> Operation | None:
        """Admit a range and make its physical retirement immediately observable."""
        operation = original_prepare(size, offset)
        if operation is not None:
            operation.progress.retired = True
        return operation

    monkeypatch.setattr(pool, "prepare", prepare)

    class BlockingTarget(Target):
        """Delay factory publication so teardown overlaps an active admission."""

        def create_read_preparation_pool(
            self,
            memory_obj: MemoryObj,
        ) -> ObjectPool | None:
            """Wait for the test gate before publishing the generic pool.

            Args:
                memory_obj: Slab object selecting the backend.

            Returns:
                The object-based preparation pool.

            Raises:
                RuntimeError: The test does not release the publication gate.
            """
            entered.set()
            if not proceed.wait(3):
                raise RuntimeError("test pool creation did not resume")
            return super().create_read_preparation_pool(memory_obj)

    service = ReadPreparationService(storage, clock=lambda: 1.0, background=False)
    service.register_target(100, "m", 1, BlockingTarget(pool))
    with ThreadPoolExecutor(max_workers=2) as executor:
        submission = executor.submit(service.submit, spec(objects))
        assert entered.wait(3)
        unregister = executor.submit(service.unregister_target, 100)
        try:
            with pytest.raises(TimeoutError):
                unregister.result(timeout=0.05)
        finally:
            proceed.set()
        submission.result(timeout=3)
        unregister.result(timeout=3)
    assert pool.closed and pool.submissions[0].cancelled
    assert not storage.pinned
    service.close()


def test_close_waits_for_admission_and_rejects_new_registrations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Shutdown reserves ownership until already entering native calls finish."""
    entered = threading.Event()
    proceed = threading.Event()
    objects = keys()
    service, storage, pool, _ = setup(objects)
    original_prepare = pool.prepare

    def prepare(size: int, offset: int) -> Operation | None:
        """Admit a range and make its physical retirement immediately observable."""
        entered.set()
        if not proceed.wait(3):
            raise RuntimeError("test native admission did not resume")
        operation = original_prepare(size, offset)
        if operation is not None:
            operation.progress.retired = True
        return operation

    monkeypatch.setattr(pool, "prepare", prepare)
    with ThreadPoolExecutor(max_workers=2) as executor:
        submission = executor.submit(service.submit, spec(objects))
        assert entered.wait(3)
        close = executor.submit(service.close)
        try:
            with pytest.raises(TimeoutError):
                close.result(timeout=0.05)
            with pytest.raises(RuntimeError):
                service.register_target(200, "m", 1, Target(Pool()))
        finally:
            proceed.set()
        submission.result(timeout=3)
        close.result(timeout=3)
    assert pool.closed and not storage.pinned


def test_query_receipt_stays_live_until_query_finishes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Native progress queries exclude simultaneous receipt release."""
    entered = threading.Event()
    proceed = threading.Event()
    objects = keys()
    service, storage, pool, _ = setup(objects)
    handle = service.submit(spec(objects))
    operation = pool.submissions[0]
    operation.progress.retired = True
    original_query = operation.query
    calls = 0

    def query() -> Progress:
        """Hold the first progress query open while teardown attempts release."""
        nonlocal calls
        calls += 1
        if calls == 1:
            entered.set()
            if not proceed.wait(3):
                raise RuntimeError("test native query did not resume")
        if operation not in pool.live:
            raise RuntimeError("query raced native receipt release")
        return original_query()

    monkeypatch.setattr(operation, "query", query)

    def cancel_and_reap() -> None:
        """Attempt cancellation and receipt release from the competing thread."""
        service.cancel(handle)
        service.reap()

    with ThreadPoolExecutor(max_workers=2) as executor:
        query_result = executor.submit(service.query, handle)
        assert entered.wait(3)
        retirement = executor.submit(cancel_and_reap)
        try:
            with pytest.raises(TimeoutError):
                retirement.result(timeout=0.05)
        finally:
            proceed.set()
        query_result.result(timeout=3)
        retirement.result(timeout=3)
    assert not storage.pinned
    service.close()


def test_close_drains_known_pending_cancellation_before_releasing_resources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Orderly close polls retirement, rather than treating normal DMA as unsafe."""
    objects = keys()
    service, storage, pool, _ = setup(objects)
    service.submit(spec(objects))
    operation = pool.submissions[0]
    polls = 0

    def progress() -> Progress:
        """Expose known pending DMA before reporting its eventual retirement."""
        nonlocal polls
        polls += 1
        if polls >= 3:
            operation.progress.retired = True
        return operation.progress

    monkeypatch.setattr(operation, "query", progress)
    service.close()
    assert operation.cancelled and polls >= 3
    assert not storage.pinned and pool.closed


def test_encoded_tp_ranks_route_to_their_registered_gpu() -> None:
    """IPC-encoded object ranks select the matching bound raw worker rank."""
    objects = keys(rank=0, world_size=2) + keys(rank=1, world_size=2)
    storage = Storage(objects)
    pools = [Pool(), Pool()]
    targets = [Target(pool) for pool in pools]
    targets[0].device = torch.device("cuda:0")
    targets[1].device = torch.device("cuda:1")
    service = ReadPreparationService(storage, clock=lambda: 1.0, background=False)
    for rank, target in enumerate(targets):
        service.register_target(100 + rank, "m", 2, target)
        service.bind_rank(100 + rank, rank)
    handle = service.submit(
        ReadPreparationSpec(
            "tp-request",
            1,
            "m",
            2,
            objects,
            dict.fromkeys(objects, 7),
            None,
        )
    )
    assert [len(pool.submissions) for pool in pools] == [1, 1]
    for rank, pool in enumerate(pools):
        lease = service.claim(handle, rank, 100 + rank, keys=[objects[rank]])
        assert lease.buffers[objects[rank]] is pool.submissions[0].tensor
        assert pool.submissions[0].claims == [(19, targets[rank].device)]
        lease.retire()
        pool.submissions[0].progress.retired = True
    service.reap()
    service.close()
    assert not storage.pinned


def test_same_gpu_consumer_registration_stays_owned_through_scatter() -> None:
    """A second compatible registration cannot close its claimed consumer stream."""
    objects = keys()
    service, storage, pool, _ = setup(objects)
    consumer = Target(Pool())
    consumer.read_preparation_stream = 23
    service.register_target(200, "m", 1, consumer)
    handle = service.submit(spec(objects))
    lease = service.claim(handle, 0, 200)
    with pytest.raises(RuntimeError, match="scatter"):
        service.unregister_target(200)
    assert storage.pinned
    lease.retire()
    pool.submissions[0].progress.retired = True
    service.reap()
    service.unregister_target(200)
    service.close()


def test_busy_rank_rolls_back_entire_request_before_dma() -> None:
    """A second device under pressure cannot strand the first device's lease."""
    objects = keys(rank=0, world_size=2) + keys(rank=1, world_size=2)
    storage = Storage(objects)
    service = ReadPreparationService(storage, clock=lambda: 1.0, background=False)
    pools = [Pool(), Pool()]
    held: set[int] = set()
    busy = {1}

    class Reservable(ObjectPool):
        @contextmanager
        def reserve_reads(
            self, members: Sequence[MemoryObj]
        ) -> Iterator[list[Callable[[], Operation | None]] | None]:
            """Model a cross-device reservation that can fail before DMA."""
            rank = pools.index(self.pool)
            if rank in busy:
                yield None
                return
            held.add(rank)
            try:
                yield [partial(self.prepare, obj) for obj in members]
            finally:
                held.remove(rank)

    class ReservingTarget(Target):
        def create_read_preparation_pool(self, memory_obj: MemoryObj) -> ObjectPool:
            """Return a pool with request-level admission enabled."""
            assert self.pool is not None
            return Reservable(self.pool)

    for rank, pool in enumerate(pools):
        target = ReservingTarget(pool)
        target.device = torch.device(f"cuda:{rank}")
        service.register_target(100 + rank, "m", 2, target)
        service.bind_rank(100 + rank, rank)
    request = ReadPreparationSpec(
        "tp", 1, "m", 2, objects, dict.fromkeys(objects, 7), None
    )
    assert service.submit(request) is None
    assert not held and not storage.pinned and not storage.released
    assert not any(pool.submissions for pool in pools)
    assert service.current_handle("tp") is None
    busy.clear()
    handle = service.submit(request)
    assert handle is not None
    service.cancel(handle)
    for pool in pools:
        assert len(pool.submissions) == 1
        pool.submissions[0].progress.retired = True
    service.reap()
    assert not storage.pinned
    service.close()
