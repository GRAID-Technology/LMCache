# SPDX-License-Identifier: Apache-2.0
"""CPU public-interface tests for compact peer lookups and RAM receive budgets."""

# Standard
from collections.abc import Callable, Iterator
from threading import Event

# Third Party
import pytest
import torch

# First Party
from lmcache.lmcache_native import Bitmap
from lmcache.v1.distributed.api import (
    GroupedObjectKeys,
    L1AllocationPurpose,
    MemoryLayoutDesc,
    MemoryResidency,
    MemorySegment,
    MemoryTags,
    ObjectKey,
    PrefetchLockMode,
    PrefetchTaskSpec,
)
from lmcache.v1.distributed.config import L1ManagerConfig, L1MemoryManagerConfig
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.internal_api import L1IOPin, L2StoreResult
from lmcache.v1.distributed.l1_manager import DramL1Manager
from lmcache.v1.distributed.l1_manager.placement import L1PlacementCoordinator
from lmcache.v1.distributed.l2_adapters.base import L2AdapterInterface, L2TaskId
from lmcache.v1.distributed.l2_adapters.mock_l2_adapter import (
    MockL2AdapterConfig,
)
from lmcache.v1.distributed.storage_controllers.prefetch_controller import (
    PrefetchController,
)
from lmcache.v1.distributed.storage_controllers.prefetch_policy import (
    DefaultPrefetchPolicy,
)
from lmcache.v1.distributed.storage_controllers.utils import (
    L1ManagerDescriptor,
    L2AdapterDescriptor,
)
from lmcache.v1.memory_management import MemoryObj
from lmcache.v1.platform import create_event_notifier
import lmcache.v1.memory_management as memory_management

_LAYOUT = MemoryLayoutDesc([torch.Size([1])], [torch.uint8])


def _key(index: int, group: int = 0) -> ObjectKey:
    """Build a deterministic test key."""
    return ObjectKey(ObjectKey.IntHash2Bytes(index), "peer-prefetch", 0, group)


class RecordingPeer(L2AdapterInterface):
    """Synchronous test peer exposing real completion event descriptors."""

    def __init__(self, keys: list[ObjectKey]) -> None:
        super().__init__()
        self.keys = set(keys)
        self.lookups: list[list[ObjectKey]] = []
        self.loads: list[list[ObjectKey]] = []
        self.on_lookup: Callable[[], None] = lambda: None
        self.on_load: Callable[[], None] = lambda: None
        self.lookup_results: dict[int, Bitmap] = {}
        self.load_results: dict[int, Bitmap] = {}
        self.lookup_event = create_event_notifier()
        self.load_event = create_event_notifier()
        self.store_event = create_event_notifier()
        self.next_id = 0

    def get_store_event_fd(self) -> int:
        return self.store_event.fileno()

    def get_lookup_and_lock_event_fd(self) -> int:
        return self.lookup_event.fileno()

    def get_load_event_fd(self) -> int:
        return self.load_event.fileno()

    def get_memory_tags(self) -> MemoryTags:
        return MemoryTags(MemorySegment.DRAM, MemoryResidency.REMOTE)

    def get_load_allocation_purpose(self) -> L1AllocationPurpose:
        return L1AllocationPurpose.PEER_RECEIVE

    def submit_lookup_and_lock_task(
        self, keys: list[ObjectKey], group_layout_descs: dict[int, MemoryLayoutDesc]
    ) -> L2TaskId:
        self.lookups.append(keys.copy())
        self.on_lookup()
        task_id = self.next_id
        self.next_id += 1
        result = Bitmap(len(keys))
        for index, key in enumerate(keys):
            if key in self.keys:
                result.set(index)
        self.lookup_results[task_id] = result
        self.lookup_event.notify()
        return task_id

    def query_lookup_and_lock_result(self, task_id: L2TaskId) -> Bitmap | None:
        return self.lookup_results.pop(task_id, None)

    def submit_load_task(
        self, keys: list[ObjectKey], objects: list[MemoryObj]
    ) -> L2TaskId:
        task_id = self.next_id
        self.next_id += 1
        self.loads.append(keys.copy())
        for obj in objects:
            obj.raw_data.fill_(7)
        self.on_load()
        self.load_results[task_id] = Bitmap(len(keys), len(keys))
        self.load_event.notify()
        return task_id

    def query_load_result(self, task_id: L2TaskId) -> Bitmap | None:
        return self.load_results.pop(task_id, None)

    def submit_unlock(self, keys: list[ObjectKey]) -> None:
        pass

    def submit_store_task(
        self, keys: list[ObjectKey], objects: list[MemoryObj]
    ) -> L2TaskId:
        raise NotImplementedError

    def pop_completed_store_tasks(self) -> dict[L2TaskId, L2StoreResult]:
        return {}

    def close(self) -> None:
        self.lookup_event.close()
        self.load_event.close()
        self.store_event.close()


@pytest.fixture
def local_managers(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[DramL1Manager]]:
    """Use CPU buffers for RAM and a simulated GDS locality owner."""
    monkeypatch.setattr(
        memory_management,
        "_allocate_cpu_memory",
        lambda size, *args, **kwargs: torch.empty(size, dtype=torch.uint8),
    )
    monkeypatch.setattr(memory_management, "_free_cpu_memory", lambda *a, **k: None)
    managers = [
        DramL1Manager(
            L1ManagerConfig(
                L1MemoryManagerConfig(32768, False, shm_name=""),
                tag=tag,
                peer_receive_reserve_bytes=4096 if tag == "ram" else 0,
            )
        )
        for tag in ["ram", "gds"]
    ]
    monkeypatch.setattr(
        managers[1],
        "get_memory_tags",
        lambda: MemoryTags(MemorySegment.GDS, MemoryResidency.LOCAL),
    )
    yield managers
    for manager in managers:
        manager.close()


def _store(manager: DramL1Manager, keys: list[ObjectKey]) -> list[MemoryObj]:
    """Make keys resident through the public write lifecycle."""
    result = manager.reserve_write(keys, [False] * len(keys), _LAYOUT)
    assert all(error == L1Error.SUCCESS for error, _obj in result.values())
    manager.finish_write(keys)
    return [result[key][1] for key in keys]


def test_peer_lookup_only_receives_ram_and_gds_misses_with_unequal_groups(
    local_managers: list[DramL1Manager],
) -> None:
    """Compact peer results scatter to the original mixed-hit grouped layout."""
    ram, gds = local_managers
    rows = [[_key(i, group) for i in range(3)] for group in range(2)]
    _store(ram, [rows[0][0], rows[1][0]])
    _store(gds, [rows[0][1]])
    config = MockL2AdapterConfig(0.001, 10)
    peer_keys = [rows[0][2], rows[1][1], rows[1][2]]
    peer = RecordingPeer(peer_keys)
    controller = PrefetchController(
        [manager for manager in local_managers],
        [L1ManagerDescriptor(m.l1_manager_id, m.config) for m in local_managers],
        [peer],
        [L2AdapterDescriptor(0, config)],
        DefaultPrefetchPolicy(),
        placement_coordinator=L1PlacementCoordinator(
            [manager for manager in local_managers]
        ),
    )
    controller.start()
    try:
        spec = PrefetchTaskSpec(
            [
                GroupedObjectKeys(keys, group, _LAYOUT)
                for group, keys in enumerate(rows)
            ],
            fetching_policy="full",
        )
        request = controller.submit_prefetch_request(spec)
        assert controller.wait_prefetch_result(request, 3)
        result = controller.query_prefetch_result(request)
        assert result is not None
        assert [row.get_indices_list() for row in result.hit_cells] == [
            [0, 1, 2],
            [0, 1, 2],
        ]
        assert peer.lookups == [peer_keys]
        for manager in local_managers:
            manager.finish_read([key for row in rows for key in row])
    finally:
        controller.stop()
        peer.close()


def test_peer_batch_larger_than_receive_reserve_returns_bounded_prefix(
    local_managers: list[DramL1Manager],
) -> None:
    """One available page admits one object instead of failing the whole batch."""
    ram, _gds = local_managers
    _store(ram, [_key(i + 100) for i in range(7)])
    keys = [_key(i) for i in range(3)]
    peer = RecordingPeer(keys)
    config = MockL2AdapterConfig(0.001, 10)
    controller = PrefetchController(
        [manager for manager in local_managers],
        [L1ManagerDescriptor(m.l1_manager_id, m.config) for m in local_managers],
        [peer],
        [L2AdapterDescriptor(0, config)],
        DefaultPrefetchPolicy(),
        placement_coordinator=L1PlacementCoordinator(
            [manager for manager in local_managers]
        ),
    )
    controller.start()
    try:
        request = controller.submit_prefetch_request(
            PrefetchTaskSpec(
                [GroupedObjectKeys(keys, 0, _LAYOUT)], fetching_policy="prefix"
            )
        )
        assert controller.wait_prefetch_result(request, 3)
        result = controller.query_prefetch_result(request)
        assert result is not None
        assert result.hit_cells[0].get_indices_list() == [0]
        assert ram.get_memory_usage()[0] == 32768
        ram.finish_read([keys[0]])
        assert ram.get_memory_usage()[0] == 28672
    finally:
        controller.stop()
        peer.close()


@pytest.mark.parametrize("lock_mode", [PrefetchLockMode.LOCK, PrefetchLockMode.NO_LOCK])
def test_ordinary_capacity_peer_load_stays_resident_after_consumer(
    local_managers: list[DramL1Manager],
    lock_mode: PrefetchLockMode,
) -> None:
    """A peer load uses ordinary RAM for retention while it is available."""
    ram, _gds = local_managers
    keys = [_key(0)]
    peer = RecordingPeer(keys)
    config = MockL2AdapterConfig(0.001, 10)
    controller = PrefetchController(
        [manager for manager in local_managers],
        [L1ManagerDescriptor(m.l1_manager_id, m.config) for m in local_managers],
        [peer],
        [L2AdapterDescriptor(0, config)],
        DefaultPrefetchPolicy(),
        placement_coordinator=L1PlacementCoordinator(
            [manager for manager in local_managers]
        ),
    )
    controller.start()
    try:
        request = controller.submit_prefetch_request(
            PrefetchTaskSpec([GroupedObjectKeys(keys, 0, _LAYOUT)], lock_mode=lock_mode)
        )
        assert controller.wait_prefetch_result(request, 3)
        result = controller.query_prefetch_result(request)
        assert result is not None
        assert result.hit_cells[0].popcount() == 1
        if lock_mode == PrefetchLockMode.LOCK:
            ram.finish_read(keys)
        result = ram.reserve_read(keys)
        assert result[keys[0]][0] == L1Error.SUCCESS
        ram.finish_read(keys)
    finally:
        controller.stop()
        peer.close()


def test_local_resident_arrival_during_lookup_replaces_peer_plan(
    local_managers: list[DramL1Manager],
) -> None:
    """A concurrent local arrival is acquired instead of staging a peer copy."""
    ram, gds = local_managers
    keys = [_key(0)]
    peer = RecordingPeer(keys)

    def arrive() -> None:
        _store(gds, keys)

    peer.on_lookup = arrive
    config = MockL2AdapterConfig(0.001, 10)
    controller = PrefetchController(
        [manager for manager in local_managers],
        [L1ManagerDescriptor(m.l1_manager_id, m.config) for m in local_managers],
        [peer],
        [L2AdapterDescriptor(0, config)],
        DefaultPrefetchPolicy(),
        placement_coordinator=L1PlacementCoordinator(
            [manager for manager in local_managers]
        ),
    )
    controller.start()
    try:
        request = controller.submit_prefetch_request(
            PrefetchTaskSpec([GroupedObjectKeys(keys, 0, _LAYOUT)])
        )
        assert controller.wait_prefetch_result(request, 3)
        result = controller.query_prefetch_result(request)
        assert result is not None
        assert result.hit_cells[0].popcount() == 1
        assert result.l1_hit_cells[0].popcount() == 1
        assert result.l2_hit_cells[0].popcount() == 0
        assert peer.loads == []
        assert ram.get_memory_usage()[0] == 0
        gds.finish_read(keys)
    finally:
        controller.stop()
        peer.close()


def test_uncertain_transfer_submission_quarantines_destination_and_adapter(
    local_managers: list[DramL1Manager], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unknown submission completion retains physical pins and adapter ownership."""
    ram, _gds = local_managers
    keys = [_key(0)]
    peer = RecordingPeer(keys)
    config = MockL2AdapterConfig(0.001, 10)
    pins: list[L1IOPin] = []
    acquire = ram.acquire_io_pin

    def capture_pin(
        key: ObjectKey, tag: str | None = None, memory_obj: MemoryObj | None = None
    ) -> L1IOPin | None:
        pin = acquire(key, tag=tag, memory_obj=memory_obj)
        if pin is not None:
            pins.append(pin)
        return pin

    def uncertain_submit() -> None:
        raise RuntimeError("transport completion unknown")

    monkeypatch.setattr(ram, "acquire_io_pin", capture_pin)
    peer.on_load = uncertain_submit
    controller = PrefetchController(
        [manager for manager in local_managers],
        [L1ManagerDescriptor(m.l1_manager_id, m.config) for m in local_managers],
        [peer],
        [L2AdapterDescriptor(0, config)],
        DefaultPrefetchPolicy(),
        placement_coordinator=L1PlacementCoordinator(
            [manager for manager in local_managers]
        ),
    )
    controller.start()
    try:
        request = controller.submit_prefetch_request(
            PrefetchTaskSpec([GroupedObjectKeys(keys, 0, _LAYOUT)])
        )
        assert controller.wait_prefetch_result(request, 3)
        result = controller.query_prefetch_result(request)
        assert result is not None
        assert result.hit_cells[0].popcount() == 0
        status = controller.report_status()
        assert status["quarantined_requests"] == 1
        assert status["quarantined_bytes"] == 1
        detached = controller.request_remove_adapter(0)
        assert not detached.wait(0.02)
        with pytest.raises(RuntimeError, match="pins"):
            ram.close()
    finally:
        controller.stop()
        peer.close()
        # This test transport performs no asynchronous I/O, so its pins can drain.
        for pin in pins:
            ram.release_io_pin(pin)
        ram.clear(force=True)


def test_adapter_detach_waits_for_background_ack_without_live_requests(
    local_managers: list[DramL1Manager],
) -> None:
    """Cleanup polling continues after the final request, until detach is safe."""
    acknowledged = Event()

    class CleanupPeer(RecordingPeer):
        pending = False

        def submit_unlock(self, keys: list[ObjectKey]) -> None:
            self.pending = True

        def poll_background_tasks(self) -> None:
            if acknowledged.is_set():
                self.pending = False

        def has_pending_background_tasks(self) -> bool:
            return self.pending

    keys = [_key(0)]
    peer = CleanupPeer(keys)
    config = MockL2AdapterConfig(0.001, 10)
    controller = PrefetchController(
        [manager for manager in local_managers],
        [L1ManagerDescriptor(m.l1_manager_id, m.config) for m in local_managers],
        [peer],
        [L2AdapterDescriptor(0, config)],
        DefaultPrefetchPolicy(),
        placement_coordinator=L1PlacementCoordinator(
            [manager for manager in local_managers]
        ),
    )
    controller.start()
    try:
        request = controller.submit_prefetch_request(
            PrefetchTaskSpec([GroupedObjectKeys(keys, 0, _LAYOUT)])
        )
        assert controller.wait_prefetch_result(request, 3)
        assert controller.query_prefetch_result(request) is not None
        detached = controller.request_remove_adapter(0)
        assert not detached.wait(0.02)
        acknowledged.set()
        peer.load_event.notify()
        assert detached.wait(1)
        local_managers[0].finish_read(keys)
    finally:
        controller.stop()
        peer.close()


def test_local_gds_hit_finishes_while_full_ram_peer_load_is_pending(
    local_managers: list[DramL1Manager],
) -> None:
    """RAM admission cannot block an unrelated request served entirely by GDS."""
    ram, gds = local_managers
    _store(ram, [_key(i + 100) for i in range(7)])
    local_key, remote_key = _key(50), _key(0)
    _store(gds, [local_key])
    started, finished = Event(), Event()

    class DelayedPeer(RecordingPeer):
        def query_load_result(self, task_id: L2TaskId) -> Bitmap | None:
            if not finished.is_set():
                return None
            return super().query_load_result(task_id)

    peer = DelayedPeer([remote_key])
    peer.on_load = started.set
    config = MockL2AdapterConfig(0.001, 10)
    controller = PrefetchController(
        [manager for manager in local_managers],
        [L1ManagerDescriptor(m.l1_manager_id, m.config) for m in local_managers],
        [peer],
        [L2AdapterDescriptor(0, config)],
        DefaultPrefetchPolicy(),
        placement_coordinator=L1PlacementCoordinator(
            [manager for manager in local_managers]
        ),
    )
    controller.start()
    try:
        remote_request = controller.submit_prefetch_request(
            PrefetchTaskSpec([GroupedObjectKeys([remote_key], 0, _LAYOUT)])
        )
        assert started.wait(1)
        assert ram.get_memory_usage()[0] == 32768
        local_request = controller.submit_prefetch_request(
            PrefetchTaskSpec([GroupedObjectKeys([local_key], 0, _LAYOUT)])
        )
        assert controller.wait_prefetch_result(local_request, 1)
        local_result = controller.query_prefetch_result(local_request)
        assert local_result is not None
        assert local_result.l1_hit_cells[0].popcount() == 1
        assert controller.query_prefetch_result(remote_request) is None
        finished.set()
        peer.load_event.notify()
        assert controller.wait_prefetch_result(remote_request, 1)
        assert controller.query_prefetch_result(remote_request) is not None
        ram.finish_read([remote_key])
        gds.finish_read([local_key])
    finally:
        finished.set()
        peer.load_event.notify()
        controller.stop()
        peer.close()


def test_warm_peer_load_cannot_report_reserve_only_buffer_as_warmed(
    local_managers: list[DramL1Manager],
) -> None:
    """Warm mode rejects receive-reserve overflow that would vanish on unlock."""
    ram, _gds = local_managers
    _store(ram, [_key(i + 100) for i in range(7)])
    keys = [_key(0)]
    peer = RecordingPeer(keys)
    config = MockL2AdapterConfig(0.001, 10)
    controller = PrefetchController(
        [manager for manager in local_managers],
        [L1ManagerDescriptor(m.l1_manager_id, m.config) for m in local_managers],
        [peer],
        [L2AdapterDescriptor(0, config)],
        DefaultPrefetchPolicy(),
        placement_coordinator=L1PlacementCoordinator(
            [manager for manager in local_managers]
        ),
    )
    controller.start()
    try:
        request = controller.submit_prefetch_request(
            PrefetchTaskSpec(
                [GroupedObjectKeys(keys, 0, _LAYOUT)],
                lock_mode=PrefetchLockMode.NO_LOCK,
            )
        )
        assert controller.wait_prefetch_result(request, 1)
        result = controller.query_prefetch_result(request)
        assert result is not None
        assert result.hit_cells[0].popcount() == 0
        assert peer.loads == []
        assert ram.get_memory_usage()[0] == 28672
        assert ram.reserve_read(keys)[keys[0]][0] == L1Error.KEY_NOT_EXIST
    finally:
        controller.stop()
        peer.close()
