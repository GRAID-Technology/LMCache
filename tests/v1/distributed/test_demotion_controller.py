# SPDX-License-Identifier: Apache-2.0
"""Local manager transactions and bounded pressure demotion contracts."""

# Standard
from collections.abc import Iterator
from dataclasses import dataclass, field
import threading
import time

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
from lmcache.v1.distributed.config import (
    EvictionConfig,
    L1ManagerConfig,
    L1MemoryManagerConfig,
)
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.l1_manager import DramL1Manager
from lmcache.v1.distributed.l1_manager.placement import L1PlacementCoordinator
from lmcache.v1.distributed.storage_controllers import (
    demotion_controller as demotion_mod,
)
from lmcache.v1.distributed.storage_controllers.demotion_controller import (
    RamToGdsDemotionController,
)
from lmcache.v1.memory_management import MemoryObj
import lmcache.v1.memory_management as memory_management

pytestmark = pytest.mark.no_shared_allocator


@dataclass
class CopyProvider:
    """Quiescent CPU copy substitute for the generic provider contract."""

    fail: bool = False
    copies: int = 0

    def copy(self, source: MemoryObj, destination: MemoryObj) -> None:
        """Copy bytes synchronously, or report a quiescent storage failure."""
        self.copies += 1
        if self.fail:
            raise OSError("simulated quiescent failure")
        source_tensor = source.raw_tensor
        destination_tensor = destination.raw_tensor
        assert source_tensor is not None and destination_tensor is not None
        destination_tensor.copy_(source_tensor)

    def report_status(self) -> dict[str, object]:
        """Expose the required generic staging status."""
        return {"copies": self.copies, "staging_capacity_bytes": 0}

    def close(self) -> None:
        """CPU copies leave no asynchronous resources."""


@dataclass
class BlockingCopyProvider(CopyProvider):
    """Expose physical copy boundaries without holding manager locks."""

    entered: threading.Event = field(default_factory=threading.Event)
    allow_completion: threading.Event = field(default_factory=threading.Event)
    completed: threading.Event = field(default_factory=threading.Event)
    closed: threading.Event = field(default_factory=threading.Event)

    def copy(self, source: MemoryObj, destination: MemoryObj) -> None:
        """Hold a quiescent CPU copy until the test allows validated completion."""
        self.entered.set()
        if not self.allow_completion.wait(5):
            raise OSError("test copy barrier was not released")
        super().copy(source, destination)
        self.completed.set()

    def close(self) -> None:
        """Record provider closure after physical copy completion."""
        self.closed.set()


@pytest.fixture
def managers(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[tuple[DramL1Manager, DramL1Manager]]:
    """Use two real lifecycle managers with CPU allocation instead of host pinning."""
    monkeypatch.setattr(
        memory_management,
        "_allocate_cpu_memory",
        lambda size, *args, **kwargs: torch.empty(size, dtype=torch.uint8),
    )
    monkeypatch.setattr(
        memory_management, "_free_cpu_memory", lambda *args, **kwargs: None
    )
    policy = EvictionConfig("LRU", trigger_watermark=0.1, eviction_ratio=1.0)
    ram = DramL1Manager(
        L1ManagerConfig(
            L1MemoryManagerConfig(40 * 4096, False, shm_name=""),
            tag="ram",
            eviction=policy,
        )
    )
    gds = DramL1Manager(
        L1ManagerConfig(
            L1MemoryManagerConfig(4096, False, shm_name=""),
            tag="gds",
            eviction=policy,
        )
    )
    yield ram, gds
    ram.close()
    gds.close()


def _store(manager: DramL1Manager, index: int) -> ObjectKey:
    """Admit one physical page through the manager's public write interface."""
    key = ObjectKey(ObjectKey.IntHash2Bytes(index), "demotion", 0)
    layout = MemoryLayoutDesc([torch.Size([4096])], [torch.uint8])
    error, obj = manager.reserve_write([key], [False], layout)[key]
    assert error == L1Error.SUCCESS and obj is not None
    manager.finish_write([key])
    return key


def test_pressure_demotes_and_reclaims_full_destination(
    managers: tuple[DramL1Manager, DramL1Manager],
) -> None:
    """A full slab reuses eligible eviction while permanent RAM data is preserved."""
    ram, gds = managers
    provider = CopyProvider()
    controller = RamToGdsDemotionController(
        ram,
        gds,
        L1PlacementCoordinator([ram, gds]),
        EvictionConfig("LRU", trigger_watermark=0.01, eviction_ratio=1.0),
        provider,
    )
    old = _store(gds, 99)
    key = _store(ram, 1)
    try:
        assert controller.demote_once()
        assert ram.contains_keys([key]) == set()
        assert gds.contains_keys([key, old]) == {key}
        assert controller.report_status()["successes"] == 1
        assert controller.report_status()["retired_ram_bytes_total"] == 4096
    finally:
        controller.stop()


def test_quiescent_failure_retains_source_and_discards_destination(
    managers: tuple[DramL1Manager, DramL1Manager],
) -> None:
    """Failed validated copies cannot make an unpublished destination readable."""
    ram, gds = managers
    provider = CopyProvider(fail=True)
    controller = RamToGdsDemotionController(
        ram,
        gds,
        L1PlacementCoordinator([ram, gds]),
        EvictionConfig("LRU", trigger_watermark=0.01, eviction_ratio=1.0),
        provider,
    )
    key = _store(ram, 1)
    try:
        assert not controller.demote_once()
        assert ram.contains_keys([key]) == {key}
        assert gds.contains_keys([key]) == set()
        assert ram.report_status()["io_pin_count"] == 0
        assert not controller.demote_once()
        assert provider.copies == 1
        assert controller.report_status()["backoffs"] == 1
    finally:
        controller.stop()


def test_more_than_candidate_bound_pinned_victims_do_not_starve_idle_data(
    managers: tuple[DramL1Manager, DramL1Manager],
) -> None:
    """Skipped physical consumers rotate without a growing failed-key index."""
    ram, gds = managers
    provider = CopyProvider()
    controller = RamToGdsDemotionController(
        ram,
        gds,
        L1PlacementCoordinator([ram, gds]),
        EvictionConfig("LRU", trigger_watermark=0.01, eviction_ratio=1.0),
        provider,
    )
    keys = [_store(ram, i) for i in range(35)]
    pins = [ram.acquire_io_pin(key) for key in keys[:-1]]
    try:
        assert all(pin is not None for pin in pins)
        assert not controller.demote_once()
        time.sleep(1.05)
        assert controller.demote_once()
        assert gds.contains_keys(keys) == {keys[-1]}
        assert ram.contains_keys(keys) == set(keys[:-1])
        assert provider.copies == 1
    finally:
        for pin in pins:
            if pin is not None:
                ram.release_io_pin(pin)
        controller.stop()


def _run_migration(
    controller: RamToGdsDemotionController,
) -> tuple[threading.Thread, list[bool], threading.Event]:
    """Start one public migration call and expose its terminal result."""
    results: list[bool] = []
    finished = threading.Event()

    def run() -> None:
        results.append(controller.demote_once())
        finished.set()

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, results, finished


def test_logical_reader_during_copy_delays_publication_until_release(
    managers: tuple[DramL1Manager, DramL1Manager],
) -> None:
    """A lookup's original RAM owner remains valid throughout migration copy."""
    ram, gds = managers
    provider = BlockingCopyProvider()
    controller = RamToGdsDemotionController(
        ram,
        gds,
        L1PlacementCoordinator([ram, gds]),
        EvictionConfig("LRU", trigger_watermark=0.01, eviction_ratio=1.0),
        provider,
    )
    key = _store(ram, 1)
    thread, results, finished = _run_migration(controller)
    read_locked = False
    try:
        assert provider.entered.wait(2)
        assert ram.reserve_read([key])[key][0] == L1Error.SUCCESS
        read_locked = True
        assert not controller.demote_once()
        provider.allow_completion.set()
        assert provider.completed.wait(2)
        assert not finished.wait(0.2)
        assert ram.unsafe_read([key])[key][0] == L1Error.SUCCESS
        assert gds.reserve_read([key])[key][0] == L1Error.KEY_NOT_EXIST
        assert ram.finish_read([key])[key] == L1Error.SUCCESS
        read_locked = False
        thread.join(2)
        assert not thread.is_alive() and results == [True]
        assert ram.reserve_read([key])[key][0] == L1Error.KEY_NOT_EXIST
        assert gds.reserve_read([key])[key][0] == L1Error.SUCCESS
        gds.finish_read([key])
    finally:
        provider.allow_completion.set()
        if read_locked:
            ram.finish_read([key])
        thread.join(5)
        controller.stop()


def test_physical_pin_during_copy_defers_ram_reclamation_after_publication(
    managers: tuple[DramL1Manager, DramL1Manager],
) -> None:
    """Logical retirement cannot recycle pages an existing I/O consumer owns."""
    ram, gds = managers
    provider = BlockingCopyProvider()
    controller = RamToGdsDemotionController(
        ram,
        gds,
        L1PlacementCoordinator([ram, gds]),
        EvictionConfig("LRU", trigger_watermark=0.01, eviction_ratio=1.0),
        provider,
    )
    key = _store(ram, 1)
    thread, results, _ = _run_migration(controller)
    pin = None
    try:
        assert provider.entered.wait(2)
        pin = ram.acquire_io_pin(key)
        assert pin is not None
        provider.allow_completion.set()
        thread.join(2)
        assert not thread.is_alive() and results == [True]
        assert ram.reserve_read([key])[key][0] == L1Error.KEY_NOT_EXIST
        assert gds.reserve_read([key])[key][0] == L1Error.SUCCESS
        gds.finish_read([key])
        assert ram.get_memory_usage()[0] == 4096
        assert ram.report_status()["retired_bytes"] == 4096
        ram.release_io_pin(pin)
        pin = None
        assert ram.get_memory_usage()[0] == 0
    finally:
        provider.allow_completion.set()
        thread.join(5)
        if pin is not None:
            ram.release_io_pin(pin)
        controller.stop()


def test_force_invalidation_during_copy_never_resurrects_destination(
    managers: tuple[DramL1Manager, DramL1Manager],
) -> None:
    """Deleting the pinned source cancels publication even after a valid copy."""
    ram, gds = managers
    provider = BlockingCopyProvider()
    controller = RamToGdsDemotionController(
        ram,
        gds,
        L1PlacementCoordinator([ram, gds]),
        EvictionConfig("LRU", trigger_watermark=0.01, eviction_ratio=1.0),
        provider,
    )
    key = _store(ram, 1)
    thread, results, _ = _run_migration(controller)
    try:
        assert provider.entered.wait(2)
        assert ram.delete([key], force=True)[key] == L1Error.SUCCESS
        assert ram.get_memory_usage()[0] == 4096
        assert gds.reserve_read([key])[key][0] == L1Error.KEY_NOT_EXIST
        provider.allow_completion.set()
        thread.join(2)
        assert not thread.is_alive() and results == [False]
        assert ram.contains_keys([key]) == set()
        assert gds.contains_keys([key]) == set()
        assert ram.get_memory_usage()[0] == gds.get_memory_usage()[0] == 0
        assert controller.report_status()["successes"] == 0
    finally:
        provider.allow_completion.set()
        thread.join(5)
        controller.stop()


def test_healthy_stop_drains_copy_before_closing_provider(
    managers: tuple[DramL1Manager, DramL1Manager],
) -> None:
    """Shutdown waits for known physical completion and then releases both pins."""
    ram, gds = managers
    provider = BlockingCopyProvider()
    controller = RamToGdsDemotionController(
        ram,
        gds,
        L1PlacementCoordinator([ram, gds]),
        EvictionConfig("LRU", trigger_watermark=0.01, eviction_ratio=1.0),
        provider,
    )
    _store(ram, 1)
    thread, results, _ = _run_migration(controller)
    stop_started = threading.Event()
    stop_finished = threading.Event()
    errors: list[Exception] = []

    def stop() -> None:
        stop_started.set()
        try:
            controller.stop()
        except Exception as exc:
            errors.append(exc)
        finally:
            stop_finished.set()

    stopper = threading.Thread(target=stop, daemon=True)
    try:
        assert provider.entered.wait(2)
        stopper.start()
        assert stop_started.wait(2)
        assert not stop_finished.wait(0.2)
        assert not provider.closed.is_set()
        provider.allow_completion.set()
        thread.join(2)
        stopper.join(2)
        assert not thread.is_alive() and not stopper.is_alive()
        assert results == [True] and errors == []
        assert provider.completed.is_set() and provider.closed.is_set()
        assert ram.report_status()["io_pin_count"] == 0
        assert gds.report_status()["io_pin_count"] == 0
    finally:
        provider.allow_completion.set()
        thread.join(5)
        if stopper.ident is not None:
            stopper.join(5)
        controller.stop()


def test_full_gds_with_locked_resident_retains_ram_and_backs_off(
    managers: tuple[DramL1Manager, DramL1Manager],
) -> None:
    """Capacity failure cannot evict active slab readers or consume source data."""
    ram, gds = managers
    provider = CopyProvider()
    controller = RamToGdsDemotionController(
        ram,
        gds,
        L1PlacementCoordinator([ram, gds]),
        EvictionConfig("LRU", trigger_watermark=0.01, eviction_ratio=1.0),
        provider,
    )
    old = _store(gds, 99)
    error, original = gds.reserve_read([old])[old]
    assert error == L1Error.SUCCESS and original is not None
    tensor = original.raw_tensor
    assert tensor is not None
    tensor.fill_(19)
    key = _store(ram, 1)
    try:
        assert not controller.demote_once()
        assert provider.copies == 0
        assert ram.reserve_read([key])[key][0] == L1Error.SUCCESS
        ram.finish_read([key])
        assert gds.unsafe_read([old])[old][1] is original
        assert torch.all(tensor == 19)
        assert gds.contains_keys([key, old]) == {old}
        assert gds.get_memory_usage()[0] == 4096
        for manager in (ram, gds):
            status = manager.report_status()
            assert status["io_pin_count"] == 0
            assert status["staging_object_count"] == 0
        status = controller.report_status()
        assert status["successes"] == 0 and status["failures"] == 1
        assert status["backoffs"] == 1
        retry_at = status["next_retry_at"]
        assert isinstance(retry_at, float) and retry_at > time.monotonic()
        assert not controller.demote_once()
        assert provider.copies == 0
    finally:
        gds.finish_read([old])
        controller.stop()


def test_completed_copy_commit_wait_timeout_preserves_original_reader(
    managers: tuple[DramL1Manager, DramL1Manager],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A completed destination is discarded when source read leases outlive commit."""
    monkeypatch.setattr(demotion_mod, "_COMMIT_WAIT_SECONDS", 0.1)
    ram, gds = managers
    provider = BlockingCopyProvider()
    controller = RamToGdsDemotionController(
        ram,
        gds,
        L1PlacementCoordinator([ram, gds]),
        EvictionConfig("LRU", trigger_watermark=0.01, eviction_ratio=1.0),
        provider,
    )
    key = _store(ram, 1)
    thread, results, _ = _run_migration(controller)
    read_locked = False
    try:
        assert provider.entered.wait(2)
        assert ram.reserve_read([key])[key][0] == L1Error.SUCCESS
        read_locked = True
        provider.allow_completion.set()
        assert provider.completed.wait(2)
        thread.join(2)
        assert not thread.is_alive() and results == [False]
        assert provider.copies == 1
        assert ram.unsafe_read([key])[key][0] == L1Error.SUCCESS
        assert gds.contains_keys([key]) == set()
        assert gds.get_memory_usage()[0] == 0
        assert ram.get_memory_usage()[0] == 4096
        assert ram.report_status()["io_pin_count"] == 0
        assert gds.report_status()["io_pin_count"] == 0
        status = controller.report_status()
        assert status["successes"] == 0 and status["failures"] == 1
        assert status["quarantined"] is False
        assert status["in_flight_bytes"] == 0
    finally:
        provider.allow_completion.set()
        if read_locked:
            ram.finish_read([key])
        thread.join(5)
        controller.stop()
