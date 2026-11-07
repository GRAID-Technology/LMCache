# SPDX-License-Identifier: Apache-2.0
"""Public-contract tests for RAM-first local hierarchy allocation."""

# Standard
from collections.abc import Iterator

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.distributed.api import (
    L1AllocationPurpose,
    MemoryLayoutDesc,
    ObjectKey,
)
from lmcache.v1.distributed.config import (
    EvictionConfig,
    GdsL1Config,
    L1ManagerConfig,
    L1MemoryManagerConfig,
    LocalHierarchyConfig,
    StorageManagerConfig,
)
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.l1_manager.base import BaseL1Manager
from lmcache.v1.distributed.l1_manager.dram import DramL1Manager
import lmcache.v1.memory_management as memory_management

pytestmark = pytest.mark.no_shared_allocator

LAYOUT = MemoryLayoutDesc(shapes=[torch.Size([1024])], dtypes=[torch.float32])


def _key(index: int) -> ObjectKey:
    """Create a deterministic object key."""
    return ObjectKey(ObjectKey.IntHash2Bytes(index), "hierarchy-test", 0)


@pytest.fixture
def ram_manager(monkeypatch: pytest.MonkeyPatch) -> Iterator[BaseL1Manager]:
    """Create a CPU-backed L1 manager with a small peer reserve."""
    monkeypatch.setattr(
        memory_management,
        "_allocate_cpu_memory",
        lambda size, *args, **kwargs: torch.empty(size, dtype=torch.uint8),
    )
    monkeypatch.setattr(memory_management, "_free_cpu_memory", lambda *a, **k: None)
    manager = DramL1Manager(
        L1ManagerConfig(
            L1MemoryManagerConfig(size_in_bytes=8192, use_lazy=False, shm_name=""),
            tag="ram",
            peer_receive_reserve_bytes=4096,
        )
    )
    yield manager
    manager.close()


def test_reserved_ram_is_unavailable_to_engine_store_but_available_to_peer(
    ram_manager: BaseL1Manager,
) -> None:
    """Ordinary writes preserve the reserve while peer receives can use it."""
    assert ram_manager.get_capacity_bytes() == 8192
    ordinary = ram_manager.reserve_write(
        [_key(1)], [False], LAYOUT, purpose=L1AllocationPurpose.ENGINE_STORE
    )
    denied = ram_manager.reserve_write(
        [_key(2)], [False], LAYOUT, purpose=L1AllocationPurpose.ENGINE_STORE
    )
    assert ordinary[_key(1)][0] == L1Error.SUCCESS
    assert denied[_key(2)][0] == L1Error.OUT_OF_MEMORY
    assert ram_manager.get_memory_usage()[0] == 4096

    peer = ram_manager.reserve_write(
        [_key(3)], [False], LAYOUT, purpose=L1AllocationPurpose.PEER_RECEIVE
    )
    assert peer[_key(3)][0] == L1Error.SUCCESS
    assert ram_manager.get_memory_usage()[0] == 8192


def test_duplicate_keys_do_not_consume_more_reservation_budget(
    ram_manager: BaseL1Manager,
) -> None:
    """A duplicate reservation is reported as conflict without allocating."""
    first = ram_manager.reserve_write([_key(1)], [False], LAYOUT)
    assert first[_key(1)][0] == L1Error.SUCCESS
    usage = ram_manager.get_memory_usage()[0]

    duplicate = ram_manager.reserve_write([_key(1)], [False], LAYOUT)
    assert duplicate[_key(1)][0] == L1Error.KEY_NOT_WRITABLE
    assert ram_manager.get_memory_usage()[0] == usage


def test_multiple_pins_retain_retired_allocation_until_last_release(
    ram_manager: BaseL1Manager,
) -> None:
    """Releasing pins in any order frees storage only after the final token."""
    object_key = _key(10)
    reserved = ram_manager.reserve_write([object_key], [False], LAYOUT)
    assert reserved[object_key][0] == L1Error.SUCCESS
    assert ram_manager.finish_write([object_key])[object_key] == L1Error.SUCCESS
    memory_obj = reserved[object_key][1]
    first = ram_manager.acquire_io_pin(object_key, memory_obj=memory_obj)
    second = ram_manager.acquire_io_pin(object_key, memory_obj=memory_obj)
    assert first is not None and second is not None

    assert ram_manager.delete([object_key], force=True)[object_key] == L1Error.SUCCESS
    assert ram_manager.get_memory_usage()[0] == 4096
    ram_manager.release_io_pin(second)
    assert ram_manager.get_memory_usage()[0] == 4096
    ram_manager.release_io_pin(first)
    assert ram_manager.get_memory_usage()[0] == 0
    ram_manager.release_io_pin(first)
    assert ram_manager.get_memory_usage()[0] == 0


def test_pin_owner_is_checked_and_stale_release_cannot_free_reused_key(
    ram_manager: BaseL1Manager, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pin is bound to its L1 owner and one allocation lifetime."""
    other = DramL1Manager(
        L1ManagerConfig(L1MemoryManagerConfig(8192, False, shm_name=""), tag="other")
    )
    object_key = _key(11)
    try:
        reserved = ram_manager.reserve_write([object_key], [False], LAYOUT)
        assert ram_manager.finish_write([object_key])[object_key] == L1Error.SUCCESS
        memory_obj = reserved[object_key][1]
        pin = ram_manager.acquire_io_pin(object_key, memory_obj=memory_obj)
        assert pin is not None
        with pytest.raises(ValueError, match="another manager"):
            other.release_io_pin(pin)

        assert (
            ram_manager.delete([object_key], force=True)[object_key] == L1Error.SUCCESS
        )
        assert ram_manager.get_memory_usage()[0] == 4096
        ram_manager.release_io_pin(pin)
        replacement = ram_manager.reserve_write([object_key], [False], LAYOUT)
        assert replacement[object_key][0] == L1Error.SUCCESS
        assert replacement[object_key][1] is not memory_obj
        ram_manager.release_io_pin(pin)
        assert ram_manager.get_memory_usage()[0] == 4096
    finally:
        other.close()


def test_force_clear_retires_pinned_staging_allocation(
    ram_manager: BaseL1Manager,
) -> None:
    """Force clear removes a staging key while its pinned bytes stay allocated."""
    object_key = _key(12)
    reserved = ram_manager.reserve_write([object_key], [False], LAYOUT, tag="writer")
    memory_obj = reserved[object_key][1]
    pin = ram_manager.acquire_io_pin(object_key, tag="writer", memory_obj=memory_obj)
    assert pin is not None
    assert ram_manager.is_write_temporary(object_key, tag="writer") is False

    ram_manager.clear(force=True)
    assert ram_manager.contains_keys([object_key]) == {object_key}
    assert ram_manager.get_memory_usage()[0] == 4096
    ram_manager.release_io_pin(pin)
    assert ram_manager.contains_keys([object_key]) == set()
    assert ram_manager.get_memory_usage()[0] == 0


def test_hierarchy_rejects_missing_or_misordered_l1_managers() -> None:
    """Hierarchy mode requires the explicitly named RAM and GDS managers."""
    ram = L1ManagerConfig(
        L1MemoryManagerConfig(size_in_bytes=8192, use_lazy=False, shm_name=""),
        tag="ram",
    )
    with pytest.raises(ValueError, match="exactly one RAM and one GDS"):
        StorageManagerConfig(
            l1_manager_config=ram,
            l1_manager_configs=[ram],
            eviction_config=EvictionConfig("noop"),
            local_hierarchy=LocalHierarchyConfig("ram", "gds", 1.0),
        )


def test_hierarchy_rejects_reserve_that_consumes_the_ram_pool() -> None:
    """Peer reserve must leave some capacity for ordinary RAM writes."""
    ram = L1ManagerConfig(
        L1MemoryManagerConfig(size_in_bytes=8192, use_lazy=False, shm_name=""),
        tag="ram",
    )
    gds = L1ManagerConfig(
        L1MemoryManagerConfig(size_in_bytes=8192, use_lazy=False, shm_name=""),
        gds_l1_config=GdsL1Config("/tmp/gds", 8192),
        tag="gds",
    )
    with pytest.raises(ValueError, match="reserve must fit"):
        StorageManagerConfig(
            l1_manager_config=ram,
            l1_manager_configs=[ram, gds],
            eviction_config=EvictionConfig("noop"),
            local_hierarchy=LocalHierarchyConfig("ram", "gds", 2.0),
        )
