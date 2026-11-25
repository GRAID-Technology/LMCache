# SPDX-License-Identifier: Apache-2.0
"""Opt-in hierarchy configuration and physical RAM receive budget."""

# Standard
import argparse
import time

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.distributed.api import L1AllocationPurpose, MemoryLayoutDesc, ObjectKey
from lmcache.v1.distributed.config import (
    EvictionConfig,
    GdsL1Config,
    L1ManagerConfig,
    L1MemoryManagerConfig,
    LocalHierarchyConfig,
    StorageManagerConfig,
    add_storage_manager_args,
    parse_args_to_config,
)
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.l1_manager import DramL1Manager
from lmcache.v1.distributed.l2_adapters.config import L2AdaptersConfig
from lmcache.v1.distributed.l2_adapters.mock_l2_adapter import (
    MockL2AdapterConfig,
)
from lmcache.v1.distributed.l2_adapters.p2p_l2_adapter import P2PL2AdapterConfig
from lmcache.v1.distributed.storage_manager import StorageManager, l1_owners_of
from tests.v1.distributed.utils import single_row_spec
import lmcache.v1.memory_management as memory_management


def test_peer_receive_reserve_charges_alignment_and_rolls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ordinary staging leaves physical pages for peer receives."""
    monkeypatch.setattr(
        memory_management,
        "_allocate_cpu_memory",
        lambda size, *args, **kwargs: torch.empty(size, dtype=torch.uint8),
    )
    monkeypatch.setattr(memory_management, "_free_cpu_memory", lambda *a, **k: None)
    config = L1ManagerConfig(
        L1MemoryManagerConfig(8192, False, shm_name=""),
        peer_receive_reserve_bytes=4096,
    )
    manager = DramL1Manager(config)
    layout = MemoryLayoutDesc(shapes=[torch.Size([1])], dtypes=[torch.uint8])
    keys = [ObjectKey(ObjectKey.IntHash2Bytes(i), "reserve", 0) for i in range(3)]
    try:
        assert (
            manager.reserve_write([keys[0]], [False], layout)[keys[0]][0]
            == L1Error.SUCCESS
        )
        assert (
            manager.reserve_write([keys[1]], [False], layout)[keys[1]][0]
            == L1Error.OUT_OF_MEMORY
        )
        assert manager.get_memory_usage()[0] == 4096
        result = manager.reserve_write(
            [keys[1]],
            [True],
            layout,
            purpose=L1AllocationPurpose.PEER_RECEIVE,
        )
        assert result[keys[1]][0] == L1Error.SUCCESS
        assert manager.is_write_temporary(keys[1])
        assert not manager.is_write_temporary(keys[0])
        assert manager.get_memory_usage()[0] == 8192
        assert manager.contains_keys(keys) == set(keys[:2])
        manager.finish_write_and_delete([keys[1]])
        assert manager.get_memory_usage()[0] == 4096
        manager.finish_write_and_delete([keys[0]])
        result = manager.reserve_write(
            [keys[2]],
            [True],
            layout,
            purpose=L1AllocationPurpose.PEER_RECEIVE,
        )
        assert result[keys[2]][0] == L1Error.SUCCESS
        assert not manager.is_write_temporary(keys[2])
    finally:
        manager.close()


def test_hierarchy_configuration_requires_ram_then_gds() -> None:
    """Tag order and unsupported phase-two demotion fail at configuration."""
    ram = L1ManagerConfig(L1MemoryManagerConfig(8192, False), tag="ram")
    gds = L1ManagerConfig(
        L1MemoryManagerConfig(0, False),
        tag="disk",
        gds_l1_config=GdsL1Config(file_location="/tmp/slab", size_in_bytes=8192),
    )
    hierarchy = LocalHierarchyConfig("ram", "disk", 4096 / 1024**3)
    config = StorageManagerConfig(
        ram,
        EvictionConfig("noop"),
        l1_manager_configs=[ram, gds],
        local_hierarchy=hierarchy,
    )
    assert config.l1_manager_configs[0].peer_receive_reserve_bytes == 4096
    with pytest.raises(ValueError, match="RAM then GDS"):
        StorageManagerConfig(
            gds,
            EvictionConfig("noop"),
            l1_manager_configs=[gds, ram],
            local_hierarchy=hierarchy,
        )
    hierarchy.demotion = True
    with pytest.raises(ValueError, match="RAM eviction"):
        StorageManagerConfig(
            ram,
            EvictionConfig("noop"),
            l1_manager_configs=[ram, gds],
            local_hierarchy=hierarchy,
        )


def test_io_pin_survives_force_delete_and_prevents_reuse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A retired DMA allocation remains physical until its last token releases."""
    monkeypatch.setattr(
        memory_management,
        "_allocate_cpu_memory",
        lambda size, *args, **kwargs: torch.empty(size, dtype=torch.uint8),
    )
    monkeypatch.setattr(memory_management, "_free_cpu_memory", lambda *a, **k: None)
    manager = DramL1Manager(
        L1ManagerConfig(L1MemoryManagerConfig(4096, False, shm_name=""))
    )
    key = ObjectKey(ObjectKey.IntHash2Bytes(1), "pins", 0)
    layout = MemoryLayoutDesc(shapes=[torch.Size([1])], dtypes=[torch.uint8])
    try:
        obj = manager.reserve_write([key], [False], layout, tag="writer")[key][1]
        pin = manager.acquire_io_pin(key, tag="writer", memory_obj=obj)
        assert pin is not None
        assert manager.acquire_io_pin(key, tag="other") is None
        assert manager.delete([key], force=True)[key] == L1Error.SUCCESS
        assert manager.get_memory_usage()[0] == 4096
        assert (
            manager.reserve_write([key], [False], layout)[key][0]
            == L1Error.KEY_NOT_WRITABLE
        )
        with pytest.raises(RuntimeError, match="pins"):
            manager.close()
        manager.release_io_pin(pin)
        manager.release_io_pin(pin)
        assert manager.get_memory_usage()[0] == 0
        assert manager.reserve_write([key], [False], layout)[key][0] == L1Error.SUCCESS
    finally:
        manager.close()


def test_hierarchy_splits_capacity_and_preserves_owner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Engine writes fill ordinary RAM, spill to GDS and reject duplicate keys."""
    monkeypatch.setattr(
        memory_management,
        "_allocate_cpu_memory",
        lambda size, *args, **kwargs: torch.empty(size, dtype=torch.uint8),
    )
    monkeypatch.setattr(memory_management, "_free_cpu_memory", lambda *a, **k: None)
    ram = L1ManagerConfig(L1MemoryManagerConfig(8192, False, shm_name=""), tag="ram")
    gds = L1ManagerConfig(
        L1MemoryManagerConfig(8192, False, shm_name=""),
        tag="disk",
        gds_l1_config=GdsL1Config(file_location="/tmp/slab", size_in_bytes=8192),
    )
    # Replace hardware construction only; exercise real allocation and L1 lifecycle.
    monkeypatch.setattr(
        "lmcache.v1.distributed.storage_manager.create_l1_managers",
        lambda configs: [DramL1Manager(c) for c in configs],
    )
    config = StorageManagerConfig(
        ram,
        EvictionConfig("noop"),
        l1_manager_configs=[ram, gds],
        local_hierarchy=LocalHierarchyConfig("ram", "disk", 4096 / 1024**3),
    )
    store = StorageManager(config)
    keys = [ObjectKey(ObjectKey.IntHash2Bytes(i), "placement", 0) for i in range(3)]
    layout = MemoryLayoutDesc(shapes=[torch.Size([1])], dtypes=[torch.uint8])
    try:
        objects = store.reserve_write(keys, layout)
        managers = store.l1_managers()
        assert len(objects) == 3
        assert objects[keys[0]].get_l1_manager() == managers[0].l1_manager_id
        assert objects[keys[1]].get_l1_manager() == managers[1].l1_manager_id
        assert objects[keys[2]].get_l1_manager() == managers[1].l1_manager_id
        assert store.reserve_write(keys, layout) == {}
        store.finish_write(keys, l1_owners_of(objects))
        assert managers[0].contains_keys(keys) == {keys[0]}
        assert managers[1].contains_keys(keys) == set(keys[1:])
        assert store.reserve_write(keys, layout) == {}
        handle = store.submit_prefetch_task(
            single_row_spec(
                keys,
                layout,
                allowed_l2_memory_tags=frozenset(),
            )
        )
        prefetched = store.query_prefetch_status(handle)
        assert prefetched is not None and prefetched.read_deadline is not None
        assert prefetched.read_deadline == handle.submit_time + 300
        with pytest.raises(ValueError, match="PrefetchResult.read_deadline"):
            store.finish_read_prefetched(keys, l1_owners=prefetched.l1_owners)
        with pytest.raises(ValueError, match="PrefetchResult.read_deadline"):
            with store.read_prefetched_results(keys, prefetched.l1_owners):
                pass
        with store.read_prefetched_results(
            keys,
            prefetched.l1_owners,
            read_deadline=prefetched.read_deadline,
        ) as read:
            assert read is not None and len(read) == len(keys)
        store.finish_read_prefetched(
            keys,
            l1_owners=prefetched.l1_owners,
            read_deadline=prefetched.read_deadline,
        )
        assert all(m.report_status()["read_locked_count"] == 0 for m in managers)
    finally:
        store.close()


def test_io_pin_keeps_temporary_resident_storage_until_release(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Read completion unpublishes temporary data without reusing pinned pages."""
    monkeypatch.setattr(
        memory_management,
        "_allocate_cpu_memory",
        lambda size, *args, **kwargs: torch.empty(size, dtype=torch.uint8),
    )
    monkeypatch.setattr(memory_management, "_free_cpu_memory", lambda *a, **k: None)
    manager = DramL1Manager(
        L1ManagerConfig(L1MemoryManagerConfig(4096, False, shm_name=""))
    )
    key = ObjectKey(ObjectKey.IntHash2Bytes(2), "pins", 0)
    layout = MemoryLayoutDesc(shapes=[torch.Size([1])], dtypes=[torch.uint8])
    try:
        manager.reserve_write([key], [True], layout)
        obj = manager.finish_write_and_reserve_read([key])[key][1]
        pin = manager.acquire_io_pin(key, memory_obj=obj)
        assert pin is not None
        manager.finish_read([key])
        assert manager.reserve_read([key])[key][0] == L1Error.KEY_NOT_EXIST
        assert manager.get_memory_usage()[0] == 4096
        manager.clear(force=True)
        assert manager.get_memory_usage()[0] == 4096
        manager.release_io_pin(pin)
        assert manager.get_memory_usage()[0] == 0
    finally:
        manager.close()


@pytest.mark.parametrize(
    "values",
    [
        [],
        {"ram_tag": "ram", "gds_tag": "disk", "p2p_receive_reserve_gb": "1"},
        {"ram_tag": "ram", "gds_tag": "disk", "p2p_receive_reserve_gb": True},
        {"ram_tag": "ram", "gds_tag": "disk", "p2p_receive_reserve_gb": float("nan")},
        {"ram_tag": "ram", "gds_tag": "disk", "p2p_receive_reserve_gb": 1, "extra": 0},
        {
            "ram_tag": "ram",
            "gds_tag": "disk",
            "p2p_receive_reserve_gb": 1,
            "demotion": "false",
        },
    ],
)
def test_hierarchy_rejects_invalid_json_values(values: object) -> None:
    """Invalid schemas fail before any storage resource construction."""
    with pytest.raises(ValueError):
        LocalHierarchyConfig.from_dict(values)


def test_hierarchy_rejects_legacy_l1_configuration() -> None:
    """Hierarchy tags cannot be silently ignored alongside legacy L1 flags."""
    parser = argparse.ArgumentParser()
    add_storage_manager_args(parser)
    args = parser.parse_args(
        [
            "--l1-size-gb",
            "1",
            "--eviction-policy",
            "LRU",
            "--local-hierarchy",
            '{"ram_tag":"ram","gds_tag":"disk","p2p_receive_reserve_gb":0}',
        ]
    )
    with pytest.raises(ValueError, match="requires --l1-manager"):
        parse_args_to_config(args)


def test_pinned_write_completion_outlives_write_lock_ttl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An allocation pin preserves tagged completion after its write TTL expires."""
    monkeypatch.setattr(
        memory_management,
        "_allocate_cpu_memory",
        lambda size, *args, **kwargs: torch.empty(size, dtype=torch.uint8),
    )
    monkeypatch.setattr(memory_management, "_free_cpu_memory", lambda *a, **k: None)
    manager = DramL1Manager(
        L1ManagerConfig(
            L1MemoryManagerConfig(4096, False, shm_name=""),
            write_ttl_seconds=0,
        )
    )
    key = ObjectKey(ObjectKey.IntHash2Bytes(8), "pins", 0)
    layout = MemoryLayoutDesc(shapes=[torch.Size([1])], dtypes=[torch.uint8])
    try:
        obj = manager.reserve_write([key], [False], layout, tag="gpu")[key][1]
        pin = manager.acquire_io_pin(key, tag="gpu", memory_obj=obj)
        assert pin is not None
        assert manager.report_status()["io_pin_count"] == 1
        assert manager.finish_write([key], tag="gpu")[key] == L1Error.SUCCESS
        manager.release_io_pin(pin)
        assert manager.report_status()["io_pin_count"] == 0
        assert manager.reserve_read([key])[key][0] == L1Error.SUCCESS
    finally:
        manager.close()


def test_storage_io_pin_batch_rolls_back_and_abort_checks_generation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stale member cannot leak prior pins or discard its replacement."""
    monkeypatch.setattr(
        memory_management,
        "_allocate_cpu_memory",
        lambda size, *args, **kwargs: torch.empty(size, dtype=torch.uint8),
    )
    monkeypatch.setattr(memory_management, "_free_cpu_memory", lambda *a, **k: None)
    config = L1ManagerConfig(L1MemoryManagerConfig(8192, False, shm_name=""))
    store = StorageManager(StorageManagerConfig(config, EvictionConfig("noop")))
    keys = [ObjectKey(ObjectKey.IntHash2Bytes(i), "generation", 0) for i in range(2)]
    layout = MemoryLayoutDesc(shapes=[torch.Size([1])], dtypes=[torch.uint8])
    manager = store.l1_managers()[0]
    try:
        old = store.reserve_write(keys, layout)
        manager.delete([keys[1]], force=True)
        replacement = store.reserve_write([keys[1]], layout)
        with pytest.raises(RuntimeError, match="removed or replaced"):
            store.acquire_write_io_pins(old)
        assert manager.report_status()["io_pin_count"] == 0
        store.abort_write(old)
        assert manager.contains_keys(keys) == {keys[1]}
        pins = store.acquire_write_io_pins(replacement)
        assert len(pins) == 1
        store.abort_write_by_owner(l1_owners_of(replacement))
        assert manager.get_memory_usage()[0] == 4096
        store.release_io_pins(pins)
        assert manager.get_memory_usage()[0] == 0
    finally:
        store.close()


def test_retired_pin_blocks_alternate_staging_admission(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Another writer cannot republish a key whose old I/O still holds storage."""
    monkeypatch.setattr(
        memory_management,
        "_allocate_cpu_memory",
        lambda size, *args, **kwargs: torch.empty(size, dtype=torch.uint8),
    )
    monkeypatch.setattr(memory_management, "_free_cpu_memory", lambda *a, **k: None)
    manager = DramL1Manager(
        L1ManagerConfig(
            L1MemoryManagerConfig(8192, False, shm_name=""),
        )
    )
    key = ObjectKey(ObjectKey.IntHash2Bytes(9), "pins", 0)
    layout = MemoryLayoutDesc(shapes=[torch.Size([1])], dtypes=[torch.uint8])
    try:
        manager.reserve_write([key], [True], layout, tag="first")
        manager.reserve_write([key], [False], layout, tag="alternate")
        obj = manager.finish_write_and_reserve_read([key], tag="first")[key][1]
        pin = manager.acquire_io_pin(key, memory_obj=obj)
        assert pin is not None
        manager.finish_read([key])
        assert (
            manager.finish_write([key], tag="alternate")[key]
            == L1Error.KEY_NOT_WRITABLE
        )
        assert manager.reserve_read([key])[key][0] == L1Error.KEY_NOT_EXIST
        assert manager.get_memory_usage()[0] == 4096
        manager.release_io_pin(pin)
        assert manager.get_memory_usage()[0] == 0
    finally:
        manager.close()


def test_expired_io_read_completion_does_not_consume_new_read_epoch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An old GPU terminal callback cannot unlock a post-expiry reader."""
    monkeypatch.setattr(
        memory_management,
        "_allocate_cpu_memory",
        lambda size, *args, **kwargs: torch.empty(size, dtype=torch.uint8),
    )
    monkeypatch.setattr(memory_management, "_free_cpu_memory", lambda *a, **k: None)
    manager = DramL1Manager(
        L1ManagerConfig(
            L1MemoryManagerConfig(4096, False, shm_name=""),
            read_ttl_seconds=1,
        )
    )
    key = ObjectKey(ObjectKey.IntHash2Bytes(10), "read-epoch", 0)
    layout = MemoryLayoutDesc(shapes=[torch.Size([1])], dtypes=[torch.uint8])
    try:
        manager.reserve_write([key], [True], layout)
        obj = manager.finish_write_and_reserve_read([key])[key][1]
        assert obj is not None
        old = manager.acquire_read_io_pin(key, obj)
        assert old is not None
        deadline = time.monotonic() + 1
        time.sleep(1.05)
        assert manager.acquire_read_io_pin(key, obj) is None
        assert manager.reserve_read([key])[key][0] == L1Error.SUCCESS
        assert manager.acquire_read_io_pin(key, obj, read_deadline=deadline) is None
        assert (
            manager.finish_read([key], read_deadline=deadline)[key]
            == L1Error.KEY_IN_WRONG_STATE
        )
        new = manager.acquire_read_io_pin(key, obj)
        assert new is not None
        assert manager.finish_read_with_io_pin(old) == L1Error.KEY_IN_WRONG_STATE
        manager.release_io_pin(old)
        assert manager.unsafe_read([key])[key][0] == L1Error.SUCCESS
        assert manager.get_memory_usage()[0] == 4096
        assert manager.finish_read_with_io_pin(new) == L1Error.SUCCESS
        assert manager.get_memory_usage()[0] == 4096
        manager.release_io_pin(new)
        assert manager.get_memory_usage()[0] == 0
    finally:
        manager.close()


@pytest.mark.parametrize("initial", [True, False])
def test_hierarchy_enables_pinned_protocol_for_static_and_runtime_peer(
    monkeypatch: pytest.MonkeyPatch,
    initial: bool,
) -> None:
    """Every configured peer adapter uses physical allocation pins in a hierarchy."""
    monkeypatch.setattr(
        memory_management,
        "_allocate_cpu_memory",
        lambda size, *args, **kwargs: torch.empty(size, dtype=torch.uint8),
    )
    monkeypatch.setattr(memory_management, "_free_cpu_memory", lambda *a, **k: None)
    ram = L1ManagerConfig(L1MemoryManagerConfig(8192, False, shm_name=""), tag="ram")
    disk = L1ManagerConfig(
        L1MemoryManagerConfig(8192, False, shm_name=""),
        tag="disk",
        gds_l1_config=GdsL1Config("/unused", 8192),
    )
    peer = P2PL2AdapterConfig("tcp://127.0.0.1:1", "tcp://127.0.0.1:2")
    seen = []

    def create_adapter(config: object, desc: object) -> None:
        assert config is peer
        seen.append(peer.use_io_pins)
        raise RuntimeError("intercepted pinned peer factory")

    monkeypatch.setattr(
        "lmcache.v1.distributed.storage_manager.create_l1_managers",
        lambda configs: [DramL1Manager(c) for c in configs],
    )
    monkeypatch.setattr(
        "lmcache.v1.distributed.storage_manager.create_l2_adapter",
        create_adapter,
    )
    config = StorageManagerConfig(
        ram,
        EvictionConfig("noop"),
        l1_manager_configs=[ram, disk],
        l2_adapter_config=L2AdaptersConfig([peer] if initial else []),
        local_hierarchy=LocalHierarchyConfig("ram", "disk", 4096 / 1024**3),
    )
    if initial:
        with pytest.raises(RuntimeError, match="intercepted pinned peer factory"):
            StorageManager(config)
        assert seen == [True]
        assert peer.use_io_pins
        return
    store = StorageManager(config)
    try:
        with pytest.raises(RuntimeError, match="intercepted pinned peer factory"):
            store.add_l2_adapter(peer)
        assert seen == [True]
        assert peer.use_io_pins
        with pytest.raises(ValueError, match="only peer L2 adapters"):
            store.add_l2_adapter(MockL2AdapterConfig(1, 1))
    finally:
        store.close()
