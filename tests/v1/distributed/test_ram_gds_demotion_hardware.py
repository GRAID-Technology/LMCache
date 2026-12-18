# SPDX-License-Identifier: Apache-2.0
"""Opt-in single-node CUDA/GDS RAM pressure demotion integration tests."""

# Standard
from typing import cast
import ctypes
import os
import shutil
import tempfile
import time

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.distributed.api import (
    GroupedObjectKeys,
    MemoryLayoutDesc,
    MemoryResidency,
    MemorySegment,
    MemoryTags,
    ObjectKey,
    PrefetchTaskSpec,
)
from lmcache.v1.distributed.config import (
    EvictionConfig,
    GdsL1Config,
    L1ManagerConfig,
    L1MemoryManagerConfig,
    LocalHierarchyConfig,
    StorageManagerConfig,
)
from lmcache.v1.distributed.storage_manager import StorageManager, l1_owners_of
from lmcache.v1.gpu_connector import gpu_ops
from lmcache.v1.gpu_connector.gds_context import (
    deregister_gds_gpu_buffer,
    get_gds_object_alignment,
    register_gds_gpu_buffer,
)
from lmcache.v1.gpu_connector.migration import GDSMigrationCopyProvider
from lmcache.v1.platform import torch_dev, torch_device_type

_DEVICE = os.environ.get("UGDS_TEST_DEVICE", "")
_RUN_ENABLED = os.environ.get("LMCACHE_RUN_DEMOTION_UGDS_TEST") == "1"


def _ugds_available() -> bool:
    """Return whether the uGDS shared object loads in this process."""
    try:
        ctypes.CDLL("libugds.so")
    except OSError:
        return False
    return True


_GRAID_DIR = os.environ.get("GRAID_DEMOTION_TEST_DIR", "")
_requires_ugds = pytest.mark.skipif(
    not _RUN_ENABLED
    or not _DEVICE
    or not os.path.exists(_DEVICE)
    or torch_device_type != "cuda"
    or not torch_dev.is_available()
    or not _ugds_available(),
    reason=(
        "requires LMCACHE_RUN_DEMOTION_UGDS_TEST=1, UGDS_TEST_DEVICE, CUDA, "
        "and libugds.so"
    ),
)

_GDS_SLAB_BYTES = 64 << 20
_RAM_BYTES = 32 << 20
_PRESSURE_TIMEOUT_S = 45.0


def _key(index: int) -> ObjectKey:
    """Return a deterministic cache key for this test module."""
    return ObjectKey(ObjectKey.IntHash2Bytes(index), "ram-gds-demotion-hw", 0)


def _storage_manager(
    ram_bytes: int, *, backend: str = "ugds", location: str = _DEVICE
) -> StorageManager:
    """Create a real CUDA/GDS hierarchy with a bounded RAM pressure pool.

    Args:
        ram_bytes: Physical RAM pool size.
        backend: GDS backend under test.
        location: Raw uGDS device or private Graid slab directory.
    Returns:
        An active StorageManager whose demotion worker starts automatically.
    """
    eviction = EvictionConfig(
        "LRU",
        trigger_watermark=0.5,
        eviction_ratio=0.5,
    )
    ram = L1ManagerConfig(
        L1MemoryManagerConfig(ram_bytes, use_lazy=False, shm_name=""),
        tag="ram",
        eviction=eviction,
    )
    gds = L1ManagerConfig(
        L1MemoryManagerConfig(0, use_lazy=False),
        gds_l1_config=GdsL1Config(
            file_location=location,
            size_in_bytes=_GDS_SLAB_BYTES,
            backend=backend,
        ),
        tag="gds",
        eviction=eviction,
    )
    config = StorageManagerConfig(
        ram,
        eviction,
        l1_manager_configs=[ram, gds],
        local_hierarchy=LocalHierarchyConfig(
            "ram",
            "gds",
            p2p_receive_reserve_gb=0,
            demotion=True,
        ),
    )
    provider = GDSMigrationCopyProvider(torch.device("cuda", 0))
    try:
        return StorageManager(config, migration_copy_provider=provider)
    except Exception:
        provider.close()
        raise


def _await_demotion(
    storage: StorageManager, prior_successes: int = 0
) -> dict[str, object]:
    """Wait for a background migration or fail with the controller status."""
    deadline = time.monotonic() + _PRESSURE_TIMEOUT_S
    while time.monotonic() < deadline:
        status = cast(dict[str, object], storage.report_status()["demotion"])
        if _status_count(status, "successes") > prior_successes:
            return status
        if _status_count(status, "failures") > 0 or bool(status["quarantined"]):
            raise AssertionError(f"Demotion did not complete cleanly: {status}")
        time.sleep(0.05)
    raise TimeoutError(f"Demotion did not finish within the deadline: {status}")


def _status_count(status: dict[str, object], name: str) -> int:
    """Read a nonnegative integer counter from the public demotion status."""
    value = status[name]
    if type(value) is not int or value < 0:
        raise AssertionError(f"Demotion status field {name!r} is not a counter")
    return value


def _store_pattern(
    storage: StorageManager,
    key: ObjectKey,
    layout: MemoryLayoutDesc,
    value: int,
) -> None:
    """Commit a deterministic RAM object through the public store API."""
    ram = storage.get_l1_manager_by_tags(
        MemoryTags(MemorySegment.DRAM, MemoryResidency.LOCAL)
    )
    objects = storage.reserve_write([key], layout)
    if key not in objects:
        raise RuntimeError("The test RAM pool could not reserve the source object")
    memory_obj = objects[key]
    if memory_obj.get_l1_manager() != ram.l1_manager_id:
        raise RuntimeError("The test object did not reserve in RAM")
    raw_tensor = memory_obj.raw_tensor
    if raw_tensor is None:
        raise RuntimeError("The test RAM object has no backing tensor")
    raw_tensor.fill_(value)
    storage.finish_write([key], l1_owners_of(objects))


@pytest.mark.skipif(
    not _GRAID_DIR or torch_device_type != "cuda" or not torch_dev.is_available(),
    reason="requires GRAID_DEMOTION_TEST_DIR on Graid XFS and CUDA",
)
def test_graid_demotion_across_stripe_boundary() -> None:
    """Exercise real Graid segmented writes and native readback on a 5+1 VD."""
    directory = tempfile.mkdtemp(prefix="lmcache-demotion-", dir=_GRAID_DIR)
    # Leave the private slab intact if teardown cannot prove DMA completion.
    _verify_readback(
        _storage_manager(_RAM_BYTES, backend="graid", location=directory),
        expected_alignment=20480,
    )
    shutil.rmtree(directory)


@_requires_ugds
def test_pressure_demotes_24mib_ram_object_and_gds_readback_matches() -> None:
    """Verify the existing uGDS path with page-aligned objects."""
    _verify_readback(_storage_manager(_RAM_BYTES))


def _verify_readback(storage: StorageManager, expected_alignment: int = 1) -> None:
    """RAM pressure moves an aligned object across the 16 MiB staging boundary."""
    object_size = 24 << 20
    layout = MemoryLayoutDesc(
        shapes=[torch.Size([object_size])],
        dtypes=[torch.uint8],
    )
    key = _key(1)
    value = 0x5A
    try:
        assert get_gds_object_alignment() == expected_alignment
        ram = storage.get_l1_manager_by_tags(
            MemoryTags(MemorySegment.DRAM, MemoryResidency.LOCAL)
        )
        gds = storage.get_l1_manager_by_tags(
            MemoryTags(MemorySegment.GDS, MemoryResidency.LOCAL)
        )
        _store_pattern(storage, key, layout, value)

        migration_start = time.monotonic()
        status = _await_demotion(storage)
        migration_elapsed_s = time.monotonic() - migration_start
        assert status["successes"] == 1
        assert status["retired_ram_bytes_total"] == object_size
        assert ram.contains_keys([key]) == set()
        assert gds.contains_keys([key]) == {key}

        handle = storage.submit_prefetch_task(
            PrefetchTaskSpec(
                key_groups=[GroupedObjectKeys([key], 0, layout)],
                allowed_l2_memory_tags=frozenset(),
            ),
            external_request_id="demotion-gds-readback",
        )
        assert storage.wait_prefetch_status(handle, 5)
        result = storage.query_prefetch_status(handle)
        assert result is not None
        assert result.l1_owners[key] == gds.l1_manager_id
        if result.read_deadline is None:
            raise AssertionError("The hierarchy prefetch result has no read deadline")

        capacity = object_size + (-object_size % expected_alignment)
        staging = torch.empty(capacity, dtype=torch.uint8, device="cuda")
        buffer = staging[:object_size]
        register_gds_gpu_buffer(staging)
        try:
            with storage.read_prefetched_results(
                [key],
                l1_owners=result.l1_owners,
                read_deadline=result.read_deadline,
            ) as objects:
                assert objects is not None
                completion = gpu_ops.lmcache_memcpy_async_h2d(objects[0], buffer)
                torch_dev.synchronize()
                if completion is not None:
                    completion.validate()
                assert bool(torch.all(buffer == value))
        finally:
            torch_dev.synchronize()
            storage.finish_read_prefetched(
                [key],
                l1_owners=result.l1_owners,
                read_deadline=result.read_deadline,
            )
            deregister_gds_gpu_buffer(staging)
        final_status = cast(dict[str, object], storage.report_status()["demotion"])
        print(
            f"Observed {object_size}-byte background RAM-to-GDS migration in "
            f"{migration_elapsed_s:.3f}s; final status={final_status}",
            flush=True,
        )
    finally:
        storage.close()


@_requires_ugds
def test_unaligned_demotion_failure_keeps_ram_and_hides_gds_destination() -> None:
    """The real provider rejects an unsupported logical size without publishing."""
    layout = MemoryLayoutDesc(
        shapes=[torch.Size([1])],
        dtypes=[torch.uint8],
    )
    key = _key(2)
    storage = _storage_manager(4096)
    try:
        ram = storage.get_l1_manager_by_tags(
            MemoryTags(MemorySegment.DRAM, MemoryResidency.LOCAL)
        )
        gds = storage.get_l1_manager_by_tags(
            MemoryTags(MemorySegment.GDS, MemoryResidency.LOCAL)
        )
        _store_pattern(storage, key, layout, 0x6B)

        deadline = time.monotonic() + _PRESSURE_TIMEOUT_S
        status: dict[str, object] = {}
        while time.monotonic() < deadline:
            status = cast(dict[str, object], storage.report_status()["demotion"])
            if _status_count(status, "failures") > 0:
                break
            time.sleep(0.05)
        else:
            raise TimeoutError(f"Unaligned demotion was not attempted: {status}")

        assert not bool(status["quarantined"])
        assert ram.contains_keys([key]) == {key}
        assert gds.contains_keys([key]) == set()
        assert ram.get_memory_usage()[0] == 4096
        assert gds.get_memory_usage()[0] == 0
        assert gds.reserve_read([key])[key][0].name == "KEY_NOT_EXIST"
        read_error, obj = ram.reserve_read([key])[key]
        assert read_error.name == "SUCCESS" and obj is not None
        raw_tensor = obj.raw_tensor
        assert raw_tensor is not None
        assert int(raw_tensor[0]) == 0x6B
        ram.finish_read([key])
    finally:
        storage.close()
