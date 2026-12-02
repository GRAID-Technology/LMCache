# SPDX-License-Identifier: Apache-2.0
"""Opt-in single-node CUDA RAM pressure demotion tests for uGDS and Graid.

Set LMCACHE_GRAID_TEST_DIRECTORY to an existing Graid XFS directory, such as
/mnt/graid, to exercise the native Graid backend. Each test owns a temporary
directory under that mount; explicitly requested Graid runs fail on missing
prerequisites rather than silently skipping native qualification.

Set LMCACHE_GRAID_TEST_PRODUCER_PARITY=raid5 (or raid6) as well to qualify
MP startup with demotion on cuda:1 and restore on cuda:0. Both visible GPUs
must be H100s, with cuda:0 assigned to Graid. The fresh and initialized slab
cases allow native traces to distinguish unwritten-extent fallback from actual
producer parity selection; successful readback alone does not prove offload.
"""

# Standard
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from typing import cast
import ctypes
import os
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
    allocate_gds_staging_buffer,
    deregister_gds_gpu_buffer,
    register_gds_gpu_buffer,
    release_gds_staging_buffer,
)
from lmcache.v1.gpu_connector.migration import GDSMigrationCopyProvider
from lmcache.v1.memory_management import GDSMemoryObject
from lmcache.v1.multiprocess.engine_context import MPCacheServerContext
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


@pytest.fixture(
    params=[
        pytest.param("ugds", marks=_requires_ugds),
        pytest.param(
            "graid",
            marks=pytest.mark.skipif(
                not os.environ.get("LMCACHE_GRAID_TEST_DIRECTORY"),
                reason="requires explicit LMCACHE_GRAID_TEST_DIRECTORY opt-in",
            ),
        ),
    ]
)
def gds_config(request: pytest.FixtureRequest) -> Iterator[GdsL1Config]:
    """Yield an opted-in slab config, keeping Graid files in a private directory.

    Args:
        request: Pytest request selecting the native storage backend.
    Yields:
        A 64 MiB GDS slab configuration with direct I/O enabled.
    Raises:
        OSError: The explicitly requested Graid directory cannot hold test files.
    """
    if request.param == "ugds":
        yield GdsL1Config(
            file_location=_DEVICE,
            size_in_bytes=_GDS_SLAB_BYTES,
            backend="ugds",
        )
        return
    with tempfile.TemporaryDirectory(
        dir=os.environ["LMCACHE_GRAID_TEST_DIRECTORY"],
        prefix="lmcache_graid_demotion_",
    ) as directory:
        yield GdsL1Config(
            file_location=directory,
            size_in_bytes=_GDS_SLAB_BYTES,
            backend="graid",
        )


def _key(index: int) -> ObjectKey:
    """Return a deterministic cache key for this test module."""
    return ObjectKey(ObjectKey.IntHash2Bytes(index), "ram-gds-demotion-hw", 0)


def _storage_config(
    ram_bytes: int,
    gds_config: GdsL1Config,
    hierarchy: LocalHierarchyConfig | None = None,
) -> StorageManagerConfig:
    """Configure a real CUDA/GDS hierarchy with a bounded RAM pressure pool.

    Args:
        ram_bytes: Physical RAM pool size.
        gds_config: Opted-in native backend and owned slab location.
        hierarchy: Explicit hierarchy, or the baseline ordinary-write hierarchy.
    Returns:
        Validated storage configuration for the real hardware managers.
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
        gds_l1_config=gds_config,
        tag="gds",
        eviction=eviction,
    )
    return StorageManagerConfig(
        ram,
        eviction,
        l1_manager_configs=[ram, gds],
        local_hierarchy=hierarchy
        or LocalHierarchyConfig(
            "ram",
            "gds",
            p2p_receive_reserve_gb=0,
            demotion=True,
        ),
    )


def _storage_manager(ram_bytes: int, gds_config: GdsL1Config) -> StorageManager:
    """Start the baseline CUDA/GDS hierarchy with a bounded RAM pressure pool.

    Args:
        ram_bytes: Physical RAM pool size.
        gds_config: Opted-in native backend and owned slab location.
    Returns:
        Active manager owning its automatically started demotion provider.
    """
    config = _storage_config(ram_bytes, gds_config)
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
    value: int | torch.Tensor,
) -> None:
    """Commit a deterministic RAM object through the public store API.

    Args:
        storage: Live hierarchy with RAM as its initial write destination.
        key: New object key to reserve and commit.
        layout: Logical object geometry.
        value: Byte fill value or exact CPU tensor to copy into the RAM object.

    Raises:
        RuntimeError: The source object could not be backed by the RAM pool.
    """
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
    if isinstance(value, torch.Tensor):
        raw_tensor.copy_(value)
    else:
        raw_tensor.fill_(value)
    storage.finish_write([key], l1_owners_of(objects))


def _assert_gpu_readback(
    storage: StorageManager,
    key: ObjectKey,
    layout: MemoryLayoutDesc,
    expected: int | torch.Tensor,
    expected_slab_offset: int | None = None,
    device_index: int = 0,
) -> None:
    """Restore a GDS-owned object into the selected CUDA rank's workspace.

    Args:
        storage: Live hierarchy owning the demoted object.
        key: Key already published in GDS.
        layout: One contiguous uint8 tensor describing the object.
        expected: Exact byte value or CPU tensor used for the original store.
        expected_slab_offset: If set, require this logical file offset in bytes.
        device_index: Visible CUDA ordinal to restore into.
    """
    gds = storage.get_l1_manager_by_tags(
        MemoryTags(MemorySegment.GDS, MemoryResidency.LOCAL)
    )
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
    if storage.hierarchy_enabled and result.read_deadline is None:
        raise AssertionError("The hierarchy prefetch result has no read deadline")

    buffer = allocate_gds_staging_buffer(
        layout.shapes[0].numel(), torch.device("cuda", device_index)
    )
    register_gds_gpu_buffer(buffer)
    try:
        with storage.read_prefetched_results(
            [key],
            l1_owners=result.l1_owners,
            read_deadline=result.read_deadline,
        ) as objects:
            assert objects is not None
            if expected_slab_offset is not None:
                assert isinstance(objects[0], GDSMemoryObject)
                assert objects[0].slab_offset == expected_slab_offset
            completion = gpu_ops.lmcache_memcpy_async_h2d(objects[0], buffer)
            torch_dev.synchronize()
            if completion is not None:
                completion.validate()
            if isinstance(expected, torch.Tensor):
                assert torch.equal(buffer.cpu(), expected)
            else:
                assert bool(torch.all(buffer == expected))
    finally:
        torch_dev.synchronize()
        storage.finish_read_prefetched(
            [key],
            l1_owners=result.l1_owners,
            read_deadline=result.read_deadline,
        )
        deregister_gds_gpu_buffer(buffer)
        release_gds_staging_buffer(buffer)


def test_pressure_demotes_24mib_ram_object_and_gds_readback_matches(
    gds_config: GdsL1Config,
) -> None:
    """RAM pressure moves an aligned object across the 16 MiB staging boundary.

    Args:
        gds_config: Opted-in native backend and private slab location.
    """
    object_size = 24 << 20
    layout = MemoryLayoutDesc(
        shapes=[torch.Size([object_size])],
        dtypes=[torch.uint8],
    )
    key = _key(1)
    value = 0x5A
    storage = _storage_manager(_RAM_BYTES, gds_config)
    try:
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

        _assert_gpu_readback(storage, key, layout, value)
        final_status = cast(dict[str, object], storage.report_status()["demotion"])
        print(
            f"Observed {object_size}-byte background RAM-to-GDS migration in "
            f"{migration_elapsed_s:.3f}s; final status={final_status}",
            flush=True,
        )
    finally:
        storage.close()


def test_unaligned_demotion_failure_keeps_ram_and_hides_gds_destination(
    gds_config: GdsL1Config,
) -> None:
    """The real provider rejects an unsupported logical size without publishing.

    Args:
        gds_config: Opted-in native backend and private slab location.
    """
    layout = MemoryLayoutDesc(
        shapes=[torch.Size([1])],
        dtypes=[torch.uint8],
    )
    key = _key(2)
    storage = _storage_manager(4096, gds_config)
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


@pytest.mark.skipif(
    not os.environ.get("LMCACHE_GRAID_TEST_PRODUCER_PARITY"),
    reason="requires explicit LMCACHE_GRAID_TEST_PRODUCER_PARITY opt-in",
)
@pytest.mark.parametrize(
    ("slab_state", "object_size"),
    [
        pytest.param("fresh", 24 << 20, id="fresh-24mib"),
        pytest.param("initialized", 24 << 20, id="initialized-24mib"),
        pytest.param("initialized", 120 << 10, id="initialized-120kib"),
        pytest.param("initialized", 2 << 20, id="initialized-2mib"),
    ],
)
def test_mp_producer_parity_pressure_demotes_and_restores_on_graid_h100(
    slab_state: str,
    object_size: int,
) -> None:
    """The live MP hierarchy demotes patterned RAM data from the peer H100.

    Args:
        slab_state: Fresh unwritten slab or a slab initialized before migration.
        object_size: Aligned payload bytes for the pressure fixture.

    Raises:
        AssertionError: Explicit hardware prerequisites or migration fail.
        ValueError: The requested parity mode or slab directory is invalid.

    Note:
        Trace actual route selection independently. The initialized case writes
        the entire private slab before any cache store, so FIEMAP unwritten
        extents cannot make every parity request fall back silently.
    """
    mode = os.environ["LMCACHE_GRAID_TEST_PRODUCER_PARITY"]
    if mode not in ("raid5", "raid6"):
        raise ValueError("LMCACHE_GRAID_TEST_PRODUCER_PARITY must be raid5 or raid6")
    directory = os.environ.get("LMCACHE_GRAID_TEST_DIRECTORY", "")
    if not directory:
        raise ValueError("producer parity requires LMCACHE_GRAID_TEST_DIRECTORY")
    hierarchy = LocalHierarchyConfig(
        "ram",
        "gds",
        p2p_receive_reserve_gb=0,
        demotion=True,
        graid_producer_parity=mode,
        demotion_cuda_device=1,
    )
    assert torch_device_type == "cuda" and torch_dev.is_available()
    assert torch_dev.device_count() >= 2, "producer parity requires two visible H100s"
    for index in (0, 1):
        properties = torch_dev.get_device_properties(index)
        assert "H100" in properties.name, properties
        print(f"cuda:{index}: {properties}; UUID={properties.uuid}", flush=True)

    layout = MemoryLayoutDesc(
        shapes=[torch.Size([object_size])],
        dtypes=[torch.uint8],
    )
    # A byte ramp changes at both staging boundaries and across RAID stripes.
    expected = (
        torch.arange(object_size, dtype=torch.int64).remainder_(251).to(torch.uint8)
    )
    key = _key(3)
    with tempfile.TemporaryDirectory(
        dir=directory, prefix=f"lmcache_mp_{mode}_{slab_state}_"
    ) as private_directory:
        config = _storage_config(
            min(_RAM_BYTES, 2 * object_size - 4096),
            GdsL1Config(
                file_location=private_directory,
                size_in_bytes=_GDS_SLAB_BYTES,
                backend="graid",
            ),
            hierarchy,
        )
        with torch_dev.device(0):
            context = MPCacheServerContext(config)
            prefix_key = _key(4)
            prefix_reserved = False
            try:
                storage = context.storage_manager
                if slab_state == "initialized":
                    slabs = list(Path(private_directory).iterdir())
                    assert len(slabs) == 1, slabs
                    with slabs[0].open("r+b", buffering=0) as slab:
                        zeroes = bytes(1 << 20)
                        for _ in range(_GDS_SLAB_BYTES // len(zeroes)):
                            assert slab.write(zeroes) == len(zeroes)
                        os.fsync(slab.fileno())
                ram = storage.get_l1_manager_by_tags(
                    MemoryTags(MemorySegment.DRAM, MemoryResidency.LOCAL)
                )
                gds = storage.get_l1_manager_by_tags(
                    MemoryTags(MemorySegment.GDS, MemoryResidency.LOCAL)
                )
                if mode == "raid5" and object_size == 2 << 20:
                    # Force a 4 KiB lead before the first complete RAID5 stripe.
                    prefix_layout = MemoryLayoutDesc(
                        shapes=[torch.Size([4096])], dtypes=[torch.uint8]
                    )
                    error, prefix = gds.reserve_write(
                        [prefix_key], [False], prefix_layout
                    )[prefix_key]
                    assert error.name == "SUCCESS"
                    prefix_reserved = True
                    assert isinstance(prefix, GDSMemoryObject)
                    assert prefix.slab_offset == 0
                print(
                    f"MP migration start: mode={mode}, slab={slab_state}, "
                    f"directory={private_directory}, bytes={object_size}, "
                    "demotion=cuda:1, restore=cuda:0",
                    flush=True,
                )
                started = time.monotonic()
                _store_pattern(storage, key, layout, expected)
                status = _await_demotion(storage)
                elapsed = time.monotonic() - started
                assert status["successes"] == 1
                assert status["retired_ram_bytes_total"] == object_size
                assert status["failures"] == 0
                assert not status["quarantined"]
                provider_status = cast(dict[str, object], status["copy_provider"])
                assert provider_status["device"] == "cuda:1"
                assert provider_status["staging_capacity_bytes"] == (
                    (16 if mode == "raid5" else 14) << 20
                )
                assert provider_status["validated_bytes"] == object_size
                assert ram.contains_keys([key]) == set()
                assert ram.get_memory_usage()[0] == 0
                assert gds.contains_keys([key]) == {key}
                _assert_gpu_readback(
                    storage, key, layout, expected, 4096 if prefix_reserved else 0
                )
                print(
                    f"MP migration complete: mode={mode}, slab={slab_state}, "
                    f"elapsed={elapsed:.3f}s, status={status}",
                    flush=True,
                )
            finally:
                if prefix_reserved:
                    gds.finish_write_and_delete([prefix_key])
                context.close()


@pytest.fixture
def producer_only_config() -> Iterator[tuple[GdsL1Config, int]]:
    """Use a fresh slab and only the explicitly selected visible rank GPUs."""
    tp = os.environ.get("LMCACHE_GRAID_TEST_TP")
    if tp is None:
        pytest.skip("requires explicit LMCACHE_GRAID_TEST_TP opt-in")
    ranks = int(tp)
    assert ranks in (1, 2, 4, 8)
    assert torch_device_type == "cuda" and torch_dev.is_available()
    assert torch_dev.device_count() == ranks, "expose only the selected rank GPUs"
    with tempfile.TemporaryDirectory(
        dir=os.environ["LMCACHE_GRAID_TEST_DIRECTORY"],
        prefix="lmcache_producer_only_",
    ) as directory:
        yield (
            GdsL1Config(
                file_location=directory,
                # Retain all rank objects below the eviction watermark while
                # the deliberately smaller RAM tier still forces foreground spills.
                size_in_bytes=max(_GDS_SLAB_BYTES, ranks * (48 << 20)),
                backend="graid",
                foreground_write_policy="producer_only",
                write_windows_per_rank=int(
                    os.environ.get("LMCACHE_GRAID_TEST_WRITE_WINDOWS", "32")
                ),
            ),
            ranks,
        )


@pytest.mark.parametrize("with_ram", [False, True], ids=["gds-only", "ram-gds"])
def test_producer_only_stores_and_restores_on_each_rank(
    producer_only_config: tuple[GdsL1Config, int], with_ram: bool
) -> None:
    """Store each rank's bytes on fresh extents and restore its exact shard."""
    slab, ranks = producer_only_config
    if with_ram:
        config = _storage_config(8 << 20, slab, LocalHierarchyConfig("ram", "gds", 0))
    else:
        config = StorageManagerConfig(
            L1ManagerConfig(
                L1MemoryManagerConfig(0, use_lazy=False), gds_l1_config=slab
            ),
            EvictionConfig("LRU"),
        )
    context = MPCacheServerContext(config)
    try:
        storage = context.storage_manager
        gds = storage.get_l1_manager_by_tags(
            MemoryTags(MemorySegment.GDS, MemoryResidency.LOCAL)
        )
        if with_ram:
            _store_pattern(
                storage,
                _key(100),
                MemoryLayoutDesc(
                    shapes=[torch.Size([4096])],
                    dtypes=[torch.uint8],
                ),
                42,
            )
        nbytes = (17 << 20) + 19
        layout = MemoryLayoutDesc(shapes=[torch.Size([nbytes])], dtypes=[torch.uint8])
        base = (torch.arange(nbytes, dtype=torch.int32) % 251).to(torch.uint8)
        keys = [_key(rank + 101) for rank in range(ranks)]
        ready = Barrier(ranks, timeout=15)

        def store_rank(rank: int, key: ObjectKey) -> None:
            with (
                torch_dev.device(rank),
                torch_dev.stream(torch_dev.Stream(device=rank)),
            ):
                workspace = allocate_gds_staging_buffer(
                    nbytes, torch.device("cuda", rank)
                )
                workspace.copy_(base + rank)
                reserved = storage.reserve_write([key], layout)
                assert reserved[key].get_l1_manager() == gds.l1_manager_id
                ready.wait()
                receipt = gpu_ops.lmcache_memcpy_async_d2h(workspace, reserved[key])
                assert receipt is not None
                receipt.validate()
                storage.finish_write([key], l1_owners_of(reserved))

        with ThreadPoolExecutor(max_workers=ranks) as executor:
            futures = [
                executor.submit(store_rank, rank, key) for rank, key in enumerate(keys)
            ]
            for future in futures:
                future.result()
        for rank, key in enumerate(keys):
            with torch_dev.device(rank):
                _assert_gpu_readback(
                    storage, key, layout, base + rank, device_index=rank
                )
    finally:
        context.close()


def test_host_direct_demotes_under_pressure_and_restores_natively(
    producer_only_config: tuple[GdsL1Config, int],
) -> None:
    """An unaligned host object demotes and restores with its logical size."""
    slab, ranks = producer_only_config
    layout = MemoryLayoutDesc(
        shapes=[torch.Size([(24 << 20) + 17])],
        dtypes=[torch.uint8],
    )
    config = _storage_config(
        _RAM_BYTES,
        slab,
        LocalHierarchyConfig(
            "ram",
            "gds",
            0,
            demotion=True,
            demotion_write_path="host_direct",
        ),
    )
    context = MPCacheServerContext(config)
    try:
        storage = context.storage_manager
        key = _key(120)
        _store_pattern(storage, key, layout, 0x5D)
        status = _await_demotion(storage)
        provider = cast(dict[str, object], status["copy_provider"])
        assert provider["device"] == "cpu"
        assert provider["validated_bytes"] == layout.shapes[0].numel()
        with torch_dev.device(ranks - 1):
            _assert_gpu_readback(storage, key, layout, 0x5D, device_index=ranks - 1)
    finally:
        context.close()
