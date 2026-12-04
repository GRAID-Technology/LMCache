# SPDX-License-Identifier: Apache-2.0
"""Demotion startup injection without allocating GPU or opening a storage slab."""

# Standard
from unittest.mock import MagicMock

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.config import (
    EvictionConfig,
    GdsL1Config,
    L1ManagerConfig,
    L1MemoryManagerConfig,
    LocalHierarchyConfig,
    StorageManagerConfig,
)
from lmcache.v1.multiprocess import engine_context


def _config(demotion: bool, backend: str = "auto") -> StorageManagerConfig:
    """Build validated hierarchy metadata without constructing physical managers."""
    ram = L1ManagerConfig(L1MemoryManagerConfig(8192, False, shm_name=""), tag="ram")
    gds = L1ManagerConfig(
        L1MemoryManagerConfig(0, False),
        tag="gds",
        gds_l1_config=GdsL1Config(
            file_location="/tmp/not-opened", size_in_bytes=8192, backend=backend
        ),
    )
    return StorageManagerConfig(
        ram,
        EvictionConfig("LRU" if demotion else "noop"),
        l1_manager_configs=[ram, gds],
        local_hierarchy=LocalHierarchyConfig(
            "ram", "gds", 4096 / 1024**3, demotion=demotion
        ),
    )


@pytest.mark.parametrize("backend", ["graid", "ugds", "auto"])
def test_demotion_startup_creates_and_injects_provider(
    monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    """Use the Graid host provider and stage ordinary GDS writes on CUDA."""
    provider, storage = MagicMock(), MagicMock()
    gpu_factory = MagicMock(return_value=provider)
    host_factory = MagicMock(return_value=provider)
    storage_constructor = MagicMock(return_value=storage)
    monkeypatch.setattr(engine_context, "create_migration_copy_provider", gpu_factory)
    monkeypatch.setattr(engine_context, "HostGDSMigrationCopyProvider", host_factory)
    monkeypatch.setattr(engine_context, "StorageManager", storage_constructor)
    monkeypatch.setattr(engine_context, "SessionManager", MagicMock())
    config = _config(True, backend)
    context = engine_context.MPCacheServerContext(config)
    try:
        if backend == "graid":
            host_factory.assert_called_once_with()
            gpu_factory.assert_not_called()
        else:
            gpu_factory.assert_called_once_with(0)
            host_factory.assert_not_called()
        storage_constructor.assert_called_once_with(
            config, migration_copy_provider=provider
        )
        provider.close.assert_not_called()
        assert context.storage_manager is storage
    finally:
        context.close()
    storage.close.assert_called_once()


def test_failed_storage_startup_closes_unadopted_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = MagicMock()
    monkeypatch.setattr(
        engine_context,
        "create_migration_copy_provider",
        MagicMock(return_value=provider),
    )
    monkeypatch.setattr(
        engine_context,
        "StorageManager",
        MagicMock(side_effect=RuntimeError("slab open failed")),
    )
    with pytest.raises(RuntimeError, match="slab open failed"):
        engine_context.MPCacheServerContext(_config(True))
    provider.close.assert_called_once_with()


def test_disabled_demotion_does_not_initialize_gpu_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    factory, storage = MagicMock(), MagicMock()
    constructor = MagicMock(return_value=storage)
    monkeypatch.setattr(engine_context, "create_migration_copy_provider", factory)
    monkeypatch.setattr(engine_context, "StorageManager", constructor)
    monkeypatch.setattr(engine_context, "SessionManager", MagicMock())
    config = _config(False)
    context = engine_context.MPCacheServerContext(config)
    try:
        factory.assert_not_called()
        constructor.assert_called_once_with(config)
    finally:
        context.close()
