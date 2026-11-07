# SPDX-License-Identifier: Apache-2.0
"""Tests for ``l1_exposes_single_memory_region`` (P2P L1 compatibility)."""

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.config import (
    EvictionConfig,
    GdsL1Config,
    L1ManagerConfig,
    L1MemoryManagerConfig,
    StorageManagerConfig,
    l1_exposes_single_memory_region,
)
from lmcache.v1.distributed.l2_adapters.config import L2AdaptersConfig
from lmcache.v1.mp_observability.config import ObservabilityConfig
from lmcache.v1.multiprocess import http_server
from lmcache.v1.multiprocess.config import (
    CoordinatorConfig,
    HTTPFrontendConfig,
    MPServerConfig,
    P2PConfig,
)

_SIZE = 128 * 1024 * 1024


def _config(
    memory_config: L1MemoryManagerConfig,
    gds_l1_config: GdsL1Config | None = None,
) -> StorageManagerConfig:
    return StorageManagerConfig(
        l1_manager_config=L1ManagerConfig(
            memory_config=memory_config,
            gds_l1_config=gds_l1_config,
            write_ttl_seconds=600,
            read_ttl_seconds=300,
        ),
        eviction_config=EvictionConfig(eviction_policy="LRU"),
        l2_adapter_config=L2AdaptersConfig(adapters=[]),
    )


def test_plain_dram_is_single_region():
    config = _config(L1MemoryManagerConfig(size_in_bytes=_SIZE, use_lazy=False))
    assert l1_exposes_single_memory_region(config) is True


def test_gds_l1_is_not_single_region():
    config = _config(
        L1MemoryManagerConfig(size_in_bytes=_SIZE, use_lazy=False),
        gds_l1_config=GdsL1Config(file_location="/tmp/gds_slab", size_in_bytes=_SIZE),
    )
    assert l1_exposes_single_memory_region(config) is False


def test_devdax_l1_is_not_single_region():
    config = _config(
        L1MemoryManagerConfig(
            size_in_bytes=_SIZE,
            use_lazy=False,
            devdax_path="/dev/dax0.0",
            shm_name="",
        )
    )
    assert l1_exposes_single_memory_region(config) is False


def test_http_p2p_startup_accepts_one_ram_with_gds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P2P registers RAM while the GDS tier remains a local source."""

    ram = L1ManagerConfig(L1MemoryManagerConfig(_SIZE, False), tag="ram")
    disk = L1ManagerConfig(
        L1MemoryManagerConfig(0, False),
        tag="gds",
        gds_l1_config=GdsL1Config(
            file_location="/tmp/p2p-startup", size_in_bytes=_SIZE
        ),
    )
    config = StorageManagerConfig(
        ram, EvictionConfig("noop"), l1_manager_configs=[ram, disk]
    )
    monkeypatch.setattr(http_server.uvicorn.Server, "run", lambda _self: None)
    http_server.run_http_server(
        HTTPFrontendConfig(),
        MPServerConfig(p2p_config=P2PConfig(advertise_url="self:7600")),
        config,
        ObservabilityConfig(),
        CoordinatorConfig(url="http://coordinator"),
    )
    assert not l1_exposes_single_memory_region(config)
