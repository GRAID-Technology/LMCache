# SPDX-License-Identifier: Apache-2.0
"""Reject unsupported hierarchy transfer modes before creating resources."""

# Standard
from typing import Literal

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
from lmcache.v1.mp_observability.config import ObservabilityConfig
from lmcache.v1.multiprocess.config import MPServerConfig
from lmcache.v1.multiprocess.server import run_cache_server


@pytest.mark.parametrize(
    ("mode", "engine", "message"),
    [
        ("auto", "default", "--supported-transfer-mode lmcache_driven"),
        ("engine_driven", "default", "--supported-transfer-mode lmcache_driven"),
        ("lmcache_driven", "blend", "--engine-type default"),
    ],
)
def test_hierarchy_requires_lmcache_driven_transfer(
    mode: Literal["auto", "engine_driven", "lmcache_driven"],
    engine: str,
    message: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unsupported engine transfers fail before allocating or starting threads."""
    ram = L1ManagerConfig(L1MemoryManagerConfig(8192, False), tag="ram")
    gds = L1ManagerConfig(
        L1MemoryManagerConfig(0, False),
        tag="disk",
        gds_l1_config=GdsL1Config("/unused", 8192),
    )
    storage = StorageManagerConfig(
        ram,
        EvictionConfig("noop"),
        l1_manager_configs=[ram, gds],
        local_hierarchy=LocalHierarchyConfig("ram", "disk", 0),
    )

    def reject_initialization(*args: object, **kwargs: object) -> None:
        raise AssertionError("startup reached resource initialization")

    monkeypatch.setattr(
        "lmcache.v1.multiprocess.server.init_observability",
        reject_initialization,
    )
    with pytest.raises(ValueError, match=message):
        run_cache_server(
            MPServerConfig(supported_transfer_mode=mode, engine_type=engine),
            storage,
            ObservabilityConfig(),
        )
