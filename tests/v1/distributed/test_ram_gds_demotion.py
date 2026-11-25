# SPDX-License-Identifier: Apache-2.0
"""Failure-lifetime regression for uncertain RAM-to-GDS completion."""

# Standard
from pathlib import Path
import subprocess
import sys
import textwrap

# Third Party
import pytest

pytestmark = pytest.mark.no_shared_allocator


def test_uncertain_copy_quarantines_both_tiers_in_isolated_process() -> None:
    """Unknown physical completion retains source and destination pins safely.

    The controller intentionally has no recovery API: an unknown DMA completion
    remains quarantined until process restart. Run the contract in a child so
    those intentionally retained test allocations do not leak into later tests.
    """
    script = textwrap.dedent(
        """
        import torch
        import lmcache.v1.memory_management as memory_management
        from lmcache.v1.distributed.api import (
            L1BackendType, MemoryLayoutDesc, MemoryResidency, MemorySegment,
            MemoryTags, ObjectKey,
        )
        from lmcache.v1.distributed.config import (
            EvictionConfig, L1ManagerConfig, L1MemoryManagerConfig,
        )
        from lmcache.v1.distributed.internal_api import MigrationCopyUncertainError
        from lmcache.v1.distributed.l1_manager import DramL1Manager
        from lmcache.v1.distributed.l1_manager.placement import L1PlacementCoordinator
        from lmcache.v1.distributed.storage_controllers.demotion_controller import (
            RamToGdsDemotionController,
        )
        from lmcache.v1.memory_management import MemoryObj

        class HostBackedGdsL1Manager(DramL1Manager):
            @property
            def backend_type(self) -> L1BackendType:
                return L1BackendType.GDS
            def get_memory_tags(self) -> MemoryTags:
                return MemoryTags(MemorySegment.GDS, MemoryResidency.LOCAL)

        class UnknownProvider:
            def copy(self, source: MemoryObj, destination: MemoryObj) -> None:
                raise MigrationCopyUncertainError("completion unknown")
            def report_status(self) -> dict[str, object]:
                return {"quarantine_reason": "completion unknown"}
            def close(self) -> None:
                raise AssertionError("quarantined provider must stay open")

        memory_management._allocate_cpu_memory = (
            lambda size, *a, **k: torch.empty(size, dtype=torch.uint8)
        )
        memory_management._free_cpu_memory = lambda *a, **k: None
        eviction = EvictionConfig("LRU", trigger_watermark=0.1, eviction_ratio=1.0)
        ram_config = L1ManagerConfig(
            L1MemoryManagerConfig(4096, False, shm_name=""),
            tag="ram",
            eviction=eviction,
        )
        gds_config = L1ManagerConfig(
            L1MemoryManagerConfig(4096, False, shm_name=""),
            tag="gds",
            eviction=eviction,
        )
        ram = DramL1Manager(ram_config)
        gds = HostBackedGdsL1Manager(gds_config)
        controller = RamToGdsDemotionController(
            ram,
            gds,
            L1PlacementCoordinator([ram, gds]),
            eviction,
            UnknownProvider(),
        )
        key = ObjectKey(ObjectKey.IntHash2Bytes(4), "unknown-copy", 0)
        layout = MemoryLayoutDesc([torch.Size([4096])], [torch.uint8])
        error, obj = ram.reserve_write([key], [False], layout)[key]
        if error.name != "SUCCESS" or obj is None:
            raise AssertionError(f"RAM write reservation failed: {error}")
        obj.raw_tensor.fill_(44)
        if ram.finish_write([key])[key].name != "SUCCESS":
            raise AssertionError("RAM source could not be admitted")
        if controller.demote_once():
            raise AssertionError("uncertain copy reported successful demotion")
        status = controller.report_status()
        if not status["quarantined"] or status["in_flight_bytes"] == 0:
            raise AssertionError(f"missing quarantine status: {status}")
        if ram.contains_keys([key]) != {key} or gds.contains_keys([key]) != {key}:
            raise AssertionError("uncertain copy allocations were not retained")
        if gds.reserve_read([key])[key][0].name != "KEY_NOT_EXIST":
            raise AssertionError("unpublished destination became readable")
        read_error, read_obj = ram.reserve_read([key])[key]
        if read_error.name != "SUCCESS" or read_obj is not obj:
            raise AssertionError("authoritative RAM object was lost")
        ram.finish_read([key])
        try:
            controller.stop()
        except RuntimeError:
            pass
        else:
            raise AssertionError("shutdown freed uncertain I/O resources")
        """
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        cwd=Path(__file__).parents[3],
        text=True,
        timeout=15,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
