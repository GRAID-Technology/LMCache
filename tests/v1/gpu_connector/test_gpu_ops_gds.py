# SPDX-License-Identifier: Apache-2.0
"""GDS GPU dispatch honors logical byte extents before submitting DMA."""

# Standard
from unittest.mock import Mock

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.gpu_connector import gpu_ops
from lmcache.v1.gpu_connector.gds_context import SlabDirection
from lmcache.v1.memory_management import GDSMemoryObject, MemoryObjMetadata


@pytest.mark.parametrize("is_read", [True, False])
def test_gds_dispatch_checks_logical_extent_before_submission(
    monkeypatch: pytest.MonkeyPatch,
    is_read: bool,
) -> None:
    """Padded physical storage does not permit oversized or undersized GPU slices."""
    obj = GDSMemoryObject(
        MemoryObjMetadata(
            shape=torch.Size([3]),
            dtype=torch.float32,
            address=4096,
            phy_size=4096,
            ref_count=0,
        )
    )
    obj.set_l1_manager(7)
    context = Mock()
    resolver = Mock(return_value=context)
    monkeypatch.setattr(gpu_ops, "get_l1_gds_context", resolver)
    good = torch.empty(12, dtype=torch.uint8)
    bad = torch.empty(4096, dtype=torch.uint8)
    if is_read:
        with pytest.raises(ValueError, match="Size mismatch"):
            gpu_ops.lmcache_memcpy_async_h2d(obj, bad)
        gpu_ops.lmcache_memcpy_async_h2d(obj, good)
    else:
        with pytest.raises(ValueError, match="Size mismatch"):
            gpu_ops.lmcache_memcpy_async_d2h(bad, obj)
        gpu_ops.lmcache_memcpy_async_d2h(good, obj)
    resolver.assert_called_once_with(7)
    context.transfer_async.assert_called_once_with(
        obj,
        good,
        SlabDirection.READ if is_read else SlabDirection.WRITE,
    )
