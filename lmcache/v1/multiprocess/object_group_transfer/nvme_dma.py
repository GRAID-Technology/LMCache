# SPDX-License-Identifier: Apache-2.0
"""NVMe DMA engine: objects held in a GDS slab."""

# Standard
from contextlib import AbstractContextManager, nullcontext
from typing import Protocol, Sequence, cast, runtime_checkable

# Third Party
import torch

# First Party
from lmcache.v1.gpu_connector.gds_context import SlabDirection, get_l1_gds_context
from lmcache.v1.memory_management import GDSMemoryObject, MemoryObj
from lmcache.v1.platform import stream as platform_stream
from lmcache.v1.platform.ops_types import TransferCompletion
import lmcache.lmcache_native as lmcache_native


@runtime_checkable
class ReadGroupBackend(Protocol):
    """Optional native scope for one batch with disjoint staging slots."""

    def read_group(self, raw_stream: int) -> AbstractContextManager[None]:
        """Keep the batch active through scatter enqueue on this stream."""
        ...


def read_group_scope(
    memory_objs: Sequence[MemoryObj | None], device: torch.device, stream: object
) -> AbstractContextManager[None]:
    """Select the slab backend's optional scope for the current read batch.

    Args:
        memory_objs: Objects being filled before the batch's scatter.
        device: GPU that owns the staging slots.
        stream: Registered stream for both submission and scatter.

    Returns:
        The native scope when supported, otherwise a no-op scope.
    """
    for obj in memory_objs:
        if isinstance(obj, GDSMemoryObject):
            backend = get_l1_gds_context(obj.get_l1_manager()).backend
            if isinstance(backend, ReadGroupBackend):
                return backend.read_group(platform_stream.stream_handle(device, stream))
            break
    return nullcontext()


class NvmeDmaEngine:
    """Stages slab-backed objects with GDS reads and writes."""

    def stage(
        self,
        memory_objs: Sequence[MemoryObj],
        buffers: Sequence[torch.Tensor],
        direction: "lmcache_native.TransferDirection",
    ) -> list[TransferCompletion]:
        """Queue one slab read or write per object on the current stream.

        Args:
            memory_objs: Slab-backed objects (``GDSMemoryObject``).
            buffers: One registered staging region per object.
            direction: H2D reads the slab into the regions, D2H writes the
                regions to the slab.
        """
        slab_direction = (
            SlabDirection.READ
            if direction == lmcache_native.TransferDirection.H2D
            else SlabDirection.WRITE
        )
        receipts: list[TransferCompletion] = []
        for memory_obj, buffer in zip(memory_objs, buffers, strict=True):
            slab_obj = cast(GDSMemoryObject, memory_obj)
            if slab_obj.get_size() != buffer.nbytes:
                raise ValueError("GDS object and staging buffer have different sizes")
            receipts.append(
                get_l1_gds_context(slab_obj.get_l1_manager()).transfer_async(
                    slab_obj, buffer, slab_direction
                )
            )
        return receipts
