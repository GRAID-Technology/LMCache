# SPDX-License-Identifier: Apache-2.0
"""NVMe DMA engine: objects held in a GDS slab."""

# Standard
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator, Sequence, cast

# Third Party
import torch

# First Party
from lmcache.v1.gpu_connector.gds_context import (
    GDSCompletion,
    SlabDirection,
    get_l1_gds_context,
)
from lmcache.v1.memory_management import GDSMemoryObject, MemoryObj
import lmcache.lmcache_native as lmcache_native

_gds_completions: ContextVar[list[GDSCompletion] | None] = ContextVar(
    "gds_completions", default=None
)


@contextmanager
def collect_gds_completions() -> Iterator[list[GDSCompletion]]:
    """Capture GDS receipts submitted by this request on its worker.

    Yields:
        Receipts to validate after the request's transfer stream completes.
        Each receipt retains the native result independently of the stream's
        own submission tracking.
    """
    completions: list[GDSCompletion] = []
    token = _gds_completions.set(completions)
    try:
        yield completions
    finally:
        _gds_completions.reset(token)


class NvmeDmaEngine:
    """Stages slab-backed objects with GDS reads and writes."""

    def stage(
        self,
        memory_objs: Sequence[MemoryObj],
        buffers: Sequence[torch.Tensor],
        direction: "lmcache_native.TransferDirection",
    ) -> None:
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
        completions = _gds_completions.get()
        for memory_obj, buffer in zip(memory_objs, buffers, strict=True):
            slab_obj = cast(GDSMemoryObject, memory_obj)
            receipt = get_l1_gds_context(slab_obj.get_l1_manager()).transfer_async(
                slab_obj, buffer, slab_direction
            )
            if completions is not None:
                completions.append(receipt)
