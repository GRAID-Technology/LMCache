# SPDX-License-Identifier: Apache-2.0
"""NVMe DMA engine: objects held in a GDS slab."""

# Standard
from typing import Sequence, cast

# Third Party
import torch

# First Party
from lmcache.v1.gpu_connector.gds_context import SlabDirection, get_l1_gds_context
from lmcache.v1.memory_management import GDSMemoryObject, MemoryObj
from lmcache.v1.platform import stream as platform_stream
from lmcache.v1.platform.ops_types import TransferCompletion
import lmcache.lmcache_native as lmcache_native


class NvmeDmaEngine:
    """Stages slab-backed objects with GDS reads and writes."""

    def stage(
        self,
        memory_objs: Sequence[MemoryObj],
        buffers: Sequence[torch.Tensor],
        direction: "lmcache_native.TransferDirection",
    ) -> list[TransferCompletion]:
        """Queue one slab read or write per object on the current stream.

        For backends requiring read validation, wait for terminal completion
        and validate every read before returning. Consumers can then scatter
        staging bytes into KV pages without exposing a failed or short read.

        Args:
            memory_objs: Slab-backed objects (``GDSMemoryObject``).
            buffers: One registered staging region per object, on one device.
            direction: H2D reads the slab into the regions, D2H writes the
                regions to the slab.

        Returns:
            Receipts retained by the enclosing operation through completion.

        Raises:
            ValueError: An object and its staging region differ in size.
            OSError: An opted-in read failed or transferred fewer bytes.
        """
        slab_direction = (
            SlabDirection.READ
            if direction == lmcache_native.TransferDirection.H2D
            else SlabDirection.WRITE
        )
        receipts: list[TransferCompletion] = []
        read_checks: list[TransferCompletion] = []
        for memory_obj, buffer in zip(memory_objs, buffers, strict=True):
            slab_obj = cast(GDSMemoryObject, memory_obj)
            if slab_obj.get_size() != buffer.nbytes:
                raise ValueError("GDS object and staging buffer have different sizes")
            context = get_l1_gds_context(slab_obj.get_l1_manager())
            receipt = context.transfer_async(slab_obj, buffer, slab_direction)
            receipts.append(receipt)
            if (
                slab_direction is SlabDirection.READ
                and context.backend.requires_read_validation
            ):
                read_checks.append(receipt)
        if read_checks:
            device = buffers[0].device
            stream = platform_stream.current_stream(device)
            platform_stream.synchronize_stream(device, stream)
            for receipt in read_checks:
                receipt.validate()
        return receipts
