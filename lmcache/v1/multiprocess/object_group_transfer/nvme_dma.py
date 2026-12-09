# SPDX-License-Identifier: Apache-2.0
"""NVMe DMA engine: objects held in a GDS slab."""

# Standard
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Sequence, cast

# Third Party
import torch

# First Party
from lmcache.v1.gpu_connector.gds_context import (
    GDSContext,
    SlabDirection,
    get_l1_gds_context,
)
from lmcache.v1.memory_management import GDSMemoryObject, MemoryObj
from lmcache.v1.platform import stream as platform_stream
from lmcache.v1.platform.ops_types import TransferCompletion
import lmcache.lmcache_native as lmcache_native

# The cache-context transfer hook also serves external accelerator plugins with
# a stable signature. Scope batching to the retrieve on this rank's worker.
_direct_read_batch: ContextVar["DirectReadBatch | None"] = ContextVar(
    "direct_read_batch", default=None
)


def get_direct_read_batch() -> "DirectReadBatch | None":
    """Return the collector scoped to the current rank retrieve, if enabled."""
    return _direct_read_batch.get()


@contextmanager
def scope_direct_read_batch(
    receipts: list[TransferCompletion],
    enabled: bool,
    *,
    prefetched: dict[MemoryObj, torch.Tensor] | None = None,
) -> Iterator["DirectReadBatch | None"]:
    """Bind a collector without changing the cache-context transfer interface.

    The caller flushes successful work before leaving its retrieve transaction.
    Scopes that exit early discard work that has not yet been submitted.

    Args:
        receipts: Destination list for completed native read receipts.
        enabled: Whether to collect direct read batches in this retrieve.
        prefetched: Already checked, request-owned GPU views for resident objects.

    Yields:
        The transaction's collector, or None when disabled.
    """
    batch = DirectReadBatch(receipts, prefetched) if enabled else None
    token = _direct_read_batch.set(batch)
    try:
        yield batch
    finally:
        _direct_read_batch.reset(token)


class DirectReadBatch:
    """Combine direct reads before their scatter on one rank's consuming stream."""

    def __init__(
        self,
        receipts: list[TransferCompletion],
        prefetched: dict[MemoryObj, torch.Tensor] | None = None,
    ) -> None:
        self._receipts = receipts
        self._prefetched = prefetched
        self._context: GDSContext | None = None
        self._reads: list[tuple[GDSMemoryObject, torch.Tensor]] = []
        self._slots: list[tuple[int, int]] = []
        self._scatters: list[Callable[[], None]] = []

    def prefetched_buffers(
        self, objects: Sequence[MemoryObj]
    ) -> list[torch.Tensor] | None:
        """Return ready workspace views in order if every object is prefetched.

        Args:
            objects: The retrieve's physically pinned object identities.
        Returns:
            Views in object order, or None if any object needs a normal read.
        """
        if self._prefetched is None or not all(
            obj in self._prefetched for obj in objects
        ):
            return None
        return [self._prefetched[obj] for obj in objects]

    def enqueue(
        self,
        objects: Sequence[MemoryObj],
        buffers: Sequence[torch.Tensor],
        scatter: Callable[[], None],
    ) -> bool:
        """Queue a scatter after reading the objects into registered destinations.

        Args:
            objects: Objects held by the caller's retrieve transaction.
            buffers: Corresponding GPU staging views on the current stream.
            scatter: Enqueue the consuming kernels after all reads validate.
        Returns:
            True if deferred. False lets the caller use its ordinary transfer path.
        Raises:
            OSError: An earlier batch failed while draining before reusing a slot.
        """
        if not objects or not all(isinstance(obj, GDSMemoryObject) for obj in objects):
            return False
        owner = objects[0].get_l1_manager()
        if any(obj.get_l1_manager() != owner for obj in objects):
            return False
        context = get_l1_gds_context(owner)
        if not context.can_combine_direct_reads(buffers):
            return False
        reads = list(
            zip(cast(Sequence[GDSMemoryObject], objects), buffers, strict=True)
        )
        slots = [
            (buffer.data_ptr(), buffer.data_ptr() + ((buffer.nbytes + 4095) & -4096))
            for buffer in buffers
        ]
        if self._reads and (
            self._context is not context
            or any(a < d and c < b for a, b in slots for c, d in self._slots)
        ):
            self.flush()
        self._context = context
        self._reads.extend(reads)
        self._slots.extend(slots)
        self._scatters.append(scatter)
        return True

    def flush(self) -> None:
        """Read the current batch, validate completions, and enqueue its scatter.

        Raises:
            OSError: A read fails or completes short. No scatter is enqueued.
        """
        if not self._reads:
            return
        assert self._context is not None
        self._receipts.extend(self._context.prefetch_reads(self._reads))
        self._reads.clear()
        self._slots.clear()
        scatters, self._scatters = self._scatters, []
        for scatter in scatters:
            scatter()


class NvmeDmaEngine:
    """Stages slab-backed objects with GDS reads and writes."""

    def stage(
        self,
        memory_objs: Sequence[MemoryObj],
        buffers: Sequence[torch.Tensor],
        direction: "lmcache_native.TransferDirection",
    ) -> list[TransferCompletion]:
        """Stage objects on the current stream, using prefetch when configured.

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
        pairs = list(
            zip(
                (cast(GDSMemoryObject, obj) for obj in memory_objs),
                buffers,
                strict=True,
            )
        )
        if slab_direction is SlabDirection.READ and pairs:
            owner = pairs[0][0].get_l1_manager()
            context = get_l1_gds_context(owner)
            if context.backend.read_max_bytes_in_flight and all(
                obj.get_l1_manager() == owner for obj, _ in pairs
            ):
                return list(context.prefetch_reads(pairs))
        receipts: list[TransferCompletion] = []
        read_checks: list[TransferCompletion] = []
        for slab_obj, buffer in pairs:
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
            for read_check in read_checks:
                read_check.validate()
        return receipts
