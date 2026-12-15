# SPDX-License-Identifier: Apache-2.0
"""Shared MP storage for CUDA GDS transfers."""

# Future
from __future__ import annotations

# Standard
from collections.abc import Callable, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from functools import partial
from typing import Any, Iterator
import errno
import threading

# Third Party
import torch

# First Party
from lmcache import torch_dev
from lmcache.logging import init_logger
from lmcache.v1.gpu_connector import gds_lease
from lmcache.v1.gpu_connector.gds_context import (
    SlabDirection,
    deregister_gds_gpu_buffer,
    get_l1_gds_context,
    register_gds_gpu_buffer,
)
from lmcache.v1.memory_management import GDSMemoryObject, MemoryObj
from lmcache.v1.multiprocess.read_preparation import PreparedOperation
from lmcache.v1.platform.ops_types import TransferCompletion

logger = init_logger(__name__)


@dataclass
class _Lane:
    buffer: torch.Tensor
    stream: Any
    free: list[tuple[int, int]]


@dataclass(eq=False)
class _Region:
    lane: _Lane
    start: int
    end: int
    tensor: torch.Tensor


@dataclass(frozen=True)
class _Progress:
    bytes_done: int
    retired: bool


class _Read:
    def __init__(
        self,
        pool: SharedWorkspace,
        region: _Region,
        receipt: TransferCompletion,
        event: Any,
    ) -> None:
        self.pool = pool
        self.region = region
        self.receipt = receipt
        self.event = event
        self.consumer: Any = None
        self.terminal: Any = None
        self.result = 0
        self.released = False

    def query(self) -> _Progress:
        """Report validated IO separately from final consumer retirement."""
        if not self.result and self.event.query():
            try:
                self.receipt.validate()
                self.result = self.region.tensor.nbytes
            except OSError:
                self.result = -errno.EIO
        return _Progress(
            self.result,
            bool(self.result and self.terminal is not None and self.terminal.query()),
        )

    def claim(self, raw_stream: int, device: torch.device) -> torch.Tensor:
        """Order the destination consumer and return the original DMA view."""
        if (
            self.consumer is not None
            or self.terminal is not None
            or device != self.pool.device
        ):
            raise RuntimeError("Invalid shared workspace claim")
        self.consumer = torch_dev.ExternalStream(raw_stream, device=device)
        self.consumer.wait_event(self.event)
        return self.region.tensor

    def retire(self, raw_stream: int) -> None:
        """Fence the final scatter on the claiming stream."""
        if self.consumer is None or self.consumer.cuda_stream != raw_stream:
            raise RuntimeError("Workspace consumer mismatch")
        self.terminal = self.consumer.record_event()

    def cancel(self) -> None:
        """An unclaimed read still owns its region until the IO event."""
        if self.consumer is None:
            self.terminal = self.event

    def release(self) -> None:
        """Return a region once both producer and consumer have finished."""
        if self.released or not self.query().retired:
            raise RuntimeError("Invalid shared workspace retirement")
        self.pool.recycle(self.region)
        self.released = True


class SharedWorkspace:
    """Bound registered lanes and all cache contexts' reserved slots per GPU."""

    def __init__(self, device: torch.device, capacity: int, lane_bytes: int) -> None:
        """Set device, aggregate byte budget and preferred lane allocation size."""
        self.device = device
        self.capacity = capacity
        self._lane_bytes = lane_bytes
        self._lock = threading.RLock()
        self._available = capacity
        self._lanes: list[_Lane] = []
        self._pending: list[tuple[Any, list[_Region]]] = []
        self._users = 0
        self._active: set[_Region] = set()
        self._cursor = 0
        self._pressure = False

    def attach(self, reserved: int) -> None:
        """Reserve foreground bytes, reclaiming only completely idle lanes."""
        with self._lock, torch_dev.device(self.device):
            self._reap()
            for lane in list(self._lanes):
                if reserved <= self._available:
                    break
                if lane.free == [(0, lane.buffer.nbytes)]:
                    self._drop(lane)
            if reserved > self._available:
                raise ValueError(
                    "Insufficient shared GDS budget for foreground buffers"
                )
            self._available -= reserved
            self._users += 1

    def detach(self, reserved: int) -> bool:
        """Release reserved bytes and return True after final pool drainage."""
        with self._lock, torch_dev.device(self.device):
            if self._users == 1:
                for event, _ in self._pending:
                    event.synchronize()
                self._reap()
                if self._active:
                    raise RuntimeError("Shared GDS workspace still has active leases")
                while self._lanes:
                    self._drop(self._lanes[-1])
            self._available += reserved
            self._users -= 1
            return self._users == 0

    def close(self) -> None:
        """Target teardown drains prepared operations. Cache contexts own lanes."""

    def prepare(self, memory_obj: MemoryObj) -> PreparedOperation | None:
        """Read into a leased destination without waiting for storage."""
        if not isinstance(memory_obj, GDSMemoryObject):
            return None
        with torch_dev.device(self.device):
            region = self._borrow(memory_obj.get_size())
            if region is None:
                return None
            return self._read_region(memory_obj, region)

    @contextmanager
    def reserve_reads(
        self, objects: Sequence[MemoryObj]
    ) -> Iterator[list[Callable[[], PreparedOperation]] | None]:
        """Reserve a lookup before issuing DMA, rolling back unused destinations.

        Args:
            objects: Ordered objects for this device in one request.

        Yields:
            One-shot submissions for the retained prefix, or None to retry
            after another consumer retires. Unsubmitted regions are released
            even when admission on a different device fails.
        """
        pending: dict[int, _Region] = {}
        submissions: list[Callable[[], PreparedOperation]] = []
        required = sum((obj.get_size() + 4095) & ~4095 for obj in objects)
        busy = False
        try:
            with self._lock, torch_dev.device(self.device):
                self._reap()
                occupied = bool(self._active)
                usable = self._available + sum(
                    lane.buffer.nbytes for lane in self._lanes
                )
                for index, obj in enumerate(objects):
                    region = self._borrow(obj.get_size())
                    if region is None:
                        # Idle fragmentation and registration limits cannot
                        # improve by polling. Stream the remainder instead.
                        busy = required <= usable and occupied and not self._pressure
                        if required > usable:
                            logger.warning(
                                "Oversized GDS LOOKUP on %s needs %d bytes, %d usable. "
                                "Prefetching %d/%d objects. Streaming the rest. "
                                "Increase --gds-l1-workspace-size-gb to fit this "
                                "request plus %d bytes of foreground reservations.",
                                self.device,
                                required,
                                usable,
                                index,
                                len(objects),
                                self.capacity - usable,
                            )
                        break
                    pending[index] = region
                    submissions.append(
                        partial(self._consume_reservation, pending, index, obj)
                    )
            yield None if busy else submissions
        finally:
            for unused in pending.values():
                self.recycle(unused)

    def _consume_reservation(
        self, pending: dict[int, _Region], index: int, obj: MemoryObj
    ) -> PreparedOperation:
        # A submission exception may follow accepted DMA. Retain the region
        # and allocation pin in that case rather than rolling either back.
        return self._read_region(obj, pending.pop(index))

    def _read_region(self, obj: MemoryObj, region: _Region) -> PreparedOperation:
        assert isinstance(obj, GDSMemoryObject)
        stream = region.lane.stream
        with (
            torch_dev.device(self.device),
            torch_dev.stream(stream),
            gds_lease.exclusive_read(
                region.tensor.data_ptr(), region.tensor.nbytes, stream.cuda_stream
            ),
        ):
            receipt = get_l1_gds_context(obj.get_l1_manager()).transfer_async(
                obj, region.tensor, SlabDirection.READ
            )
            return _Read(self, region, receipt, stream.record_event())

    @contextmanager
    def batch(
        self,
        objects: list[MemoryObj],
        buffers: list[torch.Tensor],
        consumer: Any,
        reading: bool,
        receipts: list[TransferCompletion],
    ) -> Iterator[None]:
        """Borrow foreground views through gather/write or read/scatter.

        Replace each available slot in buffers with its DMA view. Unavailable
        slots use the caller's guaranteed registered foreground allocation.
        Join every accepted lane on the caller stream, including on failure.
        """
        regions: list[_Region | None] = []
        with torch_dev.device(self.device):
            # An exceptional exit can leave the IO and consumer streams
            # unordered. Keep those regions active until a verified drain.
            for i, obj in enumerate(objects):
                if obj.get_size() != buffers[i].nbytes:
                    raise ValueError("GDS object and workspace sizes differ")
                region = self._borrow(obj.get_size())
                regions.append(region)
                if region is not None:
                    buffers[i] = region.tensor
            if reading:
                self._submit(
                    objects,
                    buffers,
                    regions,
                    consumer,
                    SlabDirection.READ,
                    receipts,
                )
            yield
            if not reading:
                self._submit(
                    objects,
                    buffers,
                    regions,
                    consumer,
                    SlabDirection.WRITE,
                    receipts,
                )
            leased = [r for r in regions if r is not None]
            if leased:
                event = consumer.record_event()
                with self._lock:
                    self._pending.append((event, leased))

    def recycle(self, region: _Region) -> None:
        """Coalesce a completed region with adjacent free extents."""
        with self._lock:
            self._active.remove(region)
            free = region.lane.free
            ranges = sorted([*free, (region.start, region.end)])
            free.clear()
            for start, end in ranges:
                if free and free[-1][1] == start:
                    free[-1] = (free[-1][0], end)
                else:
                    free.append((start, end))

    def _submit(
        self,
        objects: list[MemoryObj],
        buffers: list[torch.Tensor],
        regions: list[_Region | None],
        consumer: Any,
        direction: SlabDirection,
        receipts: list[TransferCompletion],
    ) -> None:
        ready = consumer.record_event() if direction == SlabDirection.WRITE else None
        streams: dict[int, Any] = {}
        try:
            for obj, buf, region in zip(objects, buffers, regions, strict=True):
                assert isinstance(obj, GDSMemoryObject)
                stream = region.lane.stream if region else consumer
                if region is not None:
                    streams[stream.cuda_stream] = stream
                    if ready is not None:
                        stream.wait_event(ready)
                lease = (
                    gds_lease.exclusive_read(
                        buf.data_ptr(), buf.nbytes, stream.cuda_stream
                    )
                    if region is not None and direction == SlabDirection.READ
                    else nullcontext()
                )
                with torch_dev.stream(stream), lease:
                    receipts.append(
                        get_l1_gds_context(obj.get_l1_manager()).transfer_async(
                            obj, buf, direction
                        )
                    )
        finally:
            for stream in streams.values():
                consumer.wait_event(stream.record_event())

    def _reap(self) -> None:
        pending = []
        for event, regions in self._pending:
            if event.query():
                for region in regions:
                    self.recycle(region)
            else:
                pending.append((event, regions))
        self._pending = pending

    def _drop(self, lane: _Lane) -> None:
        with torch_dev.stream(lane.stream):
            deregister_gds_gpu_buffer(lane.buffer)
        self._available += lane.buffer.nbytes
        self._lanes = [item for item in self._lanes if item is not lane]

    def _borrow(self, size: int) -> _Region | None:
        aligned = (size + 4095) & ~4095
        with self._lock:
            self._reap()
            # Grow on demand so late clients can still reserve foreground
            # space. Rotate submissions across independent registered streams.
            if (
                not self._pressure
                and self._available >= aligned
                and len(self._lanes) < 4
                and len(self._active) >= len(self._lanes)
            ):
                self._grow(aligned)
            for step in range(len(self._lanes)):
                index = (self._cursor + step) % len(self._lanes)
                lane = self._lanes[index]
                for i, (start, end) in enumerate(lane.free):
                    limit = start + aligned
                    if limit > end:
                        continue
                    lane.free[i : i + 1] = [(limit, end)] if limit < end else []
                    region = _Region(
                        lane, start, limit, lane.buffer[start : start + size]
                    )
                    self._active.add(region)
                    self._cursor = index + 1
                    return region
            if (
                not self._pressure
                and self._available >= aligned
                and self._grow(aligned)
            ):
                lane = self._lanes[-1]
                lane.free = (
                    [(aligned, lane.buffer.nbytes)]
                    if aligned < lane.buffer.nbytes
                    else []
                )
                region = _Region(lane, 0, aligned, lane.buffer[:size])
                self._active.add(region)
                return region
            return None

    def _grow(self, aligned: int) -> bool:
        length = min(self._available, max(self._lane_bytes, aligned))
        stream = torch_dev.Stream(device=self.device)
        try:
            with torch_dev.stream(stream):
                buffer = torch.empty(length, dtype=torch.uint8, device=self.device)
                register_gds_gpu_buffer(buffer)
        except (BlockingIOError, torch.OutOfMemoryError) as error:
            if isinstance(error, BlockingIOError) and error.errno != errno.EAGAIN:
                raise
            # A backend may retain a rejected allocation until session close.
            # Never repeatedly allocate after exhausting registration resources.
            self._pressure = True
            logger.warning(
                "Shared GDS workspace growth stopped at %d bytes on %s: %s",
                self.capacity - self._available,
                self.device,
                error,
            )
            return False
        self._available -= length
        self._lanes.append(_Lane(buffer, stream, [(0, length)]))
        return True


_POOLS: dict[torch.device, SharedWorkspace] = {}
_LOCK = threading.Lock()


def attach_workspace(
    device: torch.device, budget: int, reserved: int
) -> SharedWorkspace:
    """Share a single slab's device budget across MP client registrations."""
    with _LOCK:
        pool = _POOLS.get(device)
        if pool is None:
            pool = SharedWorkspace(
                device, budget, min(512 << 20, max(16 << 20, budget // 8))
            )
        if pool.capacity != budget:
            raise ValueError("Conflicting per-device GDS workspace budgets")
        pool.attach(reserved)
        _POOLS[device] = pool
        return pool


def detach_workspace(pool: SharedWorkspace, reserved: int) -> None:
    """Drop a context reservation and forget the final drained pool."""
    with _LOCK:
        if pool.detach(reserved):
            del _POOLS[pool.device]
