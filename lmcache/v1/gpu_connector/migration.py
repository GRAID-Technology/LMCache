# SPDX-License-Identifier: Apache-2.0
"""Bounded, stream-owned RAM-to-GDS copying for local hierarchy demotion."""

# Standard
from dataclasses import dataclass
import threading
import time

# Third Party
import torch

# First Party
from lmcache import torch_dev, torch_device_type
from lmcache.logging import init_logger
from lmcache.v1.distributed.internal_api import MigrationCopyUncertainError
from lmcache.v1.gpu_connector.gds_backends.base import GDSUncertainCompletionError
from lmcache.v1.gpu_connector.gds_context import (
    GDSCompletion,
    GDSContext,
    SlabDirection,
    get_l1_gds_context,
)
from lmcache.v1.gpu_connector.gpu_ops import lmcache_memcpy_slice_async_h2d
from lmcache.v1.memory_management import GDSMemoryObject, MemoryObj, MemoryObjMetadata
from lmcache.v1.platform import stream as platform_stream

logger = init_logger(__name__)

_STAGING_BYTES = 16 * 1024 * 1024
_ALIGNMENT = 4096
_COPY_TIMEOUT_S = 30.0


def _gds_slice(destination: GDSMemoryObject, offset: int, size: int) -> GDSMemoryObject:
    """Describe an aligned byte range without changing the allocation's metadata.

    Args:
        destination: Original destination whose manager owns the physical extent.
        offset: Byte offset within its logical allocation.
        size: Aligned byte length of the range.

    Returns:
        A metadata-only view used solely for common GDS submission.
    """
    view = GDSMemoryObject(
        MemoryObjMetadata(
            shape=torch.Size([size]),
            dtype=torch.uint8,
            address=destination.slab_offset + offset,
            phy_size=size,
            ref_count=1,
            shapes=[torch.Size([size])],
            dtypes=[torch.uint8],
        )
    )
    owner = destination.get_l1_manager()
    if owner is not None:
        view.set_l1_manager(owner)
    return view


def create_migration_copy_provider(cuda_device: int = 0) -> "GDSMigrationCopyProvider":
    """Create the provider on an explicitly selected accelerator.

    Args:
        cuda_device: Visible CUDA device index. Zero is also the default on
            other accelerator platforms.
    Returns:
        A provider allocating its bounded GPU buffer before manager startup.
        GDS registration is deferred until its owning slab exists.

    Raises:
        ValueError: The selected accelerator is unavailable.
        RuntimeError: Device stream or staging allocation cannot be created.
    """
    if not torch_dev.is_available():
        raise ValueError("RAM-to-GDS demotion requires an available accelerator")
    if (torch_device_type != "cuda" and cuda_device != 0) or not (
        0 <= cuda_device < torch_dev.device_count()
    ):
        raise ValueError(f"demotion_cuda_device {cuda_device} is not available")
    return GDSMigrationCopyProvider(torch.device(torch_device_type, cuda_device))


class HostGDSMigrationCopyProvider:
    """Demote aligned RAM through synchronous filesystem writes."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._closed = False
        self._active = False
        self._validated_bytes = 0

    def copy(self, source: MemoryObj, destination: MemoryObj) -> None:
        """Write an exclusively held GDS allocation from contiguous pinned RAM.

        A return proves terminal completion and a full byte count. Invalid
        input or a short or failed synchronous write leaves publication to
        the caller's rollback path.
        """
        with self._lock:
            if self._closed:
                raise RuntimeError("Host migration provider is closed")
            size = source.get_size()
            raw = source.raw_tensor
            if (
                not isinstance(destination, GDSMemoryObject)
                or size <= 0
                or destination.get_size() != size
                or raw is None
                or raw.device.type != "cpu"
                or not raw.is_contiguous()
                or raw.nbytes < size
            ):
                raise ValueError("Host demotion requires matching RAM/GDS objects")
            context = get_l1_gds_context(destination.get_l1_manager())
            view = raw.view(torch.uint8).reshape(-1)[:size].numpy()
            self._active = True
            try:
                with memoryview(view) as data:
                    context.write_from_host(destination, data)
                self._validated_bytes += size
            finally:
                self._active = False

    def report_status(self) -> dict[str, object]:
        """Report host transfer activity and successfully demoted logical bytes."""
        return {
            "device": "cpu",
            "copy_active": self._active,
            "validated_bytes": self._validated_bytes,
            "quarantine_reason": "",
        }

    def close(self) -> None:
        """Wait for any synchronous write to return before closing."""
        with self._lock:
            self._closed = True


@dataclass
class _ActiveCopy:
    """Retain both allocation objects and native arguments through completion."""

    source: MemoryObj
    destination: GDSMemoryObject
    receipt: GDSCompletion | None = None
    event: platform_stream.CompletionEvent | None = None


class GDSMigrationCopyProvider:
    """Serialize copies through at most 16 MiB of registered GPU staging.

    Source and destination allocation pins belong to the caller. Successful
    return proves stream completion and validates every GDS byte count. Unknown
    completion permanently retains this provider's staging and object references.
    The dedicated background stream uses the platform's lowest priority; demand
    streams already at that priority are not reprioritized.

    Args:
        device: Explicit accelerator device, independent of worker thread state.

    Raises:
        RuntimeError: The platform cannot allocate the staging buffer or stream.
    """

    def __init__(self, device: torch.device) -> None:
        self._device = device
        self._stream = platform_stream.create_background_stream(device)
        with platform_stream.stream_context(device, self._stream):
            allocation = torch.empty(_STAGING_BYTES, dtype=torch.uint8, device=device)
        offset = (-allocation.data_ptr()) % _ALIGNMENT
        usable = ((_STAGING_BYTES - offset) // _ALIGNMENT) * _ALIGNMENT
        self._allocation: torch.Tensor | None = allocation
        self._staging: torch.Tensor | None = allocation[offset : offset + usable]
        self._capacity = usable
        self._operation_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._active: _ActiveCopy | None = None
        self._context: GDSContext | None = None
        self._closed = False
        self._quarantine_reason = ""
        self._completed_bytes = 0

    def copy(self, source: MemoryObj, destination: MemoryObj) -> None:
        """Copy aligned logical contents and validate each bounded staging reuse.

        Args:
            source: Pinned RAM allocation retained by the controller.
            destination: Pinned GDS staging allocation with matching logical size.

        Raises:
            ValueError: Objects or 4-KiB logical alignment are invalid before I/O.
            OSError: Completed storage I/O failed validation or the copy exhausted
                its deadline between safely completed chunks; RAM stays valid.
            MigrationCopyUncertainError: Completion cannot be proved; keep both
                manager pins and this provider alive until process recovery.
            RuntimeError: The provider has already closed.

        Note:
            Unaligned lengths are deliberately ineligible: padding a GDS write
            would not fix existing demand reads that use the logical byte count.
        """
        with self._operation_lock:
            with self._state_lock:
                if self._closed:
                    raise RuntimeError("Migration provider is closed")
                if self._quarantine_reason:
                    raise MigrationCopyUncertainError(self._quarantine_reason)
            size = source.get_size()
            if (
                not isinstance(destination, GDSMemoryObject)
                or isinstance(source, GDSMemoryObject)
                or size <= 0
                or size != destination.get_size()
                or size % _ALIGNMENT
                or destination.slab_offset % _ALIGNMENT
            ):
                raise ValueError(
                    "Demotion requires matching RAM/GDS objects aligned to 4096 bytes"
                )
            source_tensor = source.raw_tensor
            if (
                source_tensor is None
                or source_tensor.device.type != "cpu"
                or not source_tensor.is_contiguous()
                or source_tensor.nbytes < size
            ):
                raise ValueError("Demotion source must expose contiguous RAM bytes")
            context = get_l1_gds_context(destination.get_l1_manager())
            staging = self._staging
            assert staging is not None
            with platform_stream.stream_context(self._device, self._stream):
                if self._context is None:
                    allocation = context.allocate_staging_buffer(
                        _STAGING_BYTES, self._device, for_migration=True
                    )
                    offset = (-allocation.data_ptr()) % _ALIGNMENT
                    self._capacity = (
                        (allocation.nbytes - offset) // _ALIGNMENT
                    ) * _ALIGNMENT
                    self._allocation = allocation
                    staging = allocation[offset : offset + self._capacity]
                    self._staging = staging
                    try:
                        context.register_gpu_buffer(staging)
                    except (RuntimeError, OSError, ValueError) as error:
                        try:
                            context.release_staging_buffer(allocation)
                        except OSError:
                            logger.exception(
                                "Failed to release unregistered migration staging"
                            )
                        raise OSError(
                            "Cannot register migration staging buffer"
                        ) from error
                    self._context = context
                elif self._context is not context:
                    raise ValueError("A migration provider cannot mix GDS slabs")
            active = _ActiveCopy(source, destination)
            with self._state_lock:
                self._active = active
            deadline = time.monotonic() + _COPY_TIMEOUT_S
            try:
                for offset in range(0, size, self._capacity):
                    if time.monotonic() >= deadline:
                        raise OSError(
                            "Migration deadline reached between completed chunks"
                        )
                    length = min(self._capacity, size - offset)
                    self._copy_chunk(
                        active, context, staging[:length], offset, deadline
                    )
                    with self._state_lock:
                        self._completed_bytes += length
            finally:
                with self._state_lock:
                    if not self._quarantine_reason:
                        self._active = None

    def close(self) -> None:
        """Wait for the copying worker and release only known-idle registrations.

        Raises:
            MigrationCopyUncertainError: Stream completion is unknown; all objects
                and staging remain owned rather than being freed unsafely.
            RuntimeError: Registration teardown failed; resources remain retained.
        """
        with self._operation_lock:
            with self._state_lock:
                if self._closed:
                    return
                if self._quarantine_reason:
                    raise MigrationCopyUncertainError(self._quarantine_reason)
            if self._context is not None:
                staging = self._staging
                assert staging is not None
                with platform_stream.stream_context(self._device, self._stream):
                    self._context.deregister_gpu_buffer(staging)
                    allocation = self._allocation
                    assert allocation is not None
                    self._context.release_staging_buffer(allocation)
            with self._state_lock:
                self._staging = None
                self._allocation = None
                self._closed = True

    def report_status(self) -> dict[str, object]:
        """Return bounded staging usage, copying progress, and quarantine state.

        Returns:
            Capacity/allocated bytes, active-copy flag, validated byte count,
            explicit device, and quarantine reason. This does not wait for DMA.
        """
        with self._state_lock:
            return {
                "device": str(self._device),
                "staging_capacity_bytes": self._capacity,
                "staging_allocated_bytes": (
                    self._allocation.nbytes if self._allocation is not None else 0
                ),
                "copy_active": self._active is not None,
                "validated_bytes": self._completed_bytes,
                "quarantine_reason": self._quarantine_reason,
            }

    def _copy_chunk(
        self,
        active: _ActiveCopy,
        context: GDSContext,
        staging: torch.Tensor,
        offset: int,
        deadline: float,
    ) -> None:
        """Order RAM copy, GDS write and a terminal event on the same stream."""
        terminal = False
        try:
            with platform_stream.stream_context(self._device, self._stream):
                lmcache_memcpy_slice_async_h2d(active.source, staging, offset)
                active.receipt = context.transfer_async(
                    _gds_slice(active.destination, offset, staging.nbytes),
                    staging,
                    SlabDirection.WRITE,
                    for_migration=True,
                )
                active.event = platform_stream.record_completion_event(
                    self._device, self._stream
                )
            while not active.event.is_complete():
                if time.monotonic() >= deadline:
                    raise MigrationCopyUncertainError(
                        "Migration stream deadline expired without terminal proof"
                    )
                time.sleep(0.001)
            terminal = True
        except (RuntimeError, OSError, ValueError, TypeError) as error:
            raise MigrationCopyUncertainError(
                "Migration stream completion is unknown"
            ) from error
        finally:
            if not terminal:
                with self._state_lock:
                    self._quarantine_reason = "Migration stream completion is unknown"
        try:
            active.receipt.validate()
        except GDSUncertainCompletionError as error:
            with self._state_lock:
                self._quarantine_reason = str(error)
            raise MigrationCopyUncertainError(str(error)) from error
