# SPDX-License-Identifier: Apache-2.0
"""Interfaces for stream-ordered GPU storage IO."""

# Standard
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from types import TracebackType
from typing import ClassVar
import ctypes

# Third Party
import torch

# First Party
from lmcache.v1.gpu_connector.gds_backends._driver import SharedDriver


class GDSUncertainCompletionError(RuntimeError):
    """The backend cannot prove that DMA consumers released the transfer ranges."""


@dataclass(frozen=True)
class ReadSegment:
    """One aligned read into a registered logical region."""

    buf_base: int
    size: int
    file_offset: int
    buf_offset: int


@dataclass(frozen=True)
class PeerReadState:
    """Live generation and route of an eligible same-node peer read."""

    generation: int
    degraded: bool


class Submission:
    """Native IO arguments retained until the issuing stream completes.

    Keep the pointer-backed fields unchanged while IO is pending. After completion,
    bytes_done holds the transferred byte count or a negative IO error.
    """

    # Keep per-IO objects compact while allowing weakref lifetime checks.
    __slots__ = ("size", "file_offset", "buf_offset", "result", "__weakref__")

    def __init__(self, size: int, file_offset: int, buf_offset: int) -> None:
        self.size = ctypes.c_size_t(size)
        self.file_offset = ctypes.c_int64(file_offset)
        self.buf_offset = ctypes.c_int64(buf_offset)
        self.result = ctypes.c_int64(0)

    @property
    def bytes_done(self) -> int:
        """Return the completed byte count, or the driver's negative error."""
        return self.result.value


class GDSBackend(ABC):
    """Backend owned by one GDSContext.

    The context opens a slab and manages GPU buffer/stream lifetimes. How the
    backend opens or registers its storage is internal to the implementation.
    Construction and selection must not load native drivers. Platform requirements
    belong to each implementation. Backends with process-wide native state define
    a class-level SharedDriver in _driver. Complete DMA and release this context's
    registrations and handles before releasing driver ownership. Only the last
    owner closes the native session; native errors propagate to the caller.
    """

    name: ClassVar[str]
    #: Require terminal read completion and full-byte validation before consumers
    #: use a staging buffer. Other backends retain stream-ordered consumption.
    requires_read_validation: ClassVar[bool] = False
    _driver: ClassVar[SharedDriver | None] = None

    @classmethod
    def is_default(cls) -> bool:
        """Whether auto selection may use this backend, without loading its driver."""
        return False

    def validate_environment(self) -> None:
        """Raise ValueError for an unsupported runtime; the default accepts all."""
        return None

    def allocate_staging_buffer(
        self, nbytes: int, device: torch.device
    ) -> torch.Tensor:
        """Allocate a flat uint8 staging tensor with exactly nbytes logical bytes.

        Args:
            nbytes: Positive logical staging capacity in bytes.
            device: Explicit accelerator device.
        Returns:
            Contiguous byte tensor retained until release_staging_buffer.
        Raises:
            ValueError: The backend cannot represent the requested capacity.
            OSError: Native preparation fails.
        """
        return torch.empty(nbytes, dtype=torch.uint8, device=device)

    @property
    def uses_windowed_transfers(self) -> bool:
        """Whether transfer workspaces are distinct from registered I/O windows."""
        return False

    @property
    def restore_device(self) -> torch.device | None:
        """Return the backend-pinned restore device, if there is one."""
        return None

    @property
    def direct_read_workspace_limit(self) -> int:
        """Return the eligible read workspace size in bytes, or zero."""
        return 0

    @property
    def read_workspace_bytes(self) -> int:
        """Return the shared read workspace capacity per rank, or zero."""
        return 0

    @property
    def requires_registered_read_workspace(self) -> bool:
        """Whether slab restores must target a registered rank workspace."""
        return False

    @property
    def direct_read_max_bytes_in_flight(self) -> int:
        """Return the higher budget for batches of direct destinations, or zero."""
        return 0

    @property
    def read_max_bytes_in_flight(self) -> int:
        """Return the per-rank prefetch byte budget, or zero when disabled."""
        return 0

    def supports_direct_read_workspace(self, device: torch.device) -> bool:
        """Check whether a rank can register its workspace for direct reads."""
        return device == self.restore_device

    @property
    def foreground_transfer_alignment(self) -> int:
        """Return the byte alignment of foreground write segments."""
        return 4096

    @property
    def allocation_ranges(self) -> tuple[tuple[int, int], ...] | None:
        """Return eligible (offset, length) slab ranges, or None for the whole slab."""
        return None

    @classmethod
    def validate_config(
        cls, options: dict[str, object], *, use_direct_io: bool
    ) -> None:
        """Validate backend-owned options without opening the slab.

        Args:
            options: Decoded GDS backend settings.
            use_direct_io: Whether the slab uses direct I/O.
        Raises:
            ValueError: This backend accepts no options by default.
        """
        if options:
            raise ValueError(
                f"GDS backend {cls.name!r} does not accept backend options"
            )

    def configure(self, options: dict[str, object], *, use_direct_io: bool) -> None:
        """Apply backend-owned options before opening the slab.

        Args:
            options: Decoded GDS backend settings.
            use_direct_io: Whether the slab uses direct I/O.
        Raises:
            ValueError: The options are invalid for the backend.
        """
        self.validate_config(options, use_direct_io=use_direct_io)

    @property
    def concurrent_write_windows(self) -> int:
        """Return the maximum number of write windows per producer."""
        return 1

    def validate_foreground_device(self, device: torch.device) -> None:
        """Raise ValueError if the device cannot serve foreground writes and reads."""
        return None

    def allocate_foreground_staging_buffer(
        self, nbytes: int, device: torch.device
    ) -> torch.Tensor:
        """Allocate a registered-window candidate for foreground writes.

        Args:
            nbytes: Maximum requested payload bytes.
            device: GPU owning the payload.
        Returns:
            An unregistered byte tensor with up to nbytes of usable space.
        """
        return self.allocate_staging_buffer(nbytes, device)

    def allocate_foreground_staging_group(
        self, nbytes: int, device: torch.device, count: int
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        """Return one retained allocation and up to count equal-sized I/O views.

        Args:
            nbytes: Maximum payload bytes in each view.
            device: Device owning the allocation.
            count: Number of additional windows requested, at least one.
        Returns:
            Allocation to release after deregistration, and views to register.
        """
        buffer = self.allocate_foreground_staging_buffer(nbytes, device)
        return buffer, (buffer,)

    def allocate_migration_staging_buffer(
        self, nbytes: int, device: torch.device
    ) -> torch.Tensor:
        """Allocate demotion staging with up to nbytes of writable payload space.

        Args:
            nbytes: Maximum payload bytes, excluding backend-owned scratch.
            device: Explicit accelerator device.
        Returns:
            A flat byte tensor retained until release_staging_buffer.
        """
        return self.allocate_staging_buffer(nbytes, device)

    def release_staging_buffer(self, buffer: torch.Tensor) -> None:
        """Release idle staging after all logical registrations are removed.

        Args:
            buffer: Tensor returned by allocate_staging_buffer.
        Raises:
            OSError: Native release failed; retain ownership for a later retry.
        """
        return None

    @abstractmethod
    def open_slab(self, location: str, size: int, direct_io: bool) -> "GDSHandle":
        """Prepare size bytes at location for IO; release resources on failure."""

    @abstractmethod
    def register_buffer(self, buf: torch.Tensor) -> None:
        """Register a contiguous GPU tensor for DMA.

        Retain the tensor until all IO completes and the region is unregistered.
        """

    @abstractmethod
    def deregister_buffer(self, buf: torch.Tensor) -> None:
        """Unregister the same base pointer without freeing the caller's tensor."""

    @abstractmethod
    def register_stream(self, raw_stream: int) -> None:
        """Prepare a native stream handle for IO without taking ownership of it."""

    @abstractmethod
    def deregister_stream(self, raw_stream: int) -> None:
        """Release registration after IO completes, leaving the stream alive."""

    def close_driver(self) -> None:
        """Release this owner's session use; unused/repeated releases do nothing."""
        if self._driver is not None:
            self._driver.release(self, self._close_driver)

    def _ensure_driver_open(self) -> None:
        """Acquire session ownership before registration, opening on first use."""
        if self._driver is not None:
            self._driver.acquire(self, self._open_driver)

    def _open_driver(self) -> None:
        """Perform native initialization; the default requires none."""
        return None

    def _close_driver(self) -> None:
        """Perform native cleanup; the default requires none."""
        return None


class GDSHandle(ABC):
    """Own a slab's IO resources, with path identifying its location.

    IO sizes and offsets are in bytes: buf_offset is relative to the registered
    buf_base, and file_offset is relative to the slab. Operations are ordered on
    raw_stream. Keep the buffer, stream, handle, and Submission alive until completion.
    Submission errors raise immediately; deferred errors appear in bytes_done.
    """

    def __init__(self, path: str) -> None:
        self.path = path

    @property
    def concurrent_read_windows(self) -> int:
        """Return the number of read windows that can run concurrently per rank.

        Counts above one require ``read_window`` to return a terminal receipt
        when called from a host worker on a separately registered stream.
        """
        return 1

    @property
    def supports_read_batch(self) -> bool:
        """Return whether this handle submits terminal native direct-read batches."""
        return False

    def read_batch(
        self, segments: Sequence[ReadSegment], raw_stream: int
    ) -> list[Submission]:
        """Wait for a batch of reads into disjoint registered destinations.

        Args:
            segments: Direct read segments within one GPU workspace.
            raw_stream: The registered CUDA stream ordering this batch.
        Returns:
            Terminal receipts in segment order.
        Raises:
            NotImplementedError: The backend has no native batch implementation.
            OSError: Batch admission failed.
        """
        raise NotImplementedError

    def prepare_peer_read_workspace(self, buffer: torch.Tensor) -> bool:
        """Qualify a registered peer buffer for direct reads into this rank.

        Args:
            buffer: Registered buffer owned by a peer GPU of this slab.
        Returns:
            True if the storage path can retain the peer destination for DMA.
        Raises:
            OSError: Native registration failed unexpectedly.
        """
        return False

    def peer_read_state(self) -> PeerReadState | None:
        """Return the current peer route, or None for backends without live routing.

        Raises:
            OSError: The current storage state admits neither peer route.
        """
        return None

    def prepare_read_staging(self, buffer: torch.Tensor, peer: torch.device) -> None:
        """Qualify the registered controller buffer for storage and peer copying.

        Args:
            buffer: Storage destination on the controller GPU.
            peer: Rank GPU that reads the completed staging buffer.
        Raises:
            OSError: Native or peer-copy qualification fails.
        """
        raise NotImplementedError

    def copy_read_staging(
        self, source: torch.Tensor, destination: torch.Tensor, stream: int
    ) -> None:
        """Enqueue logical bytes from qualified staging onto the peer GPU.

        Args:
            source: Completed byte view of the controller allocation.
            destination: Equally sized byte view on the peer GPU.
            stream: CUDA stream handle on the peer GPU.
        Raises:
            RuntimeError: The GPU copy could not be issued safely.
        """
        raise NotImplementedError

    def write_from_host(self, data: memoryview, offset: int, extent: int) -> None:
        """Complete a synchronous host write and initialize the extent's padding.

        Args:
            data: Contiguous writable host view of the logical payload.
            offset: Physical allocation's starting file offset in bytes.
            extent: Full allocated size in bytes, including padding.
        Raises:
            OSError: The backend does not support this operation or the I/O fails.
        """
        raise OSError("This GDS backend does not support host writes")

    @abstractmethod
    def read_async(
        self,
        buf_base: int,
        size: int,
        file_offset: int,
        buf_offset: int,
        raw_stream: int,
    ) -> Submission:
        """Enqueue a slab-to-GPU read and return its in-flight Submission."""

    def read_window(
        self,
        buf_base: int,
        size: int,
        file_offset: int,
        buf_offset: int,
        raw_stream: int,
    ) -> Submission:
        """Read into a leased window on its caller-owned stream.

        A backend may perform I/O on the calling thread. The caller must
        synchronize the stream and validate the receipt before reusing the
        registered destination.

        Args:
            buf_base: Registered buffer base address.
            size: Number of bytes to read.
            file_offset: Starting byte within the slab.
            buf_offset: Starting byte within the registered buffer.
            raw_stream: Native handle of the window's stream.
        Returns:
            A receipt for the storage I/O.
        Raises:
            OSError: The read is rejected before submission.
        """
        return self.read_async(buf_base, size, file_offset, buf_offset, raw_stream)

    @abstractmethod
    def write_async(
        self,
        buf_base: int,
        size: int,
        file_offset: int,
        buf_offset: int,
        raw_stream: int,
    ) -> Submission:
        """Enqueue a GPU-to-slab write and return its in-flight Submission."""

    @abstractmethod
    def close(self) -> None:
        """Release this slab's resources; repeated calls do nothing.

        The caller must complete IO first. This does not close the backend's driver.
        """

    def __enter__(self) -> "GDSHandle":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()
