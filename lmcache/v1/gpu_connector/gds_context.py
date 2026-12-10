# SPDX-License-Identifier: Apache-2.0
"""GPUDirect Storage data path owned by the active GDS L1 manager.

The manager opens its slab before GPU cache contexts register staging buffers.
Transfers resolve the context from the memory object's owner, and manager
shutdown drains submissions before closing the slab. One slab per process is
supported because native stream registration is process-wide. Unowned legacy
objects retain the separately initialized singleton path.

The backend clears the slab at startup, so GDS L1 does not survive a restart.
Construction fails if the requested GDS backend is unavailable.
"""

# Standard
from collections import deque
from collections.abc import Iterator, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from itertools import pairwise
from typing import Optional
import bisect
import enum
import errno
import functools
import threading

# Third Party
import torch

# First Party
from lmcache import torch_dev
from lmcache.logging import init_logger
from lmcache.v1.distributed.config import GdsL1Config
from lmcache.v1.gpu_connector._gds_backends import create_backend
from lmcache.v1.gpu_connector.gds_backends.base import (
    GDSBackend,
    GDSHandle,
    GDSUncertainCompletionError,
    PeerReadState,
    ReadSegment,
    Submission,
)
from lmcache.v1.memory_management import GDSMemoryObject
from lmcache.v1.platform import stream as platform_stream

logger = init_logger(__name__)

_GDS_ALIGNMENT = 4096
# A single GDS buffer registration / DMA is capped at 16 MiB (both cuFile and
# hipFile); larger buffers and chunks are registered and transferred in
# <=16 MiB regions.
_MAX_GDS_REGION = 16 * 1024 * 1024
_MAX_WINDOW_DEVICES = 8
_MAX_PREFETCH_READS_PER_RANK = 8
_MAX_DIRECT_PREFETCH_READS_PER_RANK = 22
# GDS submissions to accumulate before recording a completion event and
# draining finished ones (keeps the live submission set bounded).
_SUBMISSION_CHECKPOINT_EVERY = 64

# L1 topology is established before GPU cache contexts register their buffers.
_owner_contexts: dict[int, "GDSContext"] = {}
_owner_contexts_lock = threading.Lock()


def initialize_l1_gds_context(owner: int, config: GdsL1Config) -> None:
    """Open the slab owned by an L1 before GPU staging buffers are registered.

    Args:
        owner: Process-local L1 identity stamped on its memory objects.
        config: Slab location and backend settings.

    Raises:
        ValueError: Another GDS slab is already active in this process.
        RuntimeError: The backend cannot initialize its slab or driver.
        OSError: The backing storage cannot be opened.
    """
    with _owner_contexts_lock:
        # cuFile stream registration is process-wide, not per slab.
        if _owner_contexts or get_gds_context().initialized:
            raise ValueError("Only one GDS L1 slab is supported per process")
        context = GDSContext()
        context.initialize(config)
        _owner_contexts[owner] = context


def get_l1_gds_context(owner: int | None) -> "GDSContext":
    """Resolve an object's slab by owner; unowned legacy objects use the singleton.

    Args:
        owner: Identity returned by MemoryObj.get_l1_manager().

    Returns:
        The owning slab context.

    Raises:
        ValueError: A tagged object has no registered GDS owner.
    """
    if owner is None:
        return get_gds_context()
    with _owner_contexts_lock:
        if owner not in _owner_contexts:
            raise ValueError(f"Unknown GDS L1 owner: {owner}")
        return _owner_contexts[owner]


def close_l1_gds_context(owner: int) -> None:
    """Drain and close an L1's slab before unregistering its owner.

    Args:
        owner: Process-local L1 identity. Repeated closes are harmless.

    Raises:
        RuntimeError: Device synchronization fails; the context remains registered.
    """
    with _owner_contexts_lock:
        entry = _owner_contexts.get(owner)
        if entry is not None:
            entry.close()
            del _owner_contexts[owner]


def allocate_gds_staging_buffer(nbytes: int, device: torch.device) -> torch.Tensor:
    """Allocate rank workspace, using ordinary memory for bounded-window backends.

    Args:
        nbytes: Requested byte capacity.
        device: Explicit accelerator device.
    Returns:
        A flat uint8 tensor; release it after deregistration.
    Raises:
        ValueError: The active backend cannot support this capacity.
        OSError: Native staging preparation fails.
    """
    with _owner_contexts_lock:
        contexts = [get_gds_context(), *_owner_contexts.values()]
    for context in contexts:
        if context.initialized:
            if context.backend.uses_windowed_transfers is True:
                context.backend.validate_foreground_device(device)
                return torch.empty(nbytes, dtype=torch.uint8, device=device)
            return context.allocate_staging_buffer(nbytes, device)
    return torch.empty(nbytes, dtype=torch.uint8, device=device)


def release_gds_staging_buffer(buffer: torch.Tensor) -> None:
    """Release backend-owned staging after every logical slice is unregistered.

    Args:
        buffer: Tensor returned by allocate_gds_staging_buffer.
    Raises:
        OSError: Native release failed; the context retains its allocation.
    """
    with _owner_contexts_lock:
        contexts = [get_gds_context(), *_owner_contexts.values()]
    for context in contexts:
        context.release_staging_buffer(buffer)


def register_gds_gpu_buffer(buffer: torch.Tensor) -> None:
    """Register rank staging unless the backend uses separately leased DMA windows.

    Args:
        buffer: Contiguous, aligned staging buffer, after L1 initialization.
    """
    with _owner_contexts_lock:
        contexts = [get_gds_context(), *_owner_contexts.values()]
    for context in contexts:
        if context.initialized and context.backend.uses_windowed_transfers is True:
            continue
        context.register_gpu_buffer(buffer)


def allocate_gds_read_workspace(
    nbytes: int, device: torch.device
) -> torch.Tensor | None:
    """Register a direct read workspace on the current stream when eligible."""
    with _owner_contexts_lock:
        contexts = [get_gds_context(), *_owner_contexts.values()]
    for context in contexts:
        if context.initialized:
            return context.allocate_direct_read_workspace(nbytes, device)
    return None


def gds_requires_registered_read_workspace() -> bool:
    """Return whether the process's configured GDS slab requires direct restores."""
    with _owner_contexts_lock:
        return any(
            context.initialized and context.backend.requires_registered_read_workspace
            for context in (get_gds_context(), *_owner_contexts.values())
        )


def allocate_shared_gds_read_workspace(
    device: torch.device, *, minimum_bytes: int = 0
) -> torch.Tensor | None:
    """Allocate one rank's configured native-read workspace on its current stream.

    Args:
        device: Accelerator device that owns the workspace.
        minimum_bytes: Largest aligned object when the workspace is required.
    Returns:
        The qualified workspace, or None when disabled or ineligible.
    Raises:
        OSError: Native allocation or registration fails.
        ValueError: A required workspace cannot fit an object or qualify the rank GPU.
    """
    with _owner_contexts_lock:
        contexts = [get_gds_context(), *_owner_contexts.values()]
    for context in contexts:
        if context.initialized:
            capacity = context.backend.read_workspace_bytes
            required = context.backend.requires_registered_read_workspace
            if required and capacity < minimum_bytes:
                raise ValueError(
                    f"Strict GDS read workspace on {device} has {capacity} bytes, "
                    f"but the largest aligned object requires {minimum_bytes} bytes"
                )
            workspace = (
                context.allocate_direct_read_workspace(capacity, device)
                if capacity
                else None
            )
            if required and workspace is None:
                raise ValueError(
                    f"Strict GDS read workspace on {device} could not be registered"
                )
            return workspace
    return None


def release_gds_read_workspace(workspace: torch.Tensor) -> None:
    """Release an eligible read workspace after its rank stream drains."""
    with _owner_contexts_lock:
        contexts = [get_gds_context(), *_owner_contexts.values()]
    for context in contexts:
        context.release_direct_read_workspace(workspace)


def deregister_gds_gpu_buffer(buffer: torch.Tensor) -> None:
    """Drain registered rank staging; bounded-window workspaces need no unpin.

    Args:
        buffer: Buffer previously passed to register_gds_gpu_buffer.
    """
    with _owner_contexts_lock:
        contexts = [get_gds_context(), *_owner_contexts.values()]
    for context in contexts:
        if context.initialized and context.backend.uses_windowed_transfers is True:
            continue
        context.deregister_gpu_buffer(buffer)


class SlabDirection(enum.Enum):
    """Direction of a GDS slab transfer. GPUDirect DMAs run straight between GPU
    memory and slab storage (no host buffer), so directions are storage I/O
    (READ/WRITE), not host<->device (H2D/D2H)."""

    READ = enum.auto()  # slab storage -> GPU buffer
    WRITE = enum.auto()  # GPU buffer -> slab storage


@dataclass(frozen=True)
class GDSCompletion:
    """Own native arguments and expected byte extents until stream completion."""

    submissions: tuple[tuple[Submission, int], ...]

    def validate(self) -> None:
        """Validate every completed region without synchronizing the device.

        The caller must first observe terminal completion of the issuing stream.

        Raises:
            OSError: A backend reported a negative result or short transfer.
            GDSUncertainCompletionError: The backend cannot prove DMA has drained.
        """
        for submission, expected in self.submissions:
            actual = submission.bytes_done
            if actual != expected:
                raise OSError(
                    f"GDS transfer at offset {submission.file_offset.value} "
                    f"completed {actual} bytes; expected {expected}"
                )


@dataclass
class _StreamSubmissions:
    """Per-stream GDS submissions, kept alive until their DMA has run.

    Submissions accumulate in ``uncommitted``, move to ``inflight`` behind a
    GPU event on the stream, and drop once it completes. Per-stream because an
    event only orders work on its own stream.
    """

    uncommitted: list[Submission] = field(default_factory=list)
    inflight: list[tuple[platform_stream.CompletionEvent, list[Submission]]] = field(
        default_factory=list
    )
    ops_since_checkpoint: int = 0


@dataclass(frozen=True)
class _ReadWindow:
    """A rank's registered staging buffer and stream on the controller GPU."""

    buffer: torch.Tensor
    stream: object


@dataclass(frozen=True)
class _PrefetchTarget:
    """One object and its logical or padded direct read destination."""

    file_offset: int
    extent: int
    workspace: torch.Tensor
    direct: torch.Tensor | None


class GDSContext:
    """Per-process GDS context owning the slab file and its DMA path.

    A context stays inert until :meth:`initialize` opens the slab and registers
    its GDS handle. While off, ``register_gpu_buffer`` is a no-op.
    """

    #: Whether :meth:`initialize` has completed (GDS L1 is active).
    initialized: bool = False

    def __init__(self, backend: Optional[GDSBackend] = None) -> None:
        # ``initialized`` defaults to False via the class attribute; it is
        # flipped to True by ``initialize``.
        self._slab_size = 0
        self._slab_path = ""
        self._backend = backend
        self._slab_handle: Optional[GDSHandle] = None
        # Per-stream in-flight submissions (keyed by raw GPU stream), released
        # once a GPU event recorded on that stream completes. Guarded by
        # ``_submissions_lock`` (see ``_record_submission``).
        self._submissions_lock = threading.Lock()
        self._submissions: dict[int, _StreamSubmissions] = {}
        # Registry of GDS-registered GPU regions and the streams they run on
        self._registry_lock = threading.Lock()
        self._staging_allocations: dict[int, torch.Tensor] = {}
        self._buffers: list[torch.Tensor] = []
        self._base_ptrs: list[int] = []
        self._nbytes: list[int] = []
        self._registered_streams: set[int] = set()  # maintained for close()
        # Rank-local window leases retain registrations through DMA and copy.
        self._window_condition = threading.Condition()
        self._active_windows: set[tuple[SlabDirection, torch.device] | None] = set()
        self._window_closing = False
        self._read_windows: dict[torch.device, list[_ReadWindow]] = {}
        self._rank_read_workspaces: dict[int, torch.Tensor] = {}
        self._copy_only_read_workspaces: set[int] = set()
        self._controller_read_windows: dict[torch.device, tuple[int, _ReadWindow]] = {}
        self._read_executor: ThreadPoolExecutor | None = None
        self._write_windows: dict[torch.device, list[torch.Tensor]] = {}
        self._write_windows_per_rank = 1
        self._write_executor: ThreadPoolExecutor | None = None
        self._window_failed = False

    def initialize(self, config: GdsL1Config) -> None:
        """Create + clear the slab and register it with the GDS library.

        Args:
            config: GDS tier config. ``size_in_bytes`` sizes the preallocated
                slab (rounded up to 4 KiB). The backend interprets
                ``file_location`` and prepares the corresponding file or device.

        Raises:
            ValueError: If the backend rejects the environment, location, or size.
            RuntimeError: If this context already owns an initialized slab.
            Exception: Whatever the GDS library raises if GDS is unavailable.
        """
        if self.initialized:
            raise RuntimeError("GDS context is already initialized")
        self._slab_size = (config.size_in_bytes + _GDS_ALIGNMENT - 1) & ~(
            _GDS_ALIGNMENT - 1
        )
        if self._backend is None:
            self._backend = create_backend(config.backend)
        else:
            self._backend.validate_environment()
        try:
            self._backend.configure(
                config.backend_config or {}, use_direct_io=config.use_direct_io
            )
            self._slab_handle = self._backend.open_slab(
                config.file_location, self._slab_size, config.use_direct_io
            )
        except Exception:
            try:
                self._backend.close_driver()
            except Exception as cleanup_error:
                logger.warning("GDS driver cleanup failed: %s", cleanup_error)
            raise
        self._slab_path = self._slab_handle.path
        if self._backend.uses_windowed_transfers is True:
            read_windows = self._slab_handle.concurrent_read_windows
            if read_windows > 1:
                prefetch_reads = (
                    _MAX_DIRECT_PREFETCH_READS_PER_RANK
                    if (
                        (
                            self._backend.requires_registered_read_workspace
                            or self._backend.direct_read_max_bytes_in_flight
                            > _MAX_GDS_REGION
                        )
                        and self._slab_handle.supports_read_batch is not True
                    )
                    else _MAX_PREFETCH_READS_PER_RANK
                    if self._backend.read_max_bytes_in_flight
                    else read_windows
                )
                self._read_executor = ThreadPoolExecutor(
                    max_workers=_MAX_WINDOW_DEVICES * prefetch_reads,
                    thread_name_prefix="gds-read",
                )
            self._write_windows_per_rank = self._backend.concurrent_write_windows
        if self._write_windows_per_rank > 1:
            self._write_executor = ThreadPoolExecutor(
                max_workers=_MAX_WINDOW_DEVICES * self._write_windows_per_rank,
                thread_name_prefix="gds-write",
            )
        logger.info(
            "GDSContext: %s slab opened at %s (%.1f GiB)",
            self._backend.name,
            self._slab_path,
            self._slab_size / (1 << 30),
        )
        self.initialized = True

    # --- Public API ---------------------------------------------------

    @property
    def backend(self) -> GDSBackend:
        """Return this context's backend, or raise before one is configured."""
        if self._backend is None:
            raise RuntimeError("GDS context has no backend")
        return self._backend

    def write_from_host(self, destination: GDSMemoryObject, data: memoryview) -> None:
        """Complete a demotion write with exclusive slab admission."""
        with self._lease_window(None):
            assert self._slab_handle is not None
            if data.nbytes != destination.get_size() or (
                data.nbytes % _GDS_ALIGNMENT
                and not self.backend.uses_windowed_transfers
            ):
                raise ValueError(
                    "GDS host write does not match a supported object layout"
                )
            self._slab_handle.write_from_host(
                data, destination.slab_offset, destination.get_physical_size()
            )

    def allocate_staging_buffer(
        self, nbytes: int, device: torch.device, *, for_migration: bool = False
    ) -> torch.Tensor:
        """Allocate and retain backend staging until explicit release or close.

        Args:
            nbytes: Logical byte capacity.
            device: Explicit accelerator device.
            for_migration: Allow a backend to reserve space for demotion writes.
        Returns:
            Flat uint8 tensor. A demotion allocation may have less payload capacity.
        Raises:
            ValueError: Unsupported backend capacity.
            OSError: Native preparation fails.
        """
        if self._backend is None:
            return torch.empty(nbytes, dtype=torch.uint8, device=device)
        allocate = (
            self.backend.allocate_migration_staging_buffer
            if for_migration
            else self.backend.allocate_staging_buffer
        )
        buffer = allocate(nbytes, device)
        self._staging_allocations[buffer.data_ptr()] = buffer
        return buffer

    def release_staging_buffer(self, buffer: torch.Tensor) -> None:
        """Release idle staging; failed release retains ownership for retry.

        Args:
            buffer: Previously allocated staging tensor.
        Raises:
            OSError: Native release failed.
        """
        base = buffer.data_ptr()
        if base in self._staging_allocations:
            self.backend.release_staging_buffer(buffer)
            del self._staging_allocations[base]

    def allocate_direct_read_workspace(
        self, nbytes: int, device: torch.device
    ) -> torch.Tensor | None:
        """Allocate a rank workspace for native direct or degraded peer reads.

        The returned slice holds ``nbytes`` of logical data. Its registered
        backing also owns the last page's padding. A stable degraded peer
        uses qualified controller staging. An ineligible device or object
        size returns None. Native allocation failures propagate.
        """
        handle = self._slab_handle
        if handle is None or not self.backend.uses_windowed_transfers:
            return None
        extent = (nbytes + _GDS_ALIGNMENT - 1) // _GDS_ALIGNMENT * _GDS_ALIGNMENT
        if (
            not 0 < extent <= self.backend.direct_read_workspace_limit
            or handle.concurrent_read_windows <= 1
        ):
            return None
        with self._lease_window((SlabDirection.READ, device)):
            state = self._peer_read_state(device)
            if state is None and not self.backend.supports_direct_read_workspace(
                device
            ):
                return None
            if state is not None and state.degraded:
                self._get_controller_read_window(device, state.generation)
                copy_only = True
            else:
                copy_only = False
            allocation = self.allocate_staging_buffer(extent, device)
            try:
                qualified = copy_only or self._register_rank_read_workspace(
                    allocation, device
                )
            except (OSError, RuntimeError, ValueError):
                try:
                    self.release_staging_buffer(allocation)
                except OSError:
                    logger.exception("GDS workspace is still registered after rollback")
                raise
            if not qualified:
                self.release_staging_buffer(allocation)
                return None
            if copy_only:
                self._copy_only_read_workspaces.add(allocation.data_ptr())
            self._rank_read_workspaces[allocation.data_ptr()] = allocation
        logger.info(
            "GDSContext: read workspace on %s, %d bytes at %#x",
            device,
            nbytes,
            allocation.data_ptr(),
        )
        return allocation[:nbytes]

    def release_direct_read_workspace(self, workspace: torch.Tensor) -> None:
        """Drain and release an idle workspace allocated by this context."""
        base = workspace.data_ptr()
        if base in self._rank_read_workspaces:
            with self._lease_window((SlabDirection.READ, workspace.device)):
                allocation = self._rank_read_workspaces[base]
                if base in self._copy_only_read_workspaces:
                    platform_stream.synchronize_stream(
                        workspace.device,
                        platform_stream.current_stream(workspace.device),
                    )
                else:
                    self.deregister_gpu_buffer(allocation)
                self.release_staging_buffer(allocation)
                self._copy_only_read_workspaces.discard(base)
                del self._rank_read_workspaces[base]

    @property
    def supports_lookup_prefetch(self) -> bool:
        """Whether a configured rank workspace can use the native AIO batch ABI."""
        handle = self._slab_handle
        return (
            handle is not None
            and handle.supports_read_batch
            and self.backend.read_workspace_bytes > 0
            and (
                self.backend.requires_registered_read_workspace
                or self.backend.direct_read_max_bytes_in_flight > _MAX_GDS_REGION
            )
        )

    def allocate_lookup_prefetch_workspace(
        self, device: torch.device
    ) -> torch.Tensor | None:
        """Register a rank's dedicated lookup workspace on the current stream.

        Args:
            device: Device that will consume the prefetched data.
        Returns:
            A registered workspace or None when native AIO is unavailable.
        Raises:
            OSError: Allocation or registration fails.
        """
        if not self.supports_lookup_prefetch:
            return None
        return self.allocate_direct_read_workspace(
            self.backend.read_workspace_bytes, device
        )

    def register_gpu_buffer(self, buffer: torch.Tensor) -> None:
        """Register a staging buffer (and its stream) with the GDS library.

        Registered as contiguous <=16 MiB regions (the GDS buffer-registration
        cap); :meth:`transfer_async` splits transfers at these boundaries.

        Args:
            buffer: Contiguous GPU staging buffer, 4 KiB-aligned in size.
        """
        if not self.initialized:
            return
        stream = platform_stream.current_stream(buffer.device)
        raw_stream = platform_stream.stream_handle(buffer.device, stream)
        buf = buffer.view(torch.uint8)
        nbytes = buf.numel()
        with self._registry_lock:
            stream_registered = False
            registered_regions: list[torch.Tensor] = []
            try:
                stream_registered = self._register_stream_locked(raw_stream)
                for start in range(0, nbytes, _MAX_GDS_REGION):
                    region = buf[start : min(start + _MAX_GDS_REGION, nbytes)]
                    self._register_region_locked(region)
                    registered_regions.append(region)
            except BaseException:
                for region in reversed(registered_regions):
                    try:
                        self._deregister_region_locked(region)
                    except Exception:
                        logger.exception(
                            "GDSContext: failed to roll back buffer registration"
                        )
                if stream_registered:
                    try:
                        self.backend.deregister_stream(raw_stream)
                    except Exception:
                        logger.exception(
                            "GDSContext: failed to roll back stream registration"
                        )
                    self._registered_streams.discard(raw_stream)
                raise

    def deregister_gpu_buffer(self, buffer: torch.Tensor) -> None:
        """Reverse of :meth:`register_gpu_buffer`: deregister its regions + stream.

        Args:
            buffer: The buffer passed to :meth:`register_gpu_buffer`.
        """
        if not self.initialized:
            return
        stream = platform_stream.current_stream(buffer.device)
        raw_stream = platform_stream.stream_handle(buffer.device, stream)
        # No in-flight DMA on this stream may still reference the buffer.
        platform_stream.synchronize_stream(buffer.device, stream)
        buf = buffer.view(torch.uint8)
        nbytes = buf.numel()
        with self._registry_lock:
            for start in range(0, nbytes, _MAX_GDS_REGION):
                region = buf[start : min(start + _MAX_GDS_REGION, nbytes)]
                ptr = region.data_ptr()
                idx = bisect.bisect_left(self._base_ptrs, ptr)
                if idx < len(self._base_ptrs) and self._base_ptrs[idx] == ptr:
                    self._deregister_region_locked(region)
            if raw_stream in self._registered_streams:
                try:
                    self.backend.deregister_stream(raw_stream)
                except Exception as e:
                    logger.warning(
                        "GDSContext.deregister_gpu_buffer: deregister_stream: %s", e
                    )
                self._registered_streams.discard(raw_stream)
        # Stream is synced above, so its submissions' DMAs are done -- drop them.
        with self._submissions_lock:
            self._submissions.pop(raw_stream, None)

    def transfer_async(
        self,
        memory_obj: GDSMemoryObject,
        gpu_buffer: torch.Tensor,
        direction: SlabDirection,
        *,
        for_migration: bool = False,
    ) -> GDSCompletion:
        """DMA a chunk between ``gpu_buffer`` and its slab region.

        ``READ`` pulls slab -> ``gpu_buffer``; ``WRITE`` pushes the reverse.
        Split at registered-region boundaries (each GDS DMA must stay within
        one <=16 MiB region). The chosen backend's alignment contract still
        applies: uGDS requires file offsets and lengths to be multiples of the
        namespace LBA size, and GPU buffer offsets to be controller-page
        aligned. Ordinary backends remain stream-ordered without synchronization.
        Windowed backends read into eligible registered destinations or lease
        bounded staging. Strict mode requires a qualified rank workspace.
        Different producer devices can write concurrently. Each write initializes
        its stripe-aligned physical padding before submission.

        Args:
            memory_obj: The chunk; ``slab_offset`` / ``get_size()`` give the
                file offset and length.
            gpu_buffer: A registered staging slice for ordinary backends, or
                a contiguous workspace with exactly ``get_size()`` bytes for
                windowed transfers. Registered migration buffers retain their
                original direct DMA path.
            direction: :attr:`SlabDirection.READ` or ``.WRITE``.
            for_migration: Use the dedicated registered RAM-demotion write window.

        Returns:
            A receipt retaining every native region's result. The caller must
            validate it after stream completion before publishing stored data
            or reporting a successful read.

        Raises:
            ValueError: The workspace, slab extent, or alignment is invalid.
            OSError: A windowed transfer fails or completes short.
            RuntimeError: Completion is uncertain; retained windows are
                quarantined until context teardown.
        """
        if self.backend.uses_windowed_transfers is True:
            if (
                direction is SlabDirection.READ
                and self.backend.requires_registered_read_workspace
                and gpu_buffer.device != self.backend.restore_device
                and self.backend.read_max_bytes_in_flight
            ):
                return self.prefetch_reads([(memory_obj, gpu_buffer)])[0]
            if not for_migration or (
                direction is SlabDirection.READ
                and self.backend.requires_registered_read_workspace
            ):
                return self._transfer_windowed(memory_obj, gpu_buffer, direction)
            with self._window_condition:
                self._check_window_health()
        submissions: list[tuple[Submission, int]] = []
        stream = platform_stream.current_stream(gpu_buffer.device)
        raw_stream = platform_stream.stream_handle(gpu_buffer.device, stream)
        slab_op = (
            self._slab_read if direction is SlabDirection.READ else self._slab_write
        )
        nbytes = memory_obj.get_size()
        buf = gpu_buffer.view(torch.uint8)
        pos = 0
        while pos < nbytes:
            base_ptr, dev_offset, region_nbytes = self._resolve_buffer(buf[pos:])
            seg_len = min(nbytes - pos, region_nbytes - dev_offset)
            submission = slab_op(
                memory_obj.slab_offset + pos,
                seg_len,
                dev_offset,
                base_ptr,
                raw_stream,
            )
            submissions.append((submission, seg_len))
            self._record_submission(
                submission,
                gpu_buffer.device,
                stream,
                raw_stream,
            )
            pos += seg_len
        return GDSCompletion(tuple(submissions))

    def can_combine_direct_reads(self, buffers: Sequence[torch.Tensor]) -> bool:
        """Check whether each workspace can participate in a combined native batch.

        Args:
            buffers: Logical destination views with their own final-page padding.
        Returns:
            True when elevated prefetch is enabled and every view is managed.
        """
        return (
            self.backend.requires_registered_read_workspace
            or self.backend.direct_read_max_bytes_in_flight > _MAX_GDS_REGION
        ) and all(
            self._read_workspace_view(
                buffer, (buffer.nbytes + _GDS_ALIGNMENT - 1) & -_GDS_ALIGNMENT
            )
            is not None
            for buffer in buffers
        )

    def prefetch_reads(
        self, pairs: Sequence[tuple[GDSMemoryObject, torch.Tensor]]
    ) -> list[GDSCompletion]:
        """Fill one rank's object batch within the configured read byte budget.

        Args:
            pairs: Objects and distinct workspaces on this slab and one rank GPU.
                Batch prefetch must already be enabled for the slab.
        Returns:
            Terminal receipts in object order. Buffers may be read on the
            current stream after return.
        Raises:
            ValueError: A destination overlaps, an extent is invalid, or strict
                mode received an unregistered destination.
            OSError: Native read is rejected or completes short.
            GDSUncertainCompletionError: I/O or GPU copy may still be active.
        """
        if not pairs:
            return []
        if not self.backend.read_max_bytes_in_flight:
            raise ValueError("GDS read prefetch is disabled")
        device = pairs[0][1].device
        with self._lease_window((SlabDirection.READ, device)):
            targets = []
            ranges = []
            for obj, buffer in pairs:
                if buffer.device != device:
                    raise ValueError("GDS prefetch requires workspaces on the same GPU")
                extent = self._windowed_extent(obj, buffer, _GDS_ALIGNMENT)
                address = buffer.data_ptr()
                direct = self._direct_read_view(buffer, extent)
                owned = (
                    direct is not None
                    or self._read_workspace_view(buffer, extent) is not None
                )
                if not owned and self.backend.requires_registered_read_workspace:
                    raise ValueError("Strict GDS reads require a registered workspace")
                ranges.append(
                    (
                        address,
                        address + (extent if owned else buffer.nbytes),
                    )
                )
                targets.append(
                    _PrefetchTarget(
                        obj.slab_offset,
                        extent,
                        buffer.view(torch.uint8).flatten(),
                        direct,
                    )
                )
            ranges.sort()
            if any(end > following for (_, end), (following, _) in pairwise(ranges)):
                raise ValueError("GDS prefetch workspaces overlap")
            try:
                state = self._peer_read_state(device)
                if state is not None:
                    return self._prefetch_peer_reads(device, targets, state)
                return self._prefetch_windowed(device, targets)
            except RuntimeError as error:
                with self._window_condition:
                    self._window_failed = True
                    self._window_condition.notify_all()
                raise GDSUncertainCompletionError(
                    "GDS prefetch completion is uncertain"
                ) from error

    def close(self) -> None:
        """Close window admission, drain active transfers, and release GDS state."""
        with self._window_condition:
            self._window_closing = True
            self._window_condition.notify_all()
            self._window_condition.wait_for(lambda: not self._active_windows)
            self._close_drained()
            self._window_closing = False

    # --- Internal -----------------------------------------------------

    def _close_drained(self) -> None:
        """Release the slab while admission is closed and window leases are idle."""
        if self._read_executor is not None:
            self._read_executor.shutdown()
            self._read_executor = None
        if self._write_executor is not None:
            self._write_executor.shutdown()
            self._write_executor = None
        devices = {str(buffer.device): buffer.device for buffer in self._buffers}
        devices.update(
            (str(buffer.device), buffer.device)
            for buffer in self._rank_read_workspaces.values()
        )
        devices.update((str(device), device) for device in self._read_windows)
        for device in devices.values():
            platform_stream.synchronize_device(device)
        with self._submissions_lock:
            self._submissions.clear()
        # Deregister any regions/streams still live (per-instance teardown via
        # ``deregister_gpu_buffer`` normally clears these first; this is the
        # shutdown sweep for anything left).
        with self._registry_lock:
            for buf in list(self._buffers):
                self._deregister_region_locked(buf)
            for buffer in list(self._staging_allocations.values()):
                self.release_staging_buffer(buffer)
            for raw_stream in list(self._registered_streams):
                try:
                    self.backend.deregister_stream(raw_stream)
                except Exception as e:
                    logger.warning("GDSContext.close: deregister_stream: %s", e)
            self._registered_streams.clear()
        if self._slab_handle is not None:
            try:
                self._slab_handle.close()
            except Exception as e:
                logger.warning("GDSContext.close: slab handle close failed: %s", e)
            self._slab_handle = None
        if self.initialized:
            try:
                self.backend.close_driver()
            except Exception as e:
                logger.warning("GDSContext.close: driver close failed: %s", e)
        self._read_windows.clear()
        self._rank_read_workspaces.clear()
        self._copy_only_read_workspaces.clear()
        self._controller_read_windows.clear()
        self._write_windows.clear()
        self._write_windows_per_rank = 1
        self._window_failed = False
        self.initialized = False

    def _check_window_health(self) -> None:
        """Reject further I/O after uncertain completion. Hold the condition lock."""
        if self._window_failed:
            raise OSError("GDS slab is quarantined after uncertain I/O")

    @contextmanager
    def _lease_window(
        self, key: tuple[SlabDirection, torch.device] | None
    ) -> Iterator[None]:
        """Hold one rank's read or write windows, or exclusive host I/O admission."""
        with self._window_condition:
            self._window_condition.wait_for(
                lambda: (
                    self._window_closing
                    or self._window_failed
                    or (
                        not self._active_windows
                        if key is None
                        else key not in self._active_windows
                        and None not in self._active_windows
                    )
                )
            )
            self._check_window_health()
            if self._window_closing or not self.initialized:
                raise RuntimeError("GDS slab is closed or closing")
            self._active_windows.add(key)
        try:
            yield
        finally:
            with self._window_condition:
                self._active_windows.remove(key)
                self._window_condition.notify_all()

    def _transfer_windowed(
        self,
        memory_obj: GDSMemoryObject,
        gpu_buffer: torch.Tensor,
        direction: SlabDirection,
    ) -> GDSCompletion:
        """Lease bounded DMA staging until both storage and workspace copies finish.

        The rank workspace is ordinary accelerator memory. Reads complete on the
        controller before copying logical bytes on the destination stream. Writes
        copy from the rank stream and initialize full-stripe padding before IO.
        Uncertain DMA or copy completion poisons the pool until context teardown,
        retaining its registered storage. Terminal short IO remains retryable.
        """
        alignment = (
            _GDS_ALIGNMENT
            if direction is SlabDirection.READ
            else self.backend.foreground_transfer_alignment
        )
        extent = self._windowed_extent(memory_obj, gpu_buffer, alignment)
        logical = gpu_buffer.nbytes
        device = gpu_buffer.device
        with self._lease_window((direction, device)):
            if direction is SlabDirection.READ:
                direct = self._direct_read_view(gpu_buffer, extent)
                if direct is not None:
                    return self._transfer_direct_read(
                        memory_obj.slab_offset, direct, extent
                    )
                if self.backend.requires_registered_read_workspace:
                    raise ValueError("Strict GDS reads require a registered workspace")
            with self._window_condition:
                self._check_window_health()
                if direction is SlabDirection.READ:
                    read_window = self._get_read_window(device)
                    window, io_stream = read_window.buffer, read_window.stream
                else:
                    window = self._get_write_window(device)
                    io_stream = platform_stream.current_stream(window.device)
            capacity = min(window.nbytes, _MAX_GDS_REGION) // alignment * alignment
            if capacity == 0:
                raise ValueError("GDS transfer window cannot hold one aligned segment")
            raw_stream = platform_stream.stream_handle(window.device, io_stream)
            with self._registry_lock:
                self._register_stream_locked(raw_stream)
            rank_stream = platform_stream.current_stream(device)
            workspace = gpu_buffer.view(torch.uint8).reshape(-1)
            receipts: list[tuple[Submission, int]] = []
            slab_op = (
                functools.partial(self._slab_read, windowed=True)
                if direction is SlabDirection.READ
                else self._slab_write
            )
            try:
                if direction is SlabDirection.READ and extent > capacity:
                    if self._read_executor is not None:
                        return self._transfer_pipelined_read(
                            memory_obj.slab_offset,
                            workspace,
                            device,
                            rank_stream,
                            extent,
                            capacity,
                            self._read_executor,
                        )
                if (
                    direction is SlabDirection.WRITE
                    and self._write_executor is not None
                ):
                    return self._transfer_pipelined_write(
                        memory_obj.slab_offset,
                        workspace,
                        device,
                        rank_stream,
                        extent,
                        capacity,
                        self._write_executor,
                    )
                for offset in range(0, extent, capacity):
                    with self._window_condition:
                        self._check_window_health()
                    size = min(capacity, extent - offset)
                    payload = max(0, min(size, logical - offset))
                    if direction is SlabDirection.WRITE:
                        with platform_stream.stream_context(window.device, io_stream):
                            window[:payload].copy_(
                                workspace[offset : offset + payload], non_blocking=True
                            )
                            if payload < size:
                                window[payload:size].zero_()
                    with platform_stream.stream_context(window.device, io_stream):
                        submission = slab_op(
                            memory_obj.slab_offset + offset,
                            size,
                            0,
                            window.data_ptr(),
                            raw_stream,
                        )
                    # Keep each native receipt in the context too: an exception
                    # must not release pointer-backed arguments before DMA drains.
                    self._record_submission(
                        submission, window.device, io_stream, raw_stream
                    )
                    receipts.append((submission, size))
                    platform_stream.synchronize_stream(window.device, io_stream)
                    GDSCompletion(((submission, size),)).validate()
                    if direction is SlabDirection.READ:
                        with (
                            platform_stream.stream_context(window.device, io_stream),
                            platform_stream.stream_context(device, rank_stream),
                        ):
                            workspace[offset : offset + payload].copy_(
                                window[:payload], non_blocking=True
                            )
                        platform_stream.synchronize_stream(device, rank_stream)
                return GDSCompletion(tuple(receipts))
            except RuntimeError as error:
                with self._window_condition:
                    self._window_failed = True
                    self._window_condition.notify_all()
                raise GDSUncertainCompletionError(
                    "GDS windowed transfer completion is uncertain"
                ) from error

    def _windowed_extent(
        self, obj: GDSMemoryObject, buffer: torch.Tensor, alignment: int
    ) -> int:
        """Check the workspace and round the native transfer to slab alignment."""
        logical = obj.get_size()
        if not buffer.is_contiguous() or buffer.nbytes != logical:
            raise ValueError("GDS object requires a contiguous logical-byte workspace")
        extent = (logical + alignment - 1) // alignment * alignment
        # XFS extent qualification accounts for logical to physical stripe phase.
        if obj.get_physical_size() < extent or obj.slab_offset % _GDS_ALIGNMENT:
            raise ValueError("GDS object extent does not satisfy transfer alignment")
        return extent

    def _direct_read_view(
        self, buffer: torch.Tensor, extent: int
    ) -> torch.Tensor | None:
        """Resolve a logical object view and its tail padding inside one pin."""
        if buffer.untyped_storage().data_ptr() in self._copy_only_read_workspaces:
            return None
        return self._read_workspace_view(buffer, extent)

    def _read_workspace_view(
        self, buffer: torch.Tensor, extent: int
    ) -> torch.Tensor | None:
        """Resolve an aligned view inside an owned native read workspace."""
        base = buffer.untyped_storage().data_ptr()
        allocation = self._rank_read_workspaces.get(base)
        if allocation is None:
            return None
        offset = buffer.data_ptr() - base
        if offset % _GDS_ALIGNMENT or offset + extent > allocation.nbytes:
            return None
        return allocation[offset : offset + extent]

    def _peer_read_state(self, device: torch.device) -> PeerReadState | None:
        """Read live routing only for strict restores on a peer GPU."""
        if (
            self.backend.requires_registered_read_workspace
            and device != self.backend.restore_device
        ):
            assert self._slab_handle is not None
            return self._slab_handle.peer_read_state()
        return None

    def _register_rank_read_workspace(
        self, buffer: torch.Tensor, device: torch.device
    ) -> bool:
        """Register the rank workspace and attach it if it is on a peer GPU."""
        self.register_gpu_buffer(buffer)
        if device == self.backend.restore_device:
            return True
        assert self._slab_handle is not None
        qualified = False
        try:
            qualified = self._slab_handle.prepare_peer_read_workspace(buffer)
            return qualified
        finally:
            if not qualified:
                self.deregister_gpu_buffer(buffer)

    def _get_controller_read_window(
        self, peer: torch.device, generation: int
    ) -> _ReadWindow:
        """Lease controller staging for this peer under its existing rank lock."""
        controller = self.backend.restore_device
        assert controller is not None and self._slab_handle is not None
        current = self._controller_read_windows.get(peer)
        if current is not None:
            previous, window = current
            if previous == generation:
                return window
            with platform_stream.stream_context(controller, window.stream):
                self.deregister_gpu_buffer(window.buffer)
                self.release_staging_buffer(window.buffer)
            del self._controller_read_windows[peer]

        stream = torch_dev.Stream(device=controller)
        with platform_stream.stream_context(controller, stream):
            buffer = self.allocate_staging_buffer(
                self.backend.read_workspace_bytes, controller
            )
            try:
                self.register_gpu_buffer(buffer)
                self._slab_handle.prepare_read_staging(buffer, peer)
            except (OSError, RuntimeError, ValueError):
                self.deregister_gpu_buffer(buffer)
                self.release_staging_buffer(buffer)
                raise
        window = _ReadWindow(buffer, stream)
        self._controller_read_windows[peer] = generation, window
        logger.info(
            "GDSContext: registered %d bytes of degraded read staging on %s for %s "
            "at DG generation %d",
            buffer.nbytes,
            controller,
            peer,
            generation,
        )
        return window

    def _prefetch_peer_reads(
        self,
        peer: torch.device,
        targets: Sequence[_PrefetchTarget],
        state: PeerReadState,
    ) -> list[GDSCompletion]:
        """Accept a direct attempt or retry it after a stable degraded transition."""
        if state.degraded:
            return self._prefetch_controller_staged(peer, targets, state)

        direct_targets = []
        for target in targets:
            if target.direct is None:
                base = target.workspace.untyped_storage().data_ptr()
                allocation = self._rank_read_workspaces[base]
                if base in self._copy_only_read_workspaces:
                    if not self._register_rank_read_workspace(allocation, peer):
                        raise OSError(errno.EOPNOTSUPP, "Graid peer DMA attach failed")
                    self._copy_only_read_workspaces.remove(base)
                direct = self._direct_read_view(target.workspace, target.extent)
                assert direct is not None
                target = replace(target, direct=direct)
            direct_targets.append(target)

        try:
            receipts = self._prefetch_windowed(peer, direct_targets)
        except OSError:
            # Native OSError is terminal. Uncertain DMA raises separately
            # and must keep the original workspace out of the retry.
            current = self._peer_read_state(peer)
            if current is not None and current.degraded and current != state:
                return self._prefetch_controller_staged(peer, targets, current)
            raise
        current = self._peer_read_state(peer)
        if current == state:
            return receipts
        if current is not None and current.degraded:
            return self._prefetch_controller_staged(peer, targets, current)
        raise OSError(errno.ESTALE, "Graid peer read generation changed")

    def _prefetch_controller_staged(
        self,
        peer: torch.device,
        targets: Sequence[_PrefetchTarget],
        state: PeerReadState,
    ) -> list[GDSCompletion]:
        """Read into leased controller staging, then copy validated logical bytes."""
        controller = self.backend.restore_device
        handle = self._slab_handle
        assert controller is not None and handle is not None
        window = self._get_controller_read_window(peer, state.generation)
        capacity = window.buffer.nbytes
        if any(target.extent > capacity for target in targets):
            raise ValueError("Graid controller staging cannot hold one aligned object")
        stream = platform_stream.current_stream(peer)
        raw_stream = platform_stream.stream_handle(peer, stream)
        platform_stream.synchronize_stream(peer, stream)
        receipts = []
        pending = iter(targets)
        target = next(pending, None)
        while target is not None:
            offset = 0
            staged = []
            destinations = []
            while target is not None and offset + target.extent <= capacity:
                region = window.buffer[offset : offset + target.extent]
                staged.append(replace(target, workspace=region, direct=region))
                destinations.append(target.workspace)
                offset += target.extent
                target = next(pending, None)
            with platform_stream.stream_context(controller, window.stream):
                batch = self._prefetch_windowed(controller, staged)
            if self._peer_read_state(peer) != state:
                raise OSError(errno.ESTALE, "Graid staged read generation changed")
            for item, destination in zip(staged, destinations, strict=True):
                handle.copy_read_staging(
                    item.workspace[: destination.nbytes], destination, raw_stream
                )
            platform_stream.synchronize_stream(peer, stream)
            receipts.extend(batch)
        return receipts

    def _prefetch_windowed(
        self, device: torch.device, targets: Sequence[_PrefetchTarget]
    ) -> list[GDSCompletion]:
        """Refill the rank budget as reads and any staging copies complete."""
        assert self._slab_handle is not None and self._read_executor is not None
        budget = min(self.backend.read_max_bytes_in_flight, _MAX_GDS_REGION)
        max_pending = _MAX_PREFETCH_READS_PER_RANK
        direct_budget = self.backend.direct_read_max_bytes_in_flight
        if self.backend.requires_registered_read_workspace or (
            direct_budget > budget
            and all(target.direct is not None for target in targets)
        ):
            budget = direct_budget
            max_pending = _MAX_DIRECT_PREFETCH_READS_PER_RANK
        capacity = _MAX_GDS_REGION // self._slab_handle.concurrent_read_windows
        stream = platform_stream.current_stream(device)
        raw_stream = platform_stream.stream_handle(device, stream)
        # Scatter from a previous batch must finish before we overwrite any slot.
        platform_stream.synchronize_stream(device, stream)
        if any(target.direct is not None for target in targets):
            with self._registry_lock:
                self._register_stream_locked(raw_stream)
        if (
            max_pending == _MAX_DIRECT_PREFETCH_READS_PER_RANK
            and self._slab_handle.supports_read_batch is True
        ):
            return self._prefetch_direct_batches(targets, budget, capacity, raw_stream)
        remaining = deque(
            (idx, 0) for idx, target in enumerate(targets) if target.extent
        )
        receipts: list[list[tuple[int, Submission, int]]] = [[] for _ in targets]
        pending: dict[
            Future[Submission], tuple[int, int, int, tuple[int, _ReadWindow] | None]
        ] = {}
        free_slots = list(reversed(range(_MAX_PREFETCH_READS_PER_RANK)))
        available = budget
        try:
            while remaining or pending:
                while remaining and available and len(pending) < max_pending:
                    idx, offset = remaining[0]
                    target = targets[idx]
                    size = min(capacity, target.extent - offset, budget)
                    direct_address = None
                    if target.direct is not None:
                        base, buffer_offset, region_size = self._resolve_buffer(
                            target.direct[offset:]
                        )
                        direct_address = base, buffer_offset
                        size = min(size, region_size - buffer_offset)
                    # Wait for the planned segment to fit so small completions
                    # do not fragment the remaining I/O into smaller requests.
                    if size > available:
                        break
                    staged = None
                    with self._window_condition:
                        self._check_window_health()
                        if direct_address is None:
                            slot = free_slots.pop()
                            window = self._get_read_window(device, slot)
                            staged = slot, window
                    file_offset = target.file_offset + offset
                    if staged is None:
                        assert direct_address is not None
                        base, buffer_offset = direct_address
                        future = self._read_executor.submit(
                            self._read_validated_segment,
                            file_offset,
                            size,
                            buffer_offset,
                            base,
                            raw_stream,
                        )
                    else:
                        future = self._read_executor.submit(
                            self._read_pipelined_segment, staged[1], file_offset, size
                        )
                    pending[future] = idx, offset, size, staged
                    available -= size
                    remaining.popleft()
                    if offset + size < target.extent:
                        remaining.append((idx, offset + size))

                completed, _ = wait(pending, return_when=FIRST_COMPLETED)
                finished = [(future, future.result()) for future in completed]
                copied = False
                for future, submission in finished:
                    idx, offset, size, staged = pending[future]
                    receipts[idx].append((offset, submission, size))
                    if staged is not None:
                        _, window = staged
                        workspace = targets[idx].workspace
                        payload = min(size, workspace.numel() - offset)
                        with (
                            platform_stream.stream_context(
                                window.buffer.device, window.stream
                            ),
                            platform_stream.stream_context(device, stream),
                        ):
                            workspace[offset : offset + payload].copy_(
                                window.buffer[:payload], non_blocking=True
                            )
                        copied = True
                if copied:
                    platform_stream.synchronize_stream(device, stream)
                for future, _ in finished:
                    _, _, size, staged = pending.pop(future)
                    available += size
                    if staged is not None:
                        free_slots.append(staged[0])
        finally:
            wait(pending)
            # An uncertain sibling takes precedence over a terminal error.
            for future in pending:
                if isinstance(error := future.exception(), RuntimeError):
                    raise error
        return [
            GDSCompletion(
                tuple(
                    (submission, size)
                    for _, submission, size in sorted(
                        segments, key=lambda entry: entry[0]
                    )
                )
            )
            for segments in receipts
        ]

    def _prefetch_direct_batches(
        self,
        targets: Sequence[_PrefetchTarget],
        budget: int,
        segment_capacity: int,
        raw_stream: int,
    ) -> list[GDSCompletion]:
        """Drain bounded batches in native AIO using the registered destinations."""
        assert self._slab_handle is not None
        remaining = deque(
            (idx, 0) for idx, target in enumerate(targets) if target.extent
        )
        receipts: list[list[tuple[int, Submission, int]]] = [[] for _ in targets]
        while remaining:
            segments: list[ReadSegment] = []
            locations: list[tuple[int, int]] = []
            available = budget
            while remaining and len(segments) < _MAX_DIRECT_PREFETCH_READS_PER_RANK:
                idx, offset = remaining[0]
                target = targets[idx]
                assert target.direct is not None
                base, buf_offset, region_size = self._resolve_buffer(
                    target.direct[offset:]
                )
                size = min(
                    segment_capacity,
                    target.extent - offset,
                    region_size - buf_offset,
                    budget,
                )
                if size > available:
                    break
                segments.append(
                    ReadSegment(base, size, target.file_offset + offset, buf_offset)
                )
                locations.append((idx, offset))
                available -= size
                remaining.popleft()
                if offset + size < target.extent:
                    remaining.append((idx, offset + size))

            with self._window_condition:
                self._check_window_health()
            completed = self._slab_handle.read_batch(segments, raw_stream)
            # Any uncertain sibling must poison the workspace even if a
            # different sibling already returned a terminal error.
            for submission in completed:
                _ = submission.bytes_done
            for (idx, offset), submission, segment in zip(
                locations, completed, segments, strict=True
            ):
                GDSCompletion(((submission, segment.size),)).validate()
                receipts[idx].append((offset, submission, segment.size))
        return [
            GDSCompletion(
                tuple((submission, size) for _, submission, size in sorted(segments))
            )
            for segments in receipts
        ]

    def _transfer_direct_read(
        self, file_offset: int, workspace: torch.Tensor, extent: int
    ) -> GDSCompletion:
        """Fill disjoint workspace ranges concurrently within the rank's DMA budget."""
        assert self._slab_handle is not None and self._read_executor is not None
        device = workspace.device
        stream = platform_stream.current_stream(device)
        raw_stream = platform_stream.stream_handle(device, stream)
        capacity = _MAX_GDS_REGION // self._slab_handle.concurrent_read_windows
        receipts: list[tuple[Submission, int]] = []

        def read_segment(
            offset: int, size: int, base: int, buffer_offset: int
        ) -> tuple[Submission, int]:
            submission = self._read_validated_segment(
                file_offset + offset,
                size,
                buffer_offset,
                base,
                raw_stream,
            )
            return submission, size

        try:
            # This slot may still be the source of a previous batch's scatter.
            platform_stream.synchronize_stream(device, stream)
            with self._registry_lock:
                self._register_stream_locked(raw_stream)
            for start in range(0, extent, _MAX_GDS_REGION):
                end = min(start + _MAX_GDS_REGION, extent)
                futures: list[Future[tuple[Submission, int]]] = []
                try:
                    offset = start
                    while offset < end:
                        base, buffer_offset, region_size = self._resolve_buffer(
                            workspace[offset:]
                        )
                        size = min(capacity, end - offset, region_size - buffer_offset)
                        futures.append(
                            self._read_executor.submit(
                                read_segment, offset, size, base, buffer_offset
                            )
                        )
                        offset += size
                    receipts.extend(future.result() for future in futures)
                finally:
                    wait(futures)
                    # Uncertain completion keeps the allocation quarantined,
                    # even if an earlier read reported a terminal short I/O.
                    for future in futures:
                        if isinstance(error := future.exception(), RuntimeError):
                            raise error
        except RuntimeError as error:
            with self._window_condition:
                self._window_failed = True
                self._window_condition.notify_all()
            raise GDSUncertainCompletionError(
                "GDS direct read completion is uncertain"
            ) from error
        return GDSCompletion(tuple(receipts))

    def _transfer_pipelined_read(
        self,
        file_offset: int,
        workspace: torch.Tensor,
        device: torch.device,
        stream: object,
        extent: int,
        capacity: int,
        executor: ThreadPoolExecutor,
    ) -> GDSCompletion:
        """Keep reads in flight while validated windows copy into the rank workspace."""
        assert self._slab_handle is not None
        count = min(
            self._slab_handle.concurrent_read_windows,
            (extent + capacity - 1) // capacity,
        )
        with self._window_condition:
            self._check_window_health()
            windows = [self._get_read_window(device, i) for i in range(count)]
        offsets = iter(range(0, extent, capacity))
        pending: deque[tuple[_ReadWindow, int, Future[Submission]]] = deque()
        receipts: list[tuple[Submission, int]] = []

        def submit(window: _ReadWindow, offset: int) -> None:
            with self._window_condition:
                self._check_window_health()
            size = min(capacity, extent - offset)
            future = executor.submit(
                self._read_pipelined_segment, window, file_offset + offset, size
            )
            pending.append((window, offset, future))

        try:
            for window, offset in zip(windows, offsets, strict=False):
                submit(window, offset)
            while pending:
                window, offset, future = pending.popleft()
                receipt = future.result()
                size = min(capacity, extent - offset)
                payload = min(size, workspace.numel() - offset)
                with (
                    platform_stream.stream_context(window.buffer.device, window.stream),
                    platform_stream.stream_context(device, stream),
                ):
                    workspace[offset : offset + payload].copy_(
                        window.buffer[:payload], non_blocking=True
                    )
                platform_stream.synchronize_stream(device, stream)
                receipts.append((receipt, size))
                next_offset = next(offsets, None)
                if next_offset is not None:
                    submit(window, next_offset)
        finally:
            outstanding = [future for _, _, future in pending]
            wait(outstanding)
            # A sibling's uncertain DMA takes precedence over a terminal error.
            for future in outstanding:
                if isinstance(error := future.exception(), RuntimeError):
                    raise error
        return GDSCompletion(tuple(receipts))

    def _read_pipelined_segment(
        self, window: _ReadWindow, offset: int, size: int
    ) -> Submission:
        """Read on an independent stream and validate the terminal receipt."""
        device = window.buffer.device
        raw_stream = platform_stream.stream_handle(device, window.stream)
        with platform_stream.stream_context(device, window.stream):
            return self._read_validated_segment(
                offset, size, 0, window.buffer.data_ptr(), raw_stream
            )

    def _read_validated_segment(
        self, offset: int, size: int, buffer_offset: int, base: int, raw_stream: int
    ) -> Submission:
        """Issue one native read and validate its terminal receipt on the worker."""
        submission = self._slab_read(
            offset, size, buffer_offset, base, raw_stream, windowed=True
        )
        GDSCompletion(((submission, size),)).validate()
        return submission

    def _transfer_pipelined_write(
        self,
        file_offset: int,
        source: torch.Tensor,
        device: torch.device,
        stream: object,
        extent: int,
        capacity: int,
        executor: ThreadPoolExecutor,
    ) -> GDSCompletion:
        """Stage one batch at a time and keep its windows leased through drain."""
        count = min(self._write_windows_per_rank, (extent + capacity - 1) // capacity)
        with self._window_condition:
            self._check_window_health()
            windows = [self._get_write_window(device, i) for i in range(count)]
        raw_stream = platform_stream.stream_handle(device, stream)
        receipts: list[tuple[Submission, int]] = []
        batch_size = count * capacity
        for start in range(0, extent, batch_size):
            with self._window_condition:
                self._check_window_health()
            segments = list(
                zip(
                    windows,
                    range(start, min(start + batch_size, extent), capacity),
                    strict=False,
                )
            )
            for window, offset in segments:
                size = min(capacity, extent - offset)
                payload = source[offset : offset + size]
                window[: payload.numel()].copy_(payload, non_blocking=True)
                window[payload.numel() : size].zero_()
            # A submission rejected before native stream work must still leave
            # both the ordinary rank workspace and all staging copies drained.
            platform_stream.synchronize_stream(device, stream)
            futures: list[Future[tuple[Submission, int]]] = []
            try:
                for window, offset in segments:
                    futures.append(
                        executor.submit(
                            self._write_pipelined_segment,
                            window,
                            raw_stream,
                            file_offset + offset,
                            min(capacity, extent - offset),
                        )
                    )
            finally:
                wait(futures)
            failure: OSError | ValueError | None = None
            for future in futures:
                try:
                    receipts.append(future.result())
                except (OSError, ValueError) as error:
                    # Inspect other results before returning a retryable error.
                    # An uncertain completion quarantines the whole slab.
                    failure = error
            if failure is not None:
                raise failure
        return GDSCompletion(tuple(receipts))

    def _write_pipelined_segment(
        self,
        window: torch.Tensor,
        raw_stream: int,
        offset: int,
        size: int,
    ) -> tuple[Submission, int]:
        """Run caller-thread native I/O and validate its terminal receipt."""
        submission = self._slab_write(offset, size, 0, window.data_ptr(), raw_stream)
        GDSCompletion(((submission, size),)).validate()
        return submission, size

    def _get_read_window(self, device: torch.device, index: int = 0) -> _ReadWindow:
        """Return a rank's controller window while holding its lease and lock."""
        if (
            device not in self._read_windows
            and len(self._read_windows) == _MAX_WINDOW_DEVICES
        ):
            raise ValueError("Windowed GDS supports at most eight restore devices")
        windows = self._read_windows.setdefault(device, [])
        if index < len(windows):
            return windows[index]
        restore_device = self.backend.restore_device
        if restore_device is None:
            raise ValueError("Windowed GDS backend requires a restore device")
        assert self._slab_handle is not None
        # Partition one DMA region across the backend's parallel reads.
        capacity = _MAX_GDS_REGION // self._slab_handle.concurrent_read_windows
        capacity -= capacity % _GDS_ALIGNMENT
        stream = torch_dev.Stream(device=restore_device)
        buffer = self.allocate_staging_buffer(capacity, restore_device)
        window = _ReadWindow(buffer, stream)
        windows.append(window)
        try:
            with platform_stream.stream_context(restore_device, stream):
                self.register_gpu_buffer(buffer)
        except (OSError, RuntimeError, ValueError):
            self._window_failed = True
            raise
        return window

    def _get_write_window(self, device: torch.device, index: int = 0) -> torch.Tensor:
        """Return a producer window while holding its rank lease and lock."""
        if (
            device not in self._write_windows
            and len(self._write_windows) == _MAX_WINDOW_DEVICES
        ):
            raise ValueError("Windowed GDS supports at most eight producer devices")
        producer_windows = self._write_windows.setdefault(device, [])
        if index < len(producer_windows):
            return producer_windows[index]
        allocation, windows = self.backend.allocate_foreground_staging_group(
            _MAX_GDS_REGION,
            device,
            self._write_windows_per_rank - len(producer_windows),
        )
        self._staging_allocations[allocation.data_ptr()] = allocation
        try:
            for window in windows:
                self.register_gpu_buffer(window)
        except (OSError, RuntimeError, ValueError):
            self._window_failed = True
            raise
        producer_windows.extend(windows)
        return producer_windows[index]

    def _register_stream_locked(self, raw_stream: int) -> bool:
        """Register a stream once and report whether this call registered it."""
        if raw_stream in self._registered_streams:
            return False
        self.backend.register_stream(raw_stream)
        self._registered_streams.add(raw_stream)
        return True

    def _register_region_locked(self, buffer: torch.Tensor) -> None:
        """GDS-register one <=16 MiB region (caller holds the lock)."""
        nbytes = buffer.numel() * buffer.element_size()
        base = buffer.data_ptr()
        self.backend.register_buffer(buffer)
        idx = bisect.bisect_left(self._base_ptrs, base)
        self._buffers.insert(idx, buffer)
        self._base_ptrs.insert(idx, base)
        self._nbytes.insert(idx, nbytes)
        logger.info(
            "GDSContext: registered %d bytes at 0x%x via GDS (total registrations: %d)",
            nbytes,
            base,
            len(self._buffers),
        )

    def _deregister_region_locked(self, buffer: torch.Tensor) -> None:
        """Deregister one region with the GDS library (caller holds the lock).

        Args:
            buffer: A staging-buffer slot previously registered.
        """
        base = buffer.data_ptr()
        idx = bisect.bisect_left(self._base_ptrs, base)
        if idx >= len(self._base_ptrs) or self._base_ptrs[idx] != base:
            raise ValueError(
                f"GDS buffer at 0x{base:x} is not registered by this context"
            )
        self.backend.deregister_buffer(self._buffers[idx])
        del self._buffers[idx]
        del self._base_ptrs[idx]
        del self._nbytes[idx]

    def _resolve_buffer(self, gpu_buffer: torch.Tensor) -> tuple[int, int, int]:
        """Locate the registered region ``gpu_buffer`` starts in.

        Returns ``(base_ptr, dev_offset, region_nbytes)``; ``region_nbytes -
        dev_offset`` is the room left in the region, which :meth:`transfer_async`
        uses to cut DMAs at region boundaries. Callers always pass a pointer
        inside a registered region.
        """
        ptr = gpu_buffer.data_ptr()
        # Held briefly so a concurrent deregister can't mutate the parallel
        # lists mid-lookup.
        with self._registry_lock:
            idx = bisect.bisect_right(self._base_ptrs, ptr) - 1
            if idx < 0:
                raise ValueError(f"GDS buffer at 0x{ptr:x} is not registered")
            base = self._base_ptrs[idx]
            nbytes = self._nbytes[idx]
        offset = ptr - base
        if offset >= nbytes:
            raise ValueError(f"GDS buffer at 0x{ptr:x} is not registered")
        return base, offset, nbytes

    def _slab_read(
        self,
        slab_offset: int,
        size: int,
        dev_offset: int,
        buf_base: int,
        stream_handle: int,
        *,
        windowed: bool = False,
    ) -> Submission:
        """Submit one GDS read against the slab handle, ordered on its stream."""
        if self._slab_handle is None:
            raise RuntimeError("GDSContext._slab_read: slab handle not open")
        read = (
            self._slab_handle.read_window if windowed else self._slab_handle.read_async
        )
        return read(buf_base, size, slab_offset, dev_offset, stream_handle)

    def _slab_write(
        self,
        slab_offset: int,
        size: int,
        dev_offset: int,
        buf_base: int,
        stream_handle: int,
    ) -> Submission:
        """Submit one async GDS write against the slab handle (stream-ordered)."""
        if self._slab_handle is None:
            raise RuntimeError("GDSContext._slab_write: slab handle not open")
        return self._slab_handle.write_async(
            buf_base, size, slab_offset, dev_offset, stream_handle
        )

    def _record_submission(
        self,
        sub: "Submission",
        device: object,
        stream: object,
        raw_stream: int,
    ) -> None:
        """Track an in-flight submission so its ctypes storage outlives the DMA.

        Accumulated per stream; every ``_SUBMISSION_CHECKPOINT_EVERY`` ops a
        platform completion event is recorded and completed batches are released.
        """
        with self._submissions_lock:
            st = self._submissions.get(raw_stream)
            if st is None:
                st = self._submissions[raw_stream] = _StreamSubmissions()
            st.uncommitted.append(sub)
            st.ops_since_checkpoint += 1
            if st.ops_since_checkpoint >= _SUBMISSION_CHECKPOINT_EVERY:
                self._checkpoint_submissions_locked(st, device, stream)

    def _checkpoint_submissions_locked(
        self, st: _StreamSubmissions, device: object, stream: object
    ) -> None:
        """Close ``st``'s current batch behind a platform event on ``stream`` and
        drop earlier batches whose event has completed. Hold
        ``self._submissions_lock``.
        """
        if st.uncommitted:
            event = platform_stream.record_completion_event(device, stream)
            st.inflight.append((event, st.uncommitted))
            st.uncommitted = []
        st.ops_since_checkpoint = 0
        st.inflight = [
            (event, subs) for (event, subs) in st.inflight if not event.is_complete()
        ]


@functools.cache
def get_gds_context() -> GDSContext:
    """Return the process-global :class:`GDSContext` singleton (created empty on
    first access). Consult :attr:`GDSContext.initialized` to tell whether GDS L1
    is active."""
    return GDSContext()


def initialize_gds_context(config: Optional[GdsL1Config]) -> GDSContext:
    """Set up the process-global :class:`GDSContext` (once, at startup).

    ``config=None`` leaves it uninitialized (GDS L1 disabled); otherwise the
    slab is created and registered. Returns the singleton.
    """
    context = get_gds_context()
    if config is not None:
        with _owner_contexts_lock:
            if _owner_contexts:
                raise ValueError("Only one GDS L1 slab is supported per process")
            context.initialize(config)
    return context
