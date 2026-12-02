# SPDX-License-Identifier: Apache-2.0
"""Explicit Graid AE XFS direct-I/O backend using libgraid_gds ABI version 1."""

# Standard
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from typing import cast
import ctypes
import ctypes.util
import errno
import fcntl
import mmap
import os
import stat
import struct

# Third Party
import torch

# First Party
from lmcache.logging import init_logger
from lmcache.v1.gpu_connector.gds_backends._driver import SharedDriver
from lmcache.v1.gpu_connector.gds_backends.base import (
    GDSBackend,
    GDSHandle,
    GDSUncertainCompletionError,
    Submission,
)

logger = init_logger(__name__)

_PAGE = 4096
_MAX_WINDOW_PAYLOAD = 1 << 20
_MAX_STAGING_PAYLOAD = 16 << 20
_MAX_STAGING_WITH_PARITY = 30 << 20
_PEER_WRITE = 16
_PRODUCER_ONLY = 512
_PRODUCER_UNCERTAIN = -(1 << 63)
_FIEMAP = 0xC020660B
_FIEMAP_HEADER = struct.Struct("=QQIIII")
_FIEMAP_EXTENT = struct.Struct("=5Q4I")
_FIEMAP_LAST = 1
_FIEMAP_UNWRITTEN = 0x800
_PARITY_MODES = {
    "raid5": ("graid_gds_write_parity_async", 32, 16 << 20),
    "raid6": ("graid_gds_write_pq_async", 128, 14 << 20),
}


@dataclass(frozen=True)
class _ParitySidecar:
    submit: Callable[..., int]
    offset: int
    capacity: int
    generation: int | None = None


class _NativeGeometry(ctypes.Structure):
    _fields_ = [
        ("generation", ctypes.c_uint64),
        ("controller_id", ctypes.c_uint32),
        ("drive_group_id", ctypes.c_uint32),
        ("raid_level", ctypes.c_uint32),
        ("data_columns", ctypes.c_uint32),
        ("parity_columns", ctypes.c_uint32),
        ("strip_bytes", ctypes.c_uint32),
        ("io_alignment", ctypes.c_uint32),
        ("capabilities", ctypes.c_uint32),
        ("controller_pci_bus_id", ctypes.c_char * 16),
    ]

    @property
    def stripe_bytes(self) -> int:
        return self.data_columns * self.strip_bytes


def _stripe_ranges(fd: int, size: int, stripe: int) -> tuple[tuple[int, int], ...]:
    """Plan exclusive full-stripe ranges from stable preallocated XFS extents."""
    count = 128
    cursor = 0
    ranges = []
    while cursor < size:
        buf = bytearray(_FIEMAP_HEADER.size + count * _FIEMAP_EXTENT.size)
        _FIEMAP_HEADER.pack_into(buf, 0, cursor, size - cursor, 1, 0, count, 0)
        fcntl.ioctl(fd, _FIEMAP, buf)
        _, _, _, mapped, _, _ = _FIEMAP_HEADER.unpack_from(buf)
        if not 0 < mapped <= count:
            break
        for i in range(mapped):
            logical, physical, length, _, _, flags, _, _, _ = (
                _FIEMAP_EXTENT.unpack_from(
                    buf, _FIEMAP_HEADER.size + i * _FIEMAP_EXTENT.size
                )
            )
            if length == 0 or logical < cursor:
                raise ValueError("Graid slab returned an invalid or overlapping extent")
            cursor = logical + length
            if (
                flags & ~(_FIEMAP_LAST | _FIEMAP_UNWRITTEN) == 0
                and physical > 0
                and not any(value % _PAGE for value in (logical, physical, length))
            ):
                start = logical + (-physical) % stripe
                span = (min(cursor, size) - start) // stripe * stripe
                if span > 0:
                    ranges.append((start, span))
            if flags & _FIEMAP_LAST:
                cursor = size
                break
    if not ranges:
        raise ValueError("Graid slab has no complete stripes in eligible XFS extents")
    return tuple(ranges)


class _ProducerParitySubmission(Submission):
    __slots__ = ()

    @property
    def bytes_done(self) -> int:
        """Return completed bytes, or raise if the descriptor may still own DMA."""
        result = super().bytes_done
        if result < 0:
            # ABI 1 returns a negative errno for both I/O and descriptor drain
            # failures. Only a successful result proves that the lease drained.
            raise GDSUncertainCompletionError(
                f"Graid producer parity completion {result} cannot prove lease drain"
            )
        return result


class _StrictProducerParitySubmission(Submission):
    __slots__ = ()

    @property
    def bytes_done(self) -> int:
        """Distinguish a terminal I/O error from uncertain lease retirement."""
        result = super().bytes_done
        if result == _PRODUCER_UNCERTAIN:
            raise GDSUncertainCompletionError("Graid producer DMA lease did not drain")
        return result


def _check(result: int, operation: str) -> None:
    """Raise OSError for a native negative errno returned by operation."""
    if result != 0:
        raise OSError(-result, f"{operation}: {os.strerror(-result)}")


def _declare_signatures(lib: ctypes.CDLL) -> None:
    """Declare ABI-1 native signatures; reject missing symbols at startup."""
    lib.graid_gds_abi_version.argtypes = []
    lib.graid_gds_abi_version.restype = ctypes.c_uint32
    lib.graid_gds_capabilities.argtypes = []
    lib.graid_gds_capabilities.restype = ctypes.c_uint32
    lib.graid_gds_validate_fd.argtypes = [ctypes.c_int]
    lib.graid_gds_validate_fd.restype = ctypes.c_int
    lib.graid_gds_driver_open.argtypes = []
    lib.graid_gds_driver_open.restype = ctypes.c_int
    lib.graid_gds_driver_close.argtypes = []
    lib.graid_gds_driver_close.restype = ctypes.c_int
    lib.graid_gds_allocate_buffer.argtypes = [
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.graid_gds_allocate_buffer.restype = ctypes.c_int
    lib.graid_gds_release_buffer.argtypes = [ctypes.c_void_p]
    lib.graid_gds_release_buffer.restype = ctypes.c_int
    lib.graid_gds_register_buffer.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.graid_gds_register_buffer.restype = ctypes.c_int
    lib.graid_gds_unregister_buffer.argtypes = [ctypes.c_void_p]
    lib.graid_gds_unregister_buffer.restype = ctypes.c_int
    lib.graid_gds_register_stream.argtypes = [ctypes.c_void_p]
    lib.graid_gds_register_stream.restype = ctypes.c_int
    lib.graid_gds_unregister_stream.argtypes = [ctypes.c_void_p]
    lib.graid_gds_unregister_stream.restype = ctypes.c_int
    io_args = (
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_void_p,
    )
    lib.graid_gds_read_async.argtypes = io_args
    lib.graid_gds_read_async.restype = ctypes.c_int
    lib.graid_gds_write_async.argtypes = io_args
    lib.graid_gds_write_async.restype = ctypes.c_int


class Backend(GDSBackend):
    """Register CUDA regions for stream-ordered Graid filesystem I/O.

    Startup requires native ABI 1 and both qualified read/write capabilities.
    The actual directory and slab descriptors must pass native XFS/Graid checks
    before any existing slab contents are modified. Selection is explicit.
    """

    name = "graid"
    requires_read_validation = True
    _driver = SharedDriver()

    def __init__(self) -> None:
        self._lib: ctypes.CDLL | None = None
        # Retain tensor views until the native allocation can be released.
        self._staging_allocations: dict[int, torch.Tensor] = {}
        self._parity_mode = "off"
        self._parity_submit: Callable[..., int] | None = None
        self._parity_sidecars: dict[int, _ParitySidecar] = {}
        self._producer_only = False
        self._parallel_producer_writes = False
        self._foreground_allocations: dict[int, tuple[int, ...]] = {}
        self._geometry: _NativeGeometry | None = None
        self._foreground_submit: Callable[..., int] | None = None
        self._restore_device: torch.device | None = None
        self._allocation_ranges: tuple[tuple[int, int], ...] | None = None

    def validate_environment(self) -> None:
        """Raise ValueError unless PyTorch is a CUDA build without ROCm."""
        if torch.version.cuda is None or torch.version.hip is not None:
            raise ValueError("graid requires a CUDA PyTorch build without ROCm")

    def library(self) -> ctypes.CDLL:
        """Return the lazily loaded ABI-1 native library with read/write support.

        Raises:
            OSError: The library is unavailable.
            RuntimeError: ABI or qualified I/O capabilities are incompatible.
        """
        if self._lib is None:
            path = ctypes.util.find_library("graid_gds")
            if path:
                lib = ctypes.CDLL(path)
            else:
                try:
                    lib = ctypes.CDLL("libgraid_gds.so.1")
                except OSError:
                    # Development builds can still use the unversioned name.
                    lib = ctypes.CDLL("libgraid_gds.so")
            try:
                _declare_signatures(lib)
            except AttributeError as exc:
                raise RuntimeError("libgraid_gds.so is missing ABI 1 symbols") from exc
            if lib.graid_gds_abi_version() != 1:
                raise RuntimeError("libgraid_gds.so requires ABI version 1")
            if lib.graid_gds_capabilities() & 3 != 3:
                raise RuntimeError(
                    "graid requires qualified native read and write capabilities"
                )
            self._lib = lib
        return self._lib

    def allocate_staging_buffer(
        self, nbytes: int, device: torch.device
    ) -> torch.Tensor:
        """Allocate shareable CUDA VMM and expose exactly nbytes logical bytes.

        Args:
            nbytes: Positive capacity, rounded to 2 MiB for native preparation.
            device: CUDA device that owns the staging allocation.
        Returns:
            Contiguous torch view of a retained, BAR-aligned VMM allocation.
        Raises:
            ValueError: Capacity plus 2 MiB padding exceeds the 32 MiB pin limit.
            OSError: Native pin preparation fails.
        """
        return self._allocate_window(nbytes, device)

    def release_staging_buffer(self, buffer: torch.Tensor) -> None:
        """Release the prepared window after unregistering all logical slices.

        Args:
            buffer: Logical tensor returned by allocate_staging_buffer.
        Raises:
            OSError: Native release failed; the tensor view remains retained.
        """
        base = buffer.data_ptr()
        if base not in self._staging_allocations:
            return
        _check(
            self.library().graid_gds_release_buffer(ctypes.c_void_p(base)),
            "release staging buffer",
        )
        del self._staging_allocations[base]
        for window_base in self._foreground_allocations.pop(base, (base,)):
            self._parity_sidecars.pop(window_base, None)

    @property
    def uses_windowed_transfers(self) -> bool:
        """Use bounded controller and producer windows for the strict policy."""
        return self._producer_only

    @property
    def restore_device(self) -> torch.device | None:
        """Return the CUDA device resolved from the slab's live controller."""
        return self._restore_device

    @property
    def foreground_transfer_alignment(self) -> int:
        """Return the negotiated RAID data-stripe size in bytes."""
        return self._geometry.stripe_bytes if self._geometry is not None else _PAGE

    @property
    def allocation_ranges(self) -> tuple[tuple[int, int], ...] | None:
        """Return logical slab ranges with full-stripe physical placement."""
        return self._allocation_ranges

    def configure_foreground_write_policy(
        self, policy: str, *, write_windows_per_rank: int = 1
    ) -> None:
        """Select strict and caller-thread producer writes before opening the slab."""
        if policy not in ("default", "producer_only"):
            raise ValueError(f"Unsupported Graid foreground write policy {policy}")
        self._producer_only = policy == "producer_only"
        self._parallel_producer_writes = (
            self._producer_only and write_windows_per_rank > 1
        )

    def validate_foreground_device(self, device: torch.device) -> None:
        """Check that the rank can restore via the controller and produce locally."""
        controller = self._restore_device
        if controller is None or device.type != "cuda" or device.index is None:
            raise ValueError("Graid foreground transfers require explicit CUDA devices")
        if device == controller:
            return
        geometry = self._geometry
        assert geometry is not None
        if (
            not geometry.capabilities & _PEER_WRITE
            or not torch.cuda.can_device_access_peer(device, controller)
            or not torch.cuda.can_device_access_peer(controller, device)
        ):
            raise ValueError(
                f"Graid CUDA device {device} has no qualified local peer path"
            )

    def allocate_foreground_staging_buffer(
        self, nbytes: int, device: torch.device
    ) -> torch.Tensor:
        """Allocate a producer-local GPU window with stripe-sized P or P/Q space."""
        allocation, _ = self.allocate_foreground_staging_group(nbytes, device, 1)
        return allocation

    def allocate_foreground_staging_group(
        self, nbytes: int, device: torch.device, count: int
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        """Pack disjoint data and parity slots into one native pin and broker lease."""
        geometry = self._geometry
        submit = self._foreground_submit
        if geometry is None or submit is None:
            raise RuntimeError("Graid producer-only geometry is unavailable")
        stripe = geometry.stripe_bytes
        # Keep a userspace pwrite within the qualified kernel queue size, with
        # up to 256 stripes addressable in the command's parity sidecar.
        stripes = min(nbytes, _MAX_WINDOW_PAYLOAD) // stripe
        data_bytes = stripes * stripe
        parity_bytes = stripes * geometry.parity_columns * geometry.strip_bytes
        if not stripes or count < 1:
            raise ValueError("Graid producer staging needs at least one full stripe")
        count = min(
            count,
            _MAX_STAGING_PAYLOAD // data_bytes,
            _MAX_STAGING_WITH_PARITY // (data_bytes + parity_bytes),
        )
        parity_base = count * data_bytes
        allocation = self._allocate_window(parity_base, device, count * parity_bytes)
        windows = tuple(
            allocation[start : start + data_bytes]
            for start in range(0, parity_base, data_bytes)
        )
        for index, window in enumerate(windows):
            self._parity_sidecars[window.data_ptr()] = _ParitySidecar(
                submit,
                parity_base + index * parity_bytes,
                parity_bytes,
                geometry.generation,
            )
        self._foreground_allocations[allocation.data_ptr()] = tuple(
            window.data_ptr() for window in windows
        )
        return allocation, windows

    def configure_migration_write_mode(self, mode: str) -> None:
        """Select and validate the native ABI for the demotion-only write mode.

        Args:
            mode: ``raid5`` for P, ``raid6`` for P/Q, or ``off``.
        Raises:
            RuntimeError: The selected optional ABI or capability is missing.
        """
        if mode == "off":
            self._parity_mode = mode
            self._parity_submit = None
            return
        if mode not in _PARITY_MODES:
            raise ValueError(f"Unsupported Graid migration write mode {mode}")
        symbol, capability, _ = _PARITY_MODES[mode]
        library = self.library()
        submit = getattr(library, symbol, None)
        required = _PEER_WRITE | capability
        if submit is None or library.graid_gds_capabilities() & required != required:
            raise RuntimeError(
                f"Graid {mode} producer parity ABI or capability missing"
            )
        submit.argtypes = [
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_void_p,
        ]
        submit.restype = ctypes.c_int
        self._parity_mode = mode
        self._parity_submit = submit
        logger.info("Graid MP demotion requested producer parity mode %s", mode)

    def allocate_migration_staging_buffer(
        self, nbytes: int, device: torch.device
    ) -> torch.Tensor:
        """Return the writable data view of a demotion-only GPU window.

        Args:
            nbytes: Maximum logical data capacity.
            device: CUDA device that owns the window.
        Returns:
            A byte tensor sized for the selected mode's data. An optional
            sidecar is retained by the adapter in the same prepared window.
        Raises:
            OSError: Native allocation failed.
        """
        submit = self._parity_submit
        if submit is None:
            return self.allocate_staging_buffer(nbytes, device)
        _, _, max_data = _PARITY_MODES[self._parity_mode]
        data_bytes = min(nbytes, max_data) // _PAGE * _PAGE
        parity_bytes = (
            ((data_bytes // _PAGE + 1) // 2) * _PAGE
            if self._parity_mode == "raid5"
            else data_bytes
        )
        buffer = self._allocate_window(data_bytes, device, parity_bytes)
        self._parity_sidecars[buffer.data_ptr()] = _ParitySidecar(
            submit, data_bytes, parity_bytes
        )
        return buffer

    def open_slab(self, location: str, size: int, direct_io: bool) -> "AsyncHandle":
        """Validate opened directory/slab descriptors before truncating the slab.

        Args:
            location: Existing XFS directory backed by a supported Graid VD.
            size: Positive, 4 KiB-aligned slab capacity in bytes.
            direct_io: Must be True; Graid requires O_DIRECT.

        Returns:
            Owning, stream-ordered slab handle.

        Raises:
            ValueError: Direct I/O, size, or runtime requirements are unmet.
            OSError: Backing-device validation, opening, or allocation fails.
            RuntimeError: The native ABI/capabilities are incompatible.
        """
        self.validate_environment()
        if not direct_io:
            raise ValueError("graid requires O_DIRECT (use_direct_io=True)")
        if size <= 0 or size % 4096:
            raise ValueError("graid slab size must be positive and 4096-byte aligned")
        lib = self.library()
        self._ensure_driver_open()
        with ExitStack() as directory_cleanup:
            directory = os.open(location, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
            directory_cleanup.callback(os.close, directory)
            _check(lib.graid_gds_validate_fd(directory), "validate directory backing")
            with ExitStack() as slab_cleanup:
                fd = os.open(
                    "lmcache_gds_slab.bin",
                    os.O_CREAT | os.O_RDWR | os.O_DIRECT | os.O_NOFOLLOW | os.O_CLOEXEC,
                    0o600,
                    dir_fd=directory,
                )
                slab_cleanup.callback(os.close, fd)
                slab_stat = os.fstat(fd)
                if (
                    not stat.S_ISREG(slab_stat.st_mode)
                    or slab_stat.st_dev != os.fstat(directory).st_dev
                ):
                    raise ValueError(
                        "graid slab must be a file on the validated device"
                    )
                _check(lib.graid_gds_validate_fd(fd), "validate slab backing")
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if self._producer_only:
                    self._negotiate_foreground(fd)
                os.ftruncate(fd, 0)
                os.posix_fallocate(fd, 0, size)
                if self._producer_only:
                    self._allocation_ranges = _stripe_ranges(
                        fd, size, self.foreground_transfer_alignment
                    )
                handle = AsyncHandle(
                    lib,
                    fd,
                    os.path.join(location, "lmcache_gds_slab.bin"),
                    self._parity_sidecars,
                )
                slab_cleanup.pop_all()
                return handle

    def register_buffer(self, buf: torch.Tensor) -> None:
        """Register a contiguous CUDA tensor; raise ValueError for CPU/layout errors."""
        self.validate_environment()
        if not buf.is_cuda or not buf.is_contiguous():
            raise ValueError("graid requires a contiguous CUDA buffer")
        self._ensure_driver_open()
        _check(
            self.library().graid_gds_register_buffer(
                ctypes.c_void_p(buf.data_ptr()), buf.numel() * buf.element_size()
            ),
            "register buffer",
        )

    def deregister_buffer(self, buf: torch.Tensor) -> None:
        """Release the tensor's native mapping after I/O completes; raise OSError."""
        _check(
            self.library().graid_gds_unregister_buffer(ctypes.c_void_p(buf.data_ptr())),
            "unregister buffer",
        )

    def register_stream(self, raw_stream: int) -> None:
        """Register a caller-owned CUDA stream; raise OSError on native failure."""
        self._ensure_driver_open()
        _check(
            self.library().graid_gds_register_stream(ctypes.c_void_p(raw_stream)),
            "register stream",
        )

    def deregister_stream(self, raw_stream: int) -> None:
        """Release a completed stream registration; raise OSError on native failure."""
        _check(
            self.library().graid_gds_unregister_stream(ctypes.c_void_p(raw_stream)),
            "unregister stream",
        )

    def _negotiate_foreground(self, fd: int) -> None:
        library = self.library()
        query = getattr(library, "graid_gds_query_geometry", None)
        submit_name = (
            "graid_gds_write_producer_sync"
            if self._parallel_producer_writes
            else "graid_gds_write_producer_async"
        )
        submit = getattr(library, submit_name, None)
        if submit is None and self._parallel_producer_writes:
            raise RuntimeError(
                "Graid concurrent producer writes require an updated libgraid_gds "
                "or one write window per rank"
            )
        if query is None or submit is None:
            raise RuntimeError(
                "Graid producer-only native geometry or write ABI missing"
            )
        query.argtypes = [ctypes.c_int, ctypes.POINTER(_NativeGeometry)]
        query.restype = ctypes.c_int
        geometry = _NativeGeometry()
        _check(query(fd, ctypes.byref(geometry)), "query producer-only geometry")
        if (
            not geometry.capabilities & _PRODUCER_ONLY
            or not geometry.generation
            or (geometry.raid_level, geometry.parity_columns) not in ((5, 1), (6, 2))
            or not 2 <= geometry.data_columns <= 32 - geometry.parity_columns
            or geometry.strip_bytes != _PAGE
            or not geometry.io_alignment
            or _PAGE % geometry.io_alignment
        ):
            raise RuntimeError("Graid slab does not support producer-only RAID5/6")

        # Third Party
        import cupy

        # CUDA may print an eight-digit domain while Linux prints four.
        controller_bdf = geometry.controller_pci_bus_id.decode().lower().lstrip("0")
        devices = [
            idx
            for idx in range(torch.cuda.device_count())
            if cupy.cuda.Device(idx).pci_bus_id.lower().lstrip("0") == controller_bdf
        ]
        if len(devices) != 1:
            raise RuntimeError(
                "Graid producer-only requires its controller CUDA device"
            )
        submit.argtypes = [
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_void_p,
        ]
        submit.restype = ctypes.c_int
        self._geometry = geometry
        self._foreground_submit = submit
        self._restore_device = torch.device("cuda", devices[0])

    def _allocate_window(
        self, nbytes: int, device: torch.device, sidecar_bytes: int = 0
    ) -> torch.Tensor:
        self.validate_environment()
        window = 2 << 20
        usable = ((nbytes + sidecar_bytes + window - 1) // window) * window
        if nbytes <= 0 or usable + window > 32 << 20:
            raise ValueError("graid staging plus padding must fit the 32 MiB pin limit")

        # Third Party
        import cupy

        self._ensure_driver_open()
        lib = self.library()
        with torch.cuda.device(device), ExitStack() as cleanup:
            index = (
                device.index
                if device.index is not None
                else torch.cuda.current_device()
            )
            with cupy.cuda.Device(index):
                # The demotion thread may have a stream but no current context.
                cupy.cuda.runtime.free(0)
                selected = ctypes.c_void_p()
                _check(
                    lib.graid_gds_allocate_buffer(usable, ctypes.byref(selected)),
                    "allocate shareable staging buffer",
                )
                cleanup.callback(lib.graid_gds_release_buffer, selected)
                selected_base = cast(int, selected.value)
                memory = cupy.cuda.UnownedMemory(selected_base, nbytes, owner=self)
                pointer = cupy.cuda.MemoryPointer(memory, 0)
                allocation = cupy.ndarray(nbytes, dtype=cupy.uint8, memptr=pointer)
                tensor = torch.from_dlpack(allocation)
            self._staging_allocations[selected_base] = tensor
            cleanup.pop_all()
            return tensor

    def _open_driver(self) -> None:
        _check(self.library().graid_gds_driver_open(), "open driver")

    def _close_driver(self) -> None:
        _check(self.library().graid_gds_driver_close(), "close driver")


class AsyncHandle(GDSHandle):
    """Own a validated O_DIRECT slab descriptor until all I/O completes."""

    def __init__(
        self,
        library: ctypes.CDLL,
        fd: int,
        path: str,
        parity_sidecars: dict[int, _ParitySidecar],
    ) -> None:
        super().__init__(path)
        self._lib = library
        self._fd = fd
        self._parity_sidecars = parity_sidecars

    @property
    def fd(self) -> int:
        """Return the owned descriptor, or -1 after close."""
        return self._fd

    def read_async(
        self,
        buf_base: int,
        size: int,
        file_offset: int,
        buf_offset: int,
        raw_stream: int,
    ) -> Submission:
        """Enqueue aligned slab-to-GPU I/O; expose terminal bytes or negative errno."""
        return self._submit("read", buf_base, size, file_offset, buf_offset, raw_stream)

    def write_async(
        self,
        buf_base: int,
        size: int,
        file_offset: int,
        buf_offset: int,
        raw_stream: int,
    ) -> Submission:
        """Enqueue aligned GPU-to-slab I/O after CUDA producer completion."""
        return self._submit(
            "write", buf_base, size, file_offset, buf_offset, raw_stream
        )

    def write_from_host(self, data: memoryview, offset: int, extent: int) -> None:
        """Write aligned RAM directly, using aligned scratch only for the tail."""
        if (
            not 0 < data.nbytes <= extent
            or min(offset, extent) < 0
            or (offset | extent) % _PAGE
            or ctypes.addressof(ctypes.c_char.from_buffer(data)) % _PAGE
        ):
            raise ValueError("Graid host writes require aligned RAM and slab ranges")
        aligned = data.nbytes // _PAGE * _PAGE
        tail_bytes = extent - aligned
        with ExitStack() as buffers:
            parts: list[memoryview | mmap.mmap] = []
            if aligned:
                parts.append(buffers.enter_context(data[:aligned]))
            if tail_bytes:
                tail = buffers.enter_context(mmap.mmap(-1, tail_bytes))
                residual = data.nbytes - aligned
                tail[:residual] = data[aligned:]
                parts.append(tail)
            if os.pwritev(self.fd, parts, offset) != extent:
                raise OSError(errno.EIO, "Graid host write was short")

    def close(self) -> None:
        """Close the slab once; caller must first finish all submitted I/O."""
        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1

    def _submit(
        self,
        operation: str,
        buf_base: int,
        size: int,
        file_offset: int,
        buf_offset: int,
        raw_stream: int,
    ) -> Submission:
        if (
            size <= 0
            or min(file_offset, buf_offset) < 0
            or any(value % 4096 for value in (buf_base, size, file_offset, buf_offset))
        ):
            raise ValueError("graid I/O requires positive size and 4096-byte alignment")
        submission_type = Submission
        submit: Callable[..., int] = (
            self._lib.graid_gds_read_async
            if operation == "read"
            else self._lib.graid_gds_write_async
        )
        parity_args: tuple[int, ...] = ()
        strict = False
        if operation == "write" and (sidecar := self._parity_sidecars.get(buf_base)):
            submission_type = _ProducerParitySubmission
            submit = sidecar.submit
            parity_args = (sidecar.offset, sidecar.capacity)
            if sidecar.generation is not None:
                parity_args += (sidecar.generation,)
                submission_type = _StrictProducerParitySubmission
                strict = True
            logger.debug("Graid producer parity requested for %d bytes", size)
        sub = submission_type(size, file_offset, buf_offset)
        result = submit(
            self.fd,
            ctypes.c_void_p(buf_base),
            size,
            file_offset,
            buf_offset,
            *parity_args,
            ctypes.byref(sub.result),
            ctypes.c_void_p(raw_stream),
        )
        if strict and result == -errno.EIO:
            raise GDSUncertainCompletionError("Graid failed to prove CUDA work drained")
        _check(result, f"graid {operation}")
        return sub
