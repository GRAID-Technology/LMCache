# SPDX-License-Identifier: Apache-2.0
"""Explicit Graid AE XFS direct-I/O backend using libgraid_gds ABI version 1."""

# Standard
from collections.abc import Callable, Sequence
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
    PeerReadState,
    ReadSegment,
    Submission,
)

logger = init_logger(__name__)

_PAGE = 4096
_MAX_WINDOW_PAYLOAD = 1 << 20
_MAX_STAGING_PAYLOAD = 16 << 20
_MAX_STAGING_WITH_PARITY = 30 << 20
_DEFAULT_READ_WORKSPACE_BYTES = 160 << 20
_PIN_LIMIT = 1 << 30
_BAR_ALIGNMENT = 2 << 20
_DEFAULT_WRITE_WINDOWS = 32
_MAX_WRITE_WINDOWS = 128
_PEER_WRITE = 16
_PEER_READ = 1024
_STABLE_DEGRADED = 4096
_PRODUCER_ONLY = 512
_LEASE_UNCERTAIN = -(1 << 63)
_FIEMAP = 0xC020660B
_FIEMAP_HEADER = struct.Struct("=QQIIII")
_FIEMAP_EXTENT = struct.Struct("=5Q4I")
_FIEMAP_LAST = 1
_FIEMAP_UNWRITTEN = 0x800


@dataclass(frozen=True)
class _ParitySidecar:
    submit: Callable[..., int]
    offset: int
    capacity: int
    generation: int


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


class _GraidLeaseSubmission(Submission):
    __slots__ = ()

    @property
    def bytes_done(self) -> int:
        """Distinguish a terminal I/O error from uncertain lease retirement."""
        result = super().bytes_done
        if result == _LEASE_UNCERTAIN:
            raise GDSUncertainCompletionError("Graid DMA lease did not drain")
        return result


def _check(result: int, operation: str) -> None:
    """Raise OSError for a native negative errno returned by operation."""
    if result != 0:
        raise OSError(-result, f"{operation}: {os.strerror(-result)}")


class _NativeReadSegment(ctypes.Structure):
    _fields_ = (
        ("base", ctypes.c_void_p),
        ("size", ctypes.c_size_t),
        ("file_offset", ctypes.c_int64),
        ("buffer_offset", ctypes.c_int64),
    )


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
    read_sync = getattr(lib, "graid_gds_read_sync", None)
    if read_sync is not None:
        read_sync.argtypes = io_args
        read_sync.restype = ctypes.c_int
    read_batch = getattr(lib, "graid_gds_read_batch_sync", None)
    if read_batch is not None:
        read_batch.argtypes = (
            ctypes.c_int,
            ctypes.POINTER(_NativeReadSegment),
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int64),
        )
        read_batch.restype = ctypes.c_int
    prepare_peer_read = getattr(lib, "graid_gds_prepare_peer_read", None)
    if prepare_peer_read is not None:
        prepare_peer_read.argtypes = (ctypes.c_int, ctypes.c_void_p)
        prepare_peer_read.restype = ctypes.c_int
    prepare_read_staging = getattr(lib, "graid_gds_prepare_read_staging", None)
    if prepare_read_staging is not None:
        prepare_read_staging.argtypes = (ctypes.c_int, ctypes.c_void_p, ctypes.c_int)
        prepare_read_staging.restype = ctypes.c_int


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
        self._parity_sidecars: dict[int, _ParitySidecar] = {}
        self._concurrent_write_windows = _DEFAULT_WRITE_WINDOWS
        self._read_workspace_bytes = _DEFAULT_READ_WORKSPACE_BYTES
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
            ValueError: Capacity plus 2 MiB padding exceeds the 1 GiB pin limit.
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
        for window_base in self._foreground_allocations.pop(base, ()):
            self._parity_sidecars.pop(window_base, None)

    @property
    def uses_windowed_transfers(self) -> bool:
        """Use producer write windows and registered rank read workspaces."""
        return True

    @property
    def restore_device(self) -> torch.device | None:
        """Return the CUDA device resolved from the slab's live controller."""
        return self._restore_device

    @property
    def direct_read_workspace_limit(self) -> int:
        """Return the maximum direct read allocation for each workspace."""
        return self.read_workspace_bytes

    @property
    def read_workspace_bytes(self) -> int:
        """Return the configured shared read workspace capacity per rank."""
        return self._read_workspace_bytes

    @property
    def requires_registered_read_workspace(self) -> bool:
        """Require a registered rank workspace for every slab restore."""
        return True

    @property
    def direct_read_max_bytes_in_flight(self) -> int:
        """Bound direct reads by the rank workspace capacity."""
        return self.read_workspace_bytes

    @property
    def read_max_bytes_in_flight(self) -> int:
        """Return the per-rank read budget derived from workspace capacity."""
        return self.read_workspace_bytes

    def supports_direct_read_workspace(self, device: torch.device) -> bool:
        """Offer peer workspace qualification only on the advertised native path."""
        if device == self._restore_device:
            return True
        return (
            device.type == "cuda"
            and device.index is not None
            and self._geometry is not None
            and bool(self._geometry.capabilities & _PEER_READ)
            and getattr(self.library(), "graid_gds_prepare_peer_read", None) is not None
        )

    @property
    def foreground_transfer_alignment(self) -> int:
        """Return the negotiated RAID data-stripe size in bytes."""
        return self._geometry.stripe_bytes if self._geometry is not None else _PAGE

    @property
    def allocation_ranges(self) -> tuple[tuple[int, int], ...] | None:
        """Return logical slab ranges with full-stripe physical placement."""
        return self._allocation_ranges

    @classmethod
    def validate_config(
        cls, options: dict[str, object], *, use_direct_io: bool
    ) -> None:
        """Validate producer window count and registered read workspace size.

        Args:
            options: Optional write window count and read workspace byte size.
            use_direct_io: Whether the slab uses direct I/O.
        Raises:
            ValueError: The options are unknown, out of range, or incompatible.
        """
        unknown = options.keys() - {"write_windows_per_rank", "read_workspace_bytes"}
        if unknown:
            raise ValueError(f"Graid backend_config has unknown options: {unknown}")
        if not use_direct_io:
            raise ValueError("Graid requires O_DIRECT")
        windows = options.get("write_windows_per_rank", _DEFAULT_WRITE_WINDOWS)
        if type(windows) is not int or not 1 <= windows <= _MAX_WRITE_WINDOWS:
            raise ValueError(
                f"Graid write_windows_per_rank must be an integer from 1 to "
                f"{_MAX_WRITE_WINDOWS}"
            )
        workspace = options.get("read_workspace_bytes", _DEFAULT_READ_WORKSPACE_BYTES)
        if (
            type(workspace) is not int
            or not 0 < workspace <= _PIN_LIMIT - _BAR_ALIGNMENT
            or workspace % _PAGE
        ):
            raise ValueError(
                "Graid read_workspace_bytes must be positive, 4 KiB-aligned "
                "and at most 1022 MiB"
            )

    def configure(self, options: dict[str, object], *, use_direct_io: bool) -> None:
        """Apply the validated Graid settings before opening the slab.

        Args:
            options: Optional write window count and read workspace byte size.
            use_direct_io: Whether the slab uses direct I/O.
        Raises:
            ValueError: The options are invalid for Graid.
        """
        self.validate_config(options, use_direct_io=use_direct_io)
        self._concurrent_write_windows = cast(
            int, options.get("write_windows_per_rank", _DEFAULT_WRITE_WINDOWS)
        )
        self._read_workspace_bytes = cast(
            int, options.get("read_workspace_bytes", _DEFAULT_READ_WORKSPACE_BYTES)
        )

    @property
    def concurrent_write_windows(self) -> int:
        """Return the configured producer write window count."""
        return self._concurrent_write_windows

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
        read_sync = getattr(lib, "graid_gds_read_sync", None)
        if read_sync is None:
            raise RuntimeError("Graid direct reads require graid_gds_read_sync")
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
                self._negotiate_foreground(fd)
                os.ftruncate(fd, 0)
                os.posix_fallocate(fd, 0, size)
                self._allocation_ranges = _stripe_ranges(
                    fd, size, self.foreground_transfer_alignment
                )
                handle = AsyncHandle(
                    lib,
                    fd,
                    os.path.join(location, "lmcache_gds_slab.bin"),
                    self._parity_sidecars,
                    read_sync,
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
            if self._concurrent_write_windows > 1
            else "graid_gds_write_producer_async"
        )
        submit = getattr(library, submit_name, None)
        if submit is None and self._concurrent_write_windows > 1:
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
        usable = (
            (nbytes + sidecar_bytes + _BAR_ALIGNMENT - 1) // _BAR_ALIGNMENT
        ) * _BAR_ALIGNMENT
        if nbytes <= 0 or usable + _BAR_ALIGNMENT > _PIN_LIMIT:
            raise ValueError("graid staging plus padding must fit the 1 GiB pin limit")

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
        read_sync: Callable[..., int],
    ) -> None:
        super().__init__(path)
        self._lib = library
        self._fd = fd
        self._parity_sidecars = parity_sidecars
        self._read_sync = read_sync
        self._read_batch = getattr(library, "graid_gds_read_batch_sync", None)

    @property
    def fd(self) -> int:
        """Return the owned descriptor, or -1 after close."""
        return self._fd

    @property
    def concurrent_read_windows(self) -> int:
        """Use the two-segment layout for synchronous direct reads."""
        return 2

    @property
    def supports_read_batch(self) -> bool:
        """Return whether the library exports the direct AIO batch operation."""
        return self._read_batch is not None

    def read_batch(
        self, segments: Sequence[ReadSegment], raw_stream: int
    ) -> list[Submission]:
        """Wait for native AIO and preserve each terminal result in input order."""
        if self._read_batch is None:
            raise NotImplementedError
        native = (_NativeReadSegment * len(segments))(
            *(
                _NativeReadSegment(
                    segment.buf_base,
                    segment.size,
                    segment.file_offset,
                    segment.buf_offset,
                )
                for segment in segments
            )
        )
        results = (ctypes.c_int64 * len(segments))()
        receipts: list[Submission] = [
            _GraidLeaseSubmission(segment.size, segment.file_offset, segment.buf_offset)
            for segment in segments
        ]
        _check(
            self._read_batch(
                self.fd, native, len(segments), ctypes.c_void_p(raw_stream), results
            ),
            "submit direct read batch",
        )
        for receipt, result in zip(receipts, results, strict=True):
            receipt.result.value = result
        return receipts

    def prepare_peer_read_workspace(self, buffer: torch.Tensor) -> bool:
        """Attach the peer buffer to this VD before publishing the workspace."""
        prepare = getattr(self._lib, "graid_gds_prepare_peer_read", None)
        if prepare is None:
            return False
        result = prepare(self.fd, ctypes.c_void_p(buffer.data_ptr()))
        if result in (-errno.EOPNOTSUPP, -errno.EXDEV, -errno.ENOTTY, -errno.ENODEV):
            return False
        _check(result, "qualify peer read workspace")
        return True

    def peer_read_state(self) -> PeerReadState:
        """Return the live generation and eligible peer route for this slab.

        Raises:
            OSError: Geometry is changing or this VD admits neither peer route.
        """
        geometry = _NativeGeometry()
        _check(
            self._lib.graid_gds_query_geometry(self.fd, ctypes.byref(geometry)),
            "query Graid peer read state",
        )
        if geometry.capabilities & _PEER_READ:
            return PeerReadState(geometry.generation, degraded=False)
        if geometry.capabilities & _STABLE_DEGRADED:
            return PeerReadState(geometry.generation, degraded=True)
        raise OSError(errno.EOPNOTSUPP, "Graid VD has no eligible peer read route")

    def prepare_read_staging(self, buffer: torch.Tensor, peer: torch.device) -> None:
        """Attach controller staging and grant the peer CUDA read access.

        Args:
            buffer: Registered controller GPU allocation.
            peer: Local rank GPU that will copy the restored bytes.
        Raises:
            OSError: The peer path or native attachment is unavailable.
        """
        prepare = getattr(self._lib, "graid_gds_prepare_read_staging", None)
        if (
            prepare is None
            or peer.index is None
            or buffer.device.index is None
            or not torch.cuda.can_device_access_peer(peer.index, buffer.device.index)
        ):
            raise OSError(errno.EOPNOTSUPP, "Graid peer read staging is unavailable")
        _check(prepare(self.fd, buffer.data_ptr(), peer.index), "prepare read staging")

    def copy_read_staging(
        self, source: torch.Tensor, destination: torch.Tensor, stream: int
    ) -> None:
        """Queue a device-to-device copy from peer-readable controller staging.

        Args:
            source: Validated logical bytes on the controller GPU.
            destination: A view of the peer rank's workspace.
            stream: CUDA stream handle on the peer device.
        Raises:
            GDSUncertainCompletionError: CUDA could not issue the copy safely.
        """
        # Third Party
        from cupy.cuda import runtime

        try:
            with torch.cuda.device(destination.device):
                runtime.memcpyAsync(
                    destination.data_ptr(),
                    source.data_ptr(),
                    destination.nbytes,
                    runtime.memcpyDeviceToDevice,
                    stream,
                )
        except runtime.CUDARuntimeError as error:
            raise GDSUncertainCompletionError("Graid peer copy failed") from error

    def read_async(
        self,
        buf_base: int,
        size: int,
        file_offset: int,
        buf_offset: int,
        raw_stream: int,
    ) -> Submission:
        """Read into the registered GPU range and return its terminal receipt."""
        return self._submit(
            "read", self._read_sync, buf_base, size, file_offset, buf_offset, raw_stream
        )

    def write_async(
        self,
        buf_base: int,
        size: int,
        file_offset: int,
        buf_offset: int,
        raw_stream: int,
    ) -> Submission:
        """Submit a producer-parity write from a window with a parity sidecar.

        Raises:
            ValueError: The buffer lacks a parity sidecar or I/O is unaligned.
            OSError: The native write was rejected.
            GDSUncertainCompletionError: Graid could not prove CUDA work drained.
        """
        sidecar = self._parity_sidecars.get(buf_base)
        if sidecar is None:
            raise ValueError("Graid GPU writes require a producer parity sidecar")
        logger.debug("Graid producer parity requested for %d bytes", size)
        return self._submit(
            "write",
            sidecar.submit,
            buf_base,
            size,
            file_offset,
            buf_offset,
            raw_stream,
            parity_args=(sidecar.offset, sidecar.capacity, sidecar.generation),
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
        submit: Callable[..., int],
        buf_base: int,
        size: int,
        file_offset: int,
        buf_offset: int,
        raw_stream: int,
        *,
        parity_args: tuple[int, ...] = (),
    ) -> Submission:
        if (
            size <= 0
            or min(file_offset, buf_offset) < 0
            or any(value % 4096 for value in (buf_base, size, file_offset, buf_offset))
        ):
            raise ValueError("graid I/O requires positive size and 4096-byte alignment")
        sub = _GraidLeaseSubmission(size, file_offset, buf_offset)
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
        if parity_args and result == -errno.EIO:
            raise GDSUncertainCompletionError("Graid failed to prove CUDA work drained")
        _check(result, f"graid {operation}")
        return sub
