# SPDX-License-Identifier: Apache-2.0
"""Explicit Graid AE XFS direct-I/O backend using libgraid_gds ABI version 1."""

# Standard
from contextlib import ExitStack
from typing import cast
import ctypes
import ctypes.util
import os
import stat

# Third Party
import torch

# First Party
from lmcache.v1.gpu_connector.gds_backends._driver import SharedDriver
from lmcache.v1.gpu_connector.gds_backends.base import GDSBackend, GDSHandle, Submission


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
            path = ctypes.util.find_library("graid_gds") or "libgraid_gds.so"
            lib = ctypes.CDLL(path)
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
        self.validate_environment()
        window = 2 << 20
        usable = ((nbytes + window - 1) // window) * window
        if nbytes <= 0 or usable + window > 32 << 20:
            raise ValueError("graid staging plus padding must fit the 32 MiB pin limit")

        # Third Party
        import cupy

        self._ensure_driver_open()
        lib = self.library()
        with torch.cuda.device(device), ExitStack() as cleanup:
            index = (
                device.index if device.index is not None else torch.cuda.current_device()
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
                os.ftruncate(fd, 0)
                os.posix_fallocate(fd, 0, size)
                handle = AsyncHandle(
                    lib, fd, os.path.join(location, "lmcache_gds_slab.bin")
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

    def _open_driver(self) -> None:
        _check(self.library().graid_gds_driver_open(), "open driver")

    def _close_driver(self) -> None:
        _check(self.library().graid_gds_driver_close(), "close driver")


class AsyncHandle(GDSHandle):
    """Own a validated O_DIRECT slab descriptor until all I/O completes."""

    def __init__(self, library: ctypes.CDLL, fd: int, path: str) -> None:
        super().__init__(path)
        self._lib = library
        self._fd = fd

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
        sub = Submission(size, file_offset, buf_offset)
        submit = (
            self._lib.graid_gds_read_async
            if operation == "read"
            else self._lib.graid_gds_write_async
        )
        _check(
            submit(
                self.fd,
                ctypes.c_void_p(buf_base),
                size,
                file_offset,
                buf_offset,
                ctypes.byref(sub.result),
                ctypes.c_void_p(raw_stream),
            ),
            f"graid {operation}",
        )
        return sub
