# SPDX-License-Identifier: Apache-2.0
"""Thin adapter for the native Graid slab and asynchronous request ABI (version 2).

The native library owns filesystem layout, GPU ordering, DMA, and request
retirement. Python retains registered tensors until native unregister succeeds.
Sessions stay globally owned until explicitly and successfully closed, including
when a GDSContext discards its own references after a cleanup error.
"""

# Standard
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import partial
import ctypes
import ctypes.util
import errno
import os
import threading

# Third Party
import torch

# First Party
from lmcache.v1.gpu_connector import gds_lease
from lmcache.v1.gpu_connector.gds_backends import _graid_prefetch as graid_prefetch
from lmcache.v1.gpu_connector.gds_backends._graid_write_group import NativeWriteGroup
from lmcache.v1.gpu_connector.gds_backends.base import GDSBackend, GDSHandle, Submission

_OWNERS: set["Backend"] = set()
_OWNERS_LOCK = threading.Lock()
_LOOKUP_WORKSPACE_ENV = "GRAID_GDS_LOOKUP_WORKSPACE_MIB"
_MIB = 1 << 20


def _lookup_workspace_budget() -> int | None:
    """Read the optional per-rank LOOKUP workspace capacity in bytes.

    Returns:
        The explicit capacity, or None to use the caller's existing budget.

    Raises:
        ValueError: The setting is not a positive integer fitting the native ABI.
    """
    raw = os.environ.get(_LOOKUP_WORKSPACE_ENV)
    if raw is None:
        return None

    message = f"{_LOOKUP_WORKSPACE_ENV} must be a positive integer in MiB"
    try:
        mib = int(raw)
    except ValueError as error:
        raise ValueError(message) from error
    if not 0 < mib <= ctypes.c_size_t(-1).value // _MIB:
        raise ValueError(message)
    return mib * _MIB


def _check(result: int, operation: str) -> None:
    """Raise OSError for negative native errno, or RuntimeError for invalid status.

    Args:
        result: Native status; zero indicates success.
        operation: ABI symbol included in the exception message.

    Raises:
        OSError: Native operation returned a negative errno.
        RuntimeError: Native operation returned an unexpected positive status.
    """
    if result < 0:
        raise OSError(-result, f"{operation}: {os.strerror(-result)}")
    if result != 0:
        raise RuntimeError(f"{operation}: unexpected native status {result}")


def _load_library() -> ctypes.CDLL:
    """Load and bind the ABI 2 library on first session use.

    Returns:
        A ctypes library with fully declared native signatures.

    Raises:
        OSError: The dynamic loader cannot load libgraid_gds.so.
        RuntimeError: The library does not provide the required ABI 2 symbols.
    """
    library = ctypes.CDLL(ctypes.util.find_library("graid_gds") or "libgraid_gds.so")
    pointer = ctypes.c_void_p
    output = ctypes.POINTER(pointer)
    signatures = {
        "abi_version": ([], ctypes.c_int),
        "open": ([output], ctypes.c_int),
        "close": ([pointer], ctypes.c_int),
        "slab_open": (
            [pointer, ctypes.c_char_p, ctypes.c_size_t, output],
            ctypes.c_int,
        ),
        "slab_close": ([pointer], ctypes.c_int),
        "buffer_register": ([pointer, pointer, ctypes.c_size_t], ctypes.c_int),
        "buffer_unregister": ([pointer, pointer], ctypes.c_int),
        "stream_register": ([pointer, pointer], ctypes.c_int),
        "stream_unregister": ([pointer, pointer], ctypes.c_int),
        "read_async": (
            [
                pointer,
                pointer,
                ctypes.c_size_t,
                ctypes.c_int64,
                ctypes.c_int64,
                pointer,
                output,
            ],
            ctypes.c_int,
        ),
        "write_async": (
            [
                pointer,
                pointer,
                ctypes.c_size_t,
                ctypes.c_int64,
                ctypes.c_int64,
                pointer,
                output,
            ],
            ctypes.c_int,
        ),
        "request_result": ([pointer], ctypes.c_int64),
        "request_release": ([pointer], None),
    }
    try:
        for name, (arguments, result) in signatures.items():
            function = getattr(library, f"graid_l1_{name}")
            function.argtypes = arguments
            function.restype = result
    except AttributeError as error:
        raise RuntimeError("Graid requires libgraid_gds.so with slab ABI 2") from error
    if library.graid_l1_abi_version() != 2:
        raise RuntimeError("Graid requires libgraid_gds.so with slab ABI 2")
    leased = getattr(library, "graid_l1_read_leased_async", None)
    if leased is not None:
        leased.argtypes, leased.restype = signatures["read_async"]
    return library


class Backend(GDSBackend):
    """Own one native session, its live registrations, and registered tensors.

    Construction does not load native code. Lifecycle operations are serialized;
    cleanup failures preserve ownership so callers can retry safely.
    """

    name = "graid"

    def __init__(self) -> None:
        self._lookup_workspace_bytes = _lookup_workspace_budget()
        self._library: ctypes.CDLL | None = None
        self._session = ctypes.c_void_p()
        self._buffers: dict[int, torch.Tensor] = {}
        # Failed admission may leave native cleanup pending after rollback.
        self._failed_buffers: dict[int, torch.Tensor] = {}
        self._streams: set[int] = set()
        self._slabs: set[int] = set()
        self._slab_paths: dict[int, str] = {}
        self._lock = threading.RLock()

    def validate_environment(self) -> None:
        """Reject CPU and HIP runtimes without loading the native driver.

        Raises:
            ValueError: PyTorch is not a CUDA-only build.
        """
        if torch.version.cuda is None or torch.version.hip is not None:
            raise ValueError("graid requires a CUDA PyTorch build without HIP")

    def open_slab(self, location: str, size: int, direct_io: bool) -> "AsyncHandle":
        """Open the native logical slab at location/lmcache_gds_slab.bin.

        Args:
            location: Directory on the Graid filesystem.
            size: Requested logical slab capacity in bytes.
            direct_io: Must be True; native storage requires direct IO.

        Returns:
            An owning slab handle; native code prepares all physical backing.

        Raises:
            ValueError: Direct IO is disabled.
            OSError: Native session or slab setup fails.
            RuntimeError: The library lacks slab ABI 2 or returns a null handle.
        """
        if not direct_io:
            raise ValueError("graid requires direct IO enabled")
        path = os.path.join(location, "lmcache_gds_slab.bin")
        with self._lock:
            if self._library is None:
                self._library = _load_library()
            slab = ctypes.c_void_p()
            token = id(slab)
            handle = AsyncHandle(
                self._library, slab, path, partial(self._close_slab, token)
            )
            native_path = os.fsencode(path)
            native_size = ctypes.c_size_t(size)
            output = ctypes.byref(slab)
            self._slabs.add(token)
            try:
                library = self._ensure_session()
                _check(
                    library.graid_l1_slab_open(
                        self._session, native_path, native_size, output
                    ),
                    "graid_l1_slab_open",
                )
                if not slab.value:
                    raise RuntimeError("graid_l1_slab_open returned a null slab")
                graid_prefetch.register_slab(path, library, slab, handle)
                self._slab_paths[token] = path
            except (OSError, RuntimeError, MemoryError, ctypes.ArgumentError):
                if not slab.value:
                    self._slabs.discard(token)
                raise
            return handle

    def create_read_pool(
        self, target_stream: int, workspace_bytes: int, budget_bytes: int
    ) -> graid_prefetch.NativeReadPool:
        """Create an optional native preparation pool for the sole live slab.

        Args:
            target_stream: Registered CUDA stream identifying the target GPU.
            workspace_bytes: Maximum bytes in one object workspace.
            budget_bytes: Default total native workspace bytes for this rank.
                The Graid LOOKUP environment setting can override this value.

        Returns:
            A pool borrowing this backend's slab and registrations.

        Raises:
            ValueError: There is not exactly one successfully opened slab.
            OSError: Native allocation or registration fails, or the configured
                capacity cannot fit this rank's largest object (EAGAIN).
            RuntimeError: The optional native prefetch ABI is unavailable.
        """
        with self._lock:
            if len(self._slab_paths) != 1 or len(self._slabs) != 1:
                raise ValueError("read preparation requires exactly one live slab")
            if self._lookup_workspace_bytes is not None:
                budget_bytes = self._lookup_workspace_bytes
                if budget_bytes < workspace_bytes:
                    raise OSError(
                        errno.EAGAIN,
                        "Graid LOOKUP budget cannot fit the largest object",
                    )
            path = next(iter(self._slab_paths.values()))
            return graid_prefetch.create_read_pool(
                path, target_stream, workspace_bytes, budget_bytes
            )

    def write_group(self, raw_stream: int) -> NativeWriteGroup:
        """Create the private CUDA producer-write scope for a registered stream.

        Args:
            raw_stream: Borrowed, registered CUDA transfer stream.

        Returns:
            Scope that protects source reuse and fences all storage on exit.

        Raises:
            RuntimeError: The matching native write-group ABI is unavailable.
        """
        return NativeWriteGroup(
            self._ensure_session(), self._session, raw_stream, _check
        )

    @contextmanager
    def read_group(self, raw_stream: int) -> Iterator[None]:
        """Share DMA readiness for one batch of disjoint staging destinations.

        Args:
            raw_stream: Registered CUDA stream that fills and scatters the slots.

        The scope covers submission through scatter enqueue. The caller reuses
        these slots on that same stream. Older native builds keep ordinary
        per-read ordering.

        Raises:
            OSError: Native scope admission or release failed.
            RuntimeError: The native library exports an incomplete scope ABI.
        """
        library = self._ensure_session()
        begin = getattr(library, "graid_l1_read_group_begin", None)
        end = getattr(library, "graid_l1_read_group_end", None)
        if begin is None and end is None:
            yield
            return
        if begin is None or end is None:
            raise RuntimeError("Graid library exports an incomplete read-group ABI")
        for function in (begin, end):
            function.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            function.restype = ctypes.c_int
        stream = ctypes.c_void_p(raw_stream)
        _check(begin(self._session, stream), "graid_l1_read_group_begin")
        try:
            yield
        finally:
            _check(end(self._session, stream), "graid_l1_read_group_end")

    def register_buffer(self, buf: torch.Tensor) -> None:
        """Register and retain a contiguous CUDA tensor until native unregister.

        Failed native admission also retains the tensor because rollback can
        fail. Native unregister or successful session close releases that hold.

        Args:
            buf: Contiguous CUDA allocation; the native library resolves GPU and
                allocation details from its base pointer and byte length.

        Raises:
            ValueError: The tensor is not contiguous or not on CUDA.
            OSError: Native registration fails; tensor ownership is retained.
            RuntimeError: The required native ABI is unavailable.
        """
        if not buf.is_cuda or not buf.is_contiguous():
            raise ValueError("graid requires a contiguous CUDA tensor")
        with self._lock:
            library = self._ensure_session()
            address = buf.data_ptr()
            self._failed_buffers[address] = buf
            _check(
                library.graid_l1_buffer_register(
                    self._session,
                    ctypes.c_void_p(address),
                    ctypes.c_size_t(buf.numel() * buf.element_size()),
                ),
                "graid_l1_buffer_register",
            )
            self._buffers[address] = buf
            del self._failed_buffers[address]

    def deregister_buffer(self, buf: torch.Tensor) -> None:
        """Unregister a tensor, retaining it if native cleanup fails.

        Args:
            buf: Previously registered tensor with the same base pointer.

        Raises:
            OSError: Native cleanup fails; tensor ownership remains intact.
        """
        with self._lock:
            library = self._ensure_session()
            address = buf.data_ptr()
            _check(
                library.graid_l1_buffer_unregister(
                    self._session,
                    ctypes.c_void_p(address),
                ),
                "graid_l1_buffer_unregister",
            )
            self._buffers.pop(address, None)
            self._failed_buffers.pop(address, None)

    def register_stream(self, raw_stream: int) -> None:
        """Register a borrowed CUDA stream, including the null default stream.

        Args:
            raw_stream: Raw CUDA stream handle; Python takes no GPU ownership.

        Raises:
            OSError: Native registration fails.
            RuntimeError: The required native ABI is unavailable.
        """
        with self._lock:
            library = self._ensure_session()
            new_registration = raw_stream not in self._streams
            if new_registration:
                self._streams.add(raw_stream)
            try:
                _check(
                    library.graid_l1_stream_register(
                        self._session, ctypes.c_void_p(raw_stream)
                    ),
                    "graid_l1_stream_register",
                )
            except (OSError, RuntimeError, MemoryError, ctypes.ArgumentError):
                if new_registration:
                    self._streams.discard(raw_stream)
                raise

    def deregister_stream(self, raw_stream: int) -> None:
        """Drain and unregister a stream without destroying the caller's stream.

        Args:
            raw_stream: Previously registered raw CUDA stream handle.

        Raises:
            OSError: Native teardown fails; ownership remains intact.
        """
        with self._lock:
            library = self._ensure_session()
            _check(
                library.graid_l1_stream_unregister(
                    self._session,
                    ctypes.c_void_p(raw_stream),
                ),
                "graid_l1_stream_unregister",
            )
            self._streams.remove(raw_stream)

    def close_driver(self) -> None:
        """Close an unused session and release global ownership after success.

        Repeated calls or calls before first native use do nothing. A failed
        resource cleanup must be retried before closing its session.

        Raises:
            RuntimeError: Slabs, buffers, or streams remain registered.
            OSError: Native close fails; session ownership remains intact.
        """
        with self._lock:
            if not self._session.value:
                return
            if self._buffers or self._streams or self._slabs:
                raise RuntimeError("graid session still owns live resources")
            assert self._library is not None
            _check(self._library.graid_l1_close(self._session), "graid_l1_close")
            self._session.value = None
            self._failed_buffers.clear()
            with _OWNERS_LOCK:
                _OWNERS.remove(self)

    def _ensure_session(self) -> ctypes.CDLL:
        if not self._session.value:
            if self._library is None:
                self._library = _load_library()
            session = ctypes.c_void_p()
            output = ctypes.byref(session)
            with _OWNERS_LOCK:
                _OWNERS.add(self)
            self._session = session
            try:
                _check(self._library.graid_l1_open(output), "graid_l1_open")
                if not session.value:
                    raise RuntimeError("graid_l1_open returned a null session")
            except (OSError, RuntimeError, MemoryError, ctypes.ArgumentError):
                if not session.value:
                    with _OWNERS_LOCK:
                        _OWNERS.discard(self)
                raise
        assert self._library is not None
        return self._library

    def _close_slab(self, token: int, slab: ctypes.c_void_p) -> None:
        with self._lock:
            assert self._library is not None
            if not slab.value:
                raise RuntimeError("graid_l1_slab_close received a null slab")
            if token in self._slab_paths:
                graid_prefetch.unregister_slab(self._slab_paths[token])
            _check(self._library.graid_l1_slab_close(slab), "graid_l1_slab_close")
            self._slabs.remove(token)
            self._slab_paths.pop(token, None)


class NativeSubmission(Submission):
    """A request receipt; native ownership outlives this Python receipt.

    Releasing this object drops only Python's native request reference. Native
    workers retain request state until storage and all GPU consumers retire.
    """

    __slots__ = ("_library", "_request")

    def __init__(
        self,
        library: ctypes.CDLL,
        request: ctypes.c_void_p,
        size: int,
        file_offset: int,
        buf_offset: int,
    ) -> None:
        self._library = library
        self._request = request
        super().__init__(size, file_offset, buf_offset)

    @property
    def bytes_done(self) -> int:
        """Return atomic native progress: zero pending, bytes or negative errno."""
        return self._library.graid_l1_request_result(self._request)

    def __del__(self) -> None:
        if self._request.value:
            self._library.graid_l1_request_release(self._request)


class AsyncHandle(GDSHandle):
    """Own a native slab and enqueue operations without Python IO workers.

    Independent streams may submit concurrently. Callers must serialize close
    with API use and keep IO resources alive until completion, as required by
    GDSHandle. Native admission owns accepted requests through retirement.
    """

    def __init__(
        self,
        library: ctypes.CDLL,
        slab: ctypes.c_void_p,
        path: str,
        close_slab: Callable[[ctypes.c_void_p], None],
    ) -> None:
        super().__init__(path)
        self._library = library
        self._slab = slab
        self._close_slab = close_slab
        self._close_lock = threading.Lock()

    def read_async(
        self,
        buf_base: int,
        size: int,
        file_offset: int,
        buf_offset: int,
        raw_stream: int,
    ) -> Submission:
        """Enqueue a logical slab read; native completion appears in bytes_done.

        Args:
            buf_base: Registered CUDA allocation base address.
            size: Transfer length in bytes.
            file_offset: Logical slab byte offset.
            buf_offset: Byte offset from buf_base.
            raw_stream: Borrowed CUDA stream that orders the transfer.

        Returns:
            Pending native request receipt, retained until GPU completion.

        Raises:
            OSError: Native admission fails.
            RuntimeError: Native success returned a null request.
            ValueError: The slab has been closed.
        """
        name = "graid_l1_read_async"
        if gds_lease.covers(buf_base + buf_offset, size, raw_stream) and hasattr(
            self._library, "graid_l1_read_leased_async"
        ):
            name = "graid_l1_read_leased_async"
        return self._submit(
            getattr(self._library, name),
            name,
            buf_base,
            size,
            file_offset,
            buf_offset,
            raw_stream,
        )

    def write_async(
        self,
        buf_base: int,
        size: int,
        file_offset: int,
        buf_offset: int,
        raw_stream: int,
    ) -> Submission:
        """Enqueue a logical slab write using the native producer pipeline.

        Args:
            buf_base: Registered CUDA allocation base address.
            size: Transfer length in bytes.
            file_offset: Logical slab byte offset.
            buf_offset: Byte offset from buf_base.
            raw_stream: Borrowed CUDA stream that orders the transfer.

        Returns:
            Pending native request receipt, retained until GPU completion.

        Raises:
            OSError: Native admission fails.
            RuntimeError: Native success returned a null request.
            ValueError: The slab has been closed.
        """
        return self._submit(
            self._library.graid_l1_write_async,
            "graid_l1_write_async",
            buf_base,
            size,
            file_offset,
            buf_offset,
            raw_stream,
        )

    def close(self) -> None:
        """Close the native slab after draining IO; retain it on native failure.

        Repeated successful closes do nothing. The caller must serialize close
        with submission and complete IO before closing.

        Raises:
            OSError: Native close fails; the handle remains open for retry.
        """
        with self._close_lock:
            if self._slab.value:
                self._close_slab(self._slab)
                self._slab.value = None

    def _submit(
        self,
        operation: Callable[..., int],
        operation_name: str,
        buf_base: int,
        size: int,
        file_offset: int,
        buf_offset: int,
        raw_stream: int,
    ) -> Submission:
        if not self._slab.value:
            raise ValueError("graid slab is closed")
        request = ctypes.c_void_p()
        submission = NativeSubmission(
            self._library, request, size, file_offset, buf_offset
        )
        _check(
            operation(
                self._slab,
                ctypes.c_void_p(buf_base),
                ctypes.c_size_t(size),
                ctypes.c_int64(file_offset),
                ctypes.c_int64(buf_offset),
                ctypes.c_void_p(raw_stream),
                ctypes.byref(request),
            ),
            operation_name,
        )
        if not request.value:
            raise RuntimeError(f"{operation_name} returned a null request")
        return submission
