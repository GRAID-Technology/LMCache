# SPDX-License-Identifier: Apache-2.0
"""Thin adapter for the native Graid slab and asynchronous request ABI (version 2).

The native library owns filesystem layout, GPU ordering, DMA, and request
retirement. Python retains registered tensors until native unregister succeeds.
Sessions stay globally owned until explicitly and successfully closed, including
when a GDSContext discards its own references after a cleanup error.
"""

# Standard
from collections.abc import Callable
from functools import partial
import ctypes
import ctypes.util
import os
import threading

# Third Party
import torch

# First Party
from lmcache.v1.distributed.l1_manager.factory import dedicated_gds_staging
from lmcache.v1.gpu_connector.gds_backends.base import GDSBackend, GDSHandle, Submission

_OWNERS: set["Backend"] = set()
_OWNERS_LOCK = threading.Lock()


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


def _load_library(stream_register: str) -> ctypes.CDLL:
    """Load and bind the ABI 2 library on first session use.

    Args:
        stream_register: Native registration symbol suffix for this topology.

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
        stream_register: ([pointer, pointer], ctypes.c_int),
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
        "write_segment_async": (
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
        "slab_stripe_bytes": ([pointer], ctypes.c_size_t),
        "request_result": ([pointer], ctypes.c_int64),
        "request_release": ([pointer], None),
    }
    try:
        for name, (arguments, result) in signatures.items():
            function = getattr(library, f"graid_l1_{name}")
            function.argtypes = arguments
            function.restype = result
    except AttributeError as error:
        raise RuntimeError(
            f"Graid requires slab ABI 2 with segmented STORE: {error}"
        ) from error
    if library.graid_l1_abi_version() != 2:
        raise RuntimeError("Graid requires libgraid_gds.so with slab ABI 2")
    return library


class Backend(GDSBackend):
    """Own one native session, its live registrations, and registered tensors.

    Construction does not load native code. Lifecycle operations are serialized;
    cleanup failures preserve ownership so callers can retry safely.
    """

    name = "graid"

    def __init__(self) -> None:
        # Stream registration happens later on the GPU worker thread.
        self._stream_register = (
            "staging_stream_register"
            if dedicated_gds_staging.get()
            else "stream_register"
        )
        self._library: ctypes.CDLL | None = None
        self._session = ctypes.c_void_p()
        self._buffers: dict[int, torch.Tensor] = {}
        # Failed admission may leave native cleanup pending after rollback.
        self._failed_buffers: dict[int, torch.Tensor] = {}
        self._streams: set[int] = set()
        self._slabs: dict[int, ctypes.c_void_p] = {}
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
                self._library = _load_library(self._stream_register)
            slab = ctypes.c_void_p()
            token = id(slab)
            handle = AsyncHandle(
                self._library, slab, path, partial(self._close_slab, token)
            )
            native_path = os.fsencode(path)
            native_size = ctypes.c_size_t(size)
            output = ctypes.byref(slab)
            self._slabs[token] = slab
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
            except (OSError, RuntimeError, MemoryError, ctypes.ArgumentError):
                if not slab.value:
                    self._slabs.pop(token, None)
                raise
            return handle

    def get_object_alignment(self) -> int:
        """Read the open slab's data stripe width once during manager setup.

        Raises RuntimeError if the native layout has no valid stripe width.
        """
        if len(self._slabs) != 1:
            raise RuntimeError("Alignment requires one open Graid slab")
        stripe = self._ensure_session().graid_l1_slab_stripe_bytes(
            next(iter(self._slabs.values()))
        )
        if not stripe or stripe % 4096:
            raise RuntimeError("Invalid native Graid data stripe width")
        return int(stripe)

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
                name = f"graid_l1_{self._stream_register}"
                _check(
                    getattr(library, name)(self._session, ctypes.c_void_p(raw_stream)),
                    name,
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
                self._library = _load_library(self._stream_register)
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
            _check(self._library.graid_l1_slab_close(slab), "graid_l1_slab_close")
            self._slabs.pop(token, None)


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
            self._library.graid_l1_write_segment_async,
            "graid_l1_write_segment_async",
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
