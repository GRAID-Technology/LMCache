# SPDX-License-Identifier: Apache-2.0
"""Private native Graid workspace preparation; generic GDS contracts are unchanged."""

# Standard
from dataclasses import dataclass
from typing import cast
import ctypes
import errno
import os
import threading

# Third Party
import torch

_POOLS: set["NativeReadPool"] = set()
_REGISTRY_LOCK = threading.RLock()
_SLABS: dict[str, "SlabRegistration"] = {}


def _check(status: int, operation: str) -> None:
    """Translate native errno status into an exception.

    Args:
        status: Zero success or negative errno.
        operation: Native symbol for diagnostic context.

    Raises:
        OSError: Native operation failed.
        RuntimeError: Native operation returned an invalid positive status.
    """
    if status < 0:
        raise OSError(-status, f"{operation}: {os.strerror(-status)}")
    if status:
        raise RuntimeError(f"{operation}: unexpected status {status}")


def _bind(library: ctypes.CDLL) -> None:
    """Declare the private native preparation ABI without loading another library.

    Args:
        library: Loaded Graid library.

    Raises:
        RuntimeError: Required preparation symbols are absent.
    """
    pointer = ctypes.c_void_p
    output = ctypes.POINTER(pointer)
    signatures = {
        "pool_open": [pointer, pointer, ctypes.c_size_t, ctypes.c_size_t, output],
        "pool_close": [pointer],
        "prepare": [pointer, ctypes.c_size_t, ctypes.c_int64, output, output],
        "query": [
            pointer,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int),
        ],
        "claim": [pointer, pointer],
        "retire": [pointer, pointer],
        "cancel": [pointer],
        "release": [pointer],
    }
    try:
        for name, arguments in signatures.items():
            function = getattr(library, f"graid_l1_prefetch_{name}")
            function.argtypes = arguments
            function.restype = ctypes.c_int
    except AttributeError as error:
        raise RuntimeError("Graid library lacks native prefetch ABI") from error


def register_slab(
    path: str, library: ctypes.CDLL, slab: ctypes.c_void_p, owner: object
) -> None:
    """Publish a successfully opened native slab for preparation factories.

    Args:
        path: Slab path used by create_read_pool.
        library: Slab's loaded native library.
        slab: Live opaque slab pointer.
        owner: Slab/session owner retained until successful unregister.

    Raises:
        ValueError: A slab is already registered at this path.
    """
    with _REGISTRY_LOCK:
        if path in _SLABS:
            raise ValueError(f"Graid slab already registered: {path}")
        _SLABS[path] = SlabRegistration(library, slab, owner)


def unregister_slab(path: str) -> None:
    """Close drained preparation pools before forgetting a slab registration.

    Args:
        path: Previously registered slab path.

    Raises:
        OSError: A pool remains busy; registration and ownership are retained.
    """
    with _REGISTRY_LOCK:
        registration = _SLABS.get(path)
        if registration is None:
            return
        for pool in tuple(_POOLS):
            if pool.registration is registration:
                pool.close()
        del _SLABS[path]


def create_read_pool(
    path: str, target_stream: int, workspace_bytes: int, budget_bytes: int
) -> "NativeReadPool":
    """Create a pool borrowing the native slab registered at path.

    Args:
        path: Registered slab path.
        target_stream: Already registered stream identifying the GPU.
        workspace_bytes: Maximum workspace size in bytes.
        budget_bytes: Maximum total workspace bytes.

    Returns:
        Owning native workspace pool.

    Raises:
        KeyError: Slab path has no native registration.
        OSError: Native admission fails.
        RuntimeError: Native ABI is unavailable.
        ValueError: Workspace geometry is invalid.
    """
    with _REGISTRY_LOCK:
        registration = _SLABS[path]
        return NativeReadPool(
            registration.library,
            registration.slab,
            target_stream,
            workspace_bytes,
            budget_bytes,
            registration,
        )


@dataclass(frozen=True)
class SlabRegistration:
    """Explicit borrowed native resources retained by the preparation registry."""

    library: ctypes.CDLL
    slab: ctypes.c_void_p
    owner: object


class CudaWorkspaceView:
    """CUDA array-interface exporter retaining the lease behind a borrowed view."""

    def __init__(self, address: int, size: int, owner: object) -> None:
        """Describe an allocation without copying its contents.

        Args:
            address: Native GPU base pointer.
            size: Contiguous byte length.
            owner: Lease retained by the exporter and tensor storage.
        """
        self.owner = owner
        self.__cuda_array_interface__ = {
            "shape": (size,),
            "typestr": "|u1",
            "data": (address, False),
            "version": 3,
        }


@dataclass(frozen=True)
class NativeReadProgress:
    """Native storage result and independent DMA/scatter retirement state."""

    bytes_done: int
    retired: bool


class NativeReadPool:
    """Borrow a native slab and retain its owner until the pool closes."""

    def __init__(
        self,
        library: ctypes.CDLL,
        slab: ctypes.c_void_p,
        target_stream: int,
        workspace_bytes: int,
        budget_bytes: int,
        owner: object,
    ) -> None:
        """Open a budget-limited native workspace pool for a registered GPU stream.

        Args:
            library: Loaded Graid slab ABI library.
            slab: Open native slab pointer.
            target_stream: Registered stream identifying the target GPU.
            workspace_bytes: Maximum bytes in an individual workspace.
            budget_bytes: Maximum workspace allocation bytes for this pool.
            owner: Slab/session owner retained through successful pool close.

        Raises:
            OSError: Native pool setup fails.
            RuntimeError: Required native symbols are missing.
            ValueError: Workspace sizes are invalid.
        """
        if workspace_bytes <= 0 or budget_bytes < workspace_bytes:
            raise ValueError("invalid native workspace byte budget")
        _bind(library)
        self._library = library
        self._pool = ctypes.c_void_p()
        self._workspace_bytes = workspace_bytes
        self._owner = owner
        self._leases: set[NativePreparedRead] = set()
        self._lock = threading.RLock()
        self._active_prepares = 0
        self._closing = False
        with _REGISTRY_LOCK:
            _POOLS.add(self)
        try:
            _check(
                library.graid_l1_prefetch_pool_open(
                    slab,
                    ctypes.c_void_p(target_stream),
                    ctypes.c_size_t(workspace_bytes),
                    ctypes.c_size_t(budget_bytes),
                    ctypes.byref(self._pool),
                ),
                "graid_l1_prefetch_pool_open",
            )
            if not self._pool.value:
                raise RuntimeError("graid_l1_prefetch_pool_open returned null pool")
        except (OSError, RuntimeError, MemoryError, ctypes.ArgumentError):
            if self._pool.value:
                cleanup_status = library.graid_l1_prefetch_pool_close(self._pool)
                if cleanup_status == 0:
                    self._pool.value = None
            if not self._pool.value:
                with _REGISTRY_LOCK:
                    _POOLS.discard(self)
            raise

    def prepare(self, size: int, file_offset: int) -> "NativePreparedRead | None":
        """Submit a direct read into a reserved native GPU workspace.

        Args:
            size: Positive read size, at most the configured workspace size.
            file_offset: Nonnegative logical slab offset in bytes.

        Returns:
            An owning read lease, or None when native resources are exhausted.

        Raises:
            ValueError: Arguments are invalid or the pool is closing or closed.
            OSError: Native read admission fails for reasons other than pressure.
            RuntimeError: Native success returned null pointers.
        """
        with self._lock:
            if self._closing:
                raise ValueError("native workspace pool is closing")
            if not self._pool.value:
                raise ValueError("native workspace pool is closed")
            if not 0 < size <= self._workspace_bytes or file_offset < 0:
                raise ValueError("invalid prepared read geometry")
            lease = NativePreparedRead(self._library, size, self)
            self._leases.add(lease)
            self._active_prepares += 1
        try:
            status = lease.submit(self._pool, file_offset)
            with self._lock:
                if status == -errno.EAGAIN:
                    self._leases.remove(lease)
                    return None
                if status:
                    if not lease.handle.value:
                        self._leases.remove(lease)
                    _check(status, "graid_l1_prefetch_prepare")
                if not lease.handle.value or not lease.address.value:
                    raise RuntimeError(
                        "graid_l1_prefetch_prepare returned null pointer"
                    )
                return lease
        finally:
            with self._lock:
                self._active_prepares -= 1

    def close(self) -> None:
        """Stop admission and close the drained pool, retaining failed ownership.

        A concurrent native admission makes close return EBUSY without touching
        the native pool. Further prepares are rejected after the first close
        attempt; existing leases can still cancel, retire, query, and release.

        Raises:
            OSError: Native admission or cleanup remains active; retry after
                admissions finish and leases retire and release.
        """
        with _REGISTRY_LOCK, self._lock:
            if not self._pool.value:
                return
            self._closing = True
            if self._active_prepares:
                raise OSError(errno.EBUSY, "native workspace admission is still active")
            _check(
                self._library.graid_l1_prefetch_pool_close(self._pool),
                "graid_l1_prefetch_pool_close",
            )
            self._pool.value = None
            self._owner = None
            _POOLS.remove(self)

    @property
    def registration(self) -> object:
        """Return the borrowed owner identity for slab shutdown coordination."""
        return self._owner

    def forget_lease(self, lease: "NativePreparedRead") -> None:
        """Drop a successfully released lease's pool ownership.

        Args:
            lease: Lease whose native release succeeded.
        """
        with self._lock:
            self._leases.remove(lease)


class NativePreparedRead:
    """Explicit lease; callers must finish scatter before retirement and release."""

    def __init__(self, library: ctypes.CDLL, size: int, pool: NativeReadPool) -> None:
        """Preallocate Python ownership before native read admission.

        Args:
            library: Native ABI library.
            size: Read byte length.
            pool: Owning workspace pool.
        """
        self._library = library
        self._size = size
        self._pool = pool
        self._lock = threading.RLock()
        self.handle = ctypes.c_void_p()
        self.address = ctypes.c_void_p()

    def submit(self, pool: ctypes.c_void_p, file_offset: int) -> int:
        """Admit the preallocated lease; called only by NativeReadPool.prepare.

        Args:
            pool: Native workspace pool pointer.
            file_offset: Logical slab offset.

        Returns:
            Native admission status, zero or negative errno.
        """
        return self._library.graid_l1_prefetch_prepare(
            pool,
            ctypes.c_size_t(self._size),
            ctypes.c_int64(file_offset),
            ctypes.byref(self.handle),
            ctypes.byref(self.address),
        )

    def query(self) -> NativeReadProgress:
        """Return storage progress and whether all GPU/native consumers retired.

        Returns:
            Native status: zero pending, bytes read, negative errno, or INT64_MIN
            canceled; retirement independently proves resource release is safe.

        Raises:
            ValueError: The lease has been released.
            OSError: Native query fails.
        """
        with self._lock:
            self._require_live()
            result = ctypes.c_int64()
            retired = ctypes.c_int()
            _check(
                self._library.graid_l1_prefetch_query(
                    self.handle, ctypes.byref(result), ctypes.byref(retired)
                ),
                "graid_l1_prefetch_query",
            )
            return NativeReadProgress(result.value, bool(retired.value))

    def claim(self, raw_stream: int, device: torch.device) -> torch.Tensor:
        """Order RETRIEVE on native completion and return the exact workspace view.

        Args:
            raw_stream: Registered RETRIEVE CUDA stream on the target device.
            device: Target CUDA device, including its explicit device index.

        Returns:
            Zero-copy contiguous uint8 tensor borrowing the native allocation.
            The view must not be accessed after retire or cancel.

        Raises:
            OSError: Native claim fails, including duplicate or wrong-device claim.
            RuntimeError: Tensor construction did not preserve the native pointer.
            ValueError: Device is not explicit CUDA or lease is released.
        """
        with self._lock:
            self._require_live()
            if device.type != "cuda" or device.index is None:
                raise ValueError("workspace requires an explicit CUDA device")
            _check(
                self._library.graid_l1_prefetch_claim(
                    self.handle, ctypes.c_void_p(raw_stream)
                ),
                "graid_l1_prefetch_claim",
            )
            tensor = torch.as_tensor(
                CudaWorkspaceView(cast(int, self.address.value), self._size, self),
                dtype=torch.uint8,
            )
            if tensor.data_ptr() != self.address.value:
                raise RuntimeError("native workspace tensor pointer mismatch")
            if tensor.device != device:
                raise ValueError("native workspace tensor device mismatch")
            return tensor

    def retire(self, raw_stream: int) -> None:
        """Record scatter completion on the stream; retain ownership until release.

        Args:
            raw_stream: RETRIEVE stream after its last workspace consumer.

        Raises:
            OSError: Native retirement fails; ownership remains retained.
            ValueError: The lease has been released.
        """
        with self._lock:
            self._require_live()
            _check(
                self._library.graid_l1_prefetch_retire(
                    self.handle, ctypes.c_void_p(raw_stream)
                ),
                "graid_l1_prefetch_retire",
            )

    def cancel(self) -> None:
        """Cancel an unclaimed lease without assuming its DMA has completed.

        Raises:
            OSError: Native cancellation fails, including a claimed lease.
            ValueError: The lease has been released.
        """
        with self._lock:
            self._require_live()
            _check(
                self._library.graid_l1_prefetch_cancel(self.handle),
                "graid_l1_prefetch_cancel",
            )

    def release(self) -> None:
        """Release a retired lease, retaining ownership when native returns busy.

        Repeated successful releases do nothing. query().retired, rather than
        storage completion alone, controls when the caller may drop IO pins.

        Raises:
            OSError: Native consumers remain active or cleanup fails.
        """
        with self._lock:
            if not self.handle.value:
                return
            _check(
                self._library.graid_l1_prefetch_release(self.handle),
                "graid_l1_prefetch_release",
            )
            self.handle.value = None
        self._pool.forget_lease(self)

    def _require_live(self) -> None:
        if not self.handle.value:
            raise ValueError("native prepared read lease is released")
