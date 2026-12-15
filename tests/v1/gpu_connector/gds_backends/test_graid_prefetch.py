# SPDX-License-Identifier: Apache-2.0
"""Exercise the private preparation lease contract without CUDA or storage."""

# Standard
from concurrent.futures import ThreadPoolExecutor
from typing import cast
from unittest.mock import Mock
import ctypes
import errno
import gc
import threading
import weakref

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.gpu_connector.gds_backends import _graid_prefetch as graid_prefetch
from lmcache.v1.gpu_connector.gds_backends import graid


def write_pointer(output: object, value: int) -> None:
    """Populate a native pointer output in the fake ABI."""
    ctypes.cast(cast(ctypes.c_void_p, output), ctypes.POINTER(ctypes.c_void_p))[0] = (
        value
    )


@pytest.fixture
def native() -> Mock:
    """Provide deterministic native lease lifecycle operations."""
    lib = Mock()

    def pool_open(*args: object) -> int:
        write_pointer(args[-1], 11)
        return 0

    def prepare(*args: object) -> int:
        write_pointer(args[-2], 22)
        write_pointer(args[-1], 0x100000)
        return 0

    def query(lease: object, result: object, retired: object) -> int:
        ctypes.cast(cast(ctypes.c_void_p, result), ctypes.POINTER(ctypes.c_int64))[
            0
        ] = 4096
        ctypes.cast(cast(ctypes.c_void_p, retired), ctypes.POINTER(ctypes.c_int))[0] = 0
        return 0

    lib.graid_l1_prefetch_pool_open.side_effect = pool_open
    lib.graid_l1_prefetch_prepare.side_effect = prepare
    lib.graid_l1_prefetch_query.side_effect = query
    for name in ("claim", "retire", "cancel", "release", "pool_close"):
        getattr(lib, f"graid_l1_prefetch_{name}").return_value = 0
    return lib


def make_pool(native: Mock, owner: object = None) -> graid_prefetch.NativeReadPool:
    """Open a pool borrowing the test slab and registration owner."""
    return graid_prefetch.NativeReadPool(
        native, ctypes.c_void_p(7), 9, 8192, 16384, owner
    )


def test_prepare_claim_scatter_retire_lifecycle(
    native: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Prepared bytes reach RETRIEVE through the exact allocation pointer."""
    pool = make_pool(native)
    lease = pool.prepare(4096, 8192)
    assert lease is not None
    assert lease.query() == graid_prefetch.NativeReadProgress(4096, False)
    tensor = Mock(spec=torch.Tensor)
    tensor.data_ptr.return_value = 0x100000
    tensor.device = torch.device("cuda:1")
    captured: list[dict[str, object]] = []

    def as_tensor(source: graid_prefetch.CudaWorkspaceView, **kwargs: object) -> Mock:
        captured.append(source.__cuda_array_interface__)
        return tensor

    monkeypatch.setattr(torch, "as_tensor", as_tensor)
    assert lease.claim(10, torch.device("cuda:1")) is tensor
    assert captured[0]["data"] == (0x100000, False)
    assert captured[0]["shape"] == (4096,)
    assert captured[0]["typestr"] == "|u1"
    lease.retire(10)
    lease.release()
    lease.release()
    pool.close()
    pool.close()
    native.graid_l1_prefetch_release.assert_called_once()
    native.graid_l1_prefetch_pool_close.assert_called_once()


@pytest.mark.parametrize("status", [-errno.EAGAIN, -errno.EIO])
def test_pressure_is_distinct_from_io_failure(native: Mock, status: int) -> None:
    pool = make_pool(native)
    native.graid_l1_prefetch_prepare.side_effect = None
    native.graid_l1_prefetch_prepare.return_value = status
    if status == -errno.EAGAIN:
        assert pool.prepare(4096, 0) is None
    else:
        with pytest.raises(OSError) as error:
            pool.prepare(4096, 0)
        assert error.value.errno == errno.EIO
    pool.close()


def test_cancel_does_not_release_pending_dma(native: Mock) -> None:
    pool = make_pool(native)
    lease = pool.prepare(4096, 0)
    assert lease is not None
    lease.cancel()
    assert not lease.query().retired
    native.graid_l1_prefetch_release.return_value = -errno.EBUSY
    with pytest.raises(OSError):
        lease.release()
    native.graid_l1_prefetch_release.return_value = 0
    lease.release()
    with pytest.raises(ValueError, match="released"):
        lease.query()
    pool.close()


def test_failed_cleanup_keeps_slab_owner_alive(native: Mock) -> None:
    owner = Mock()
    owner_ref = weakref.ref(owner)
    pool = make_pool(native, owner)
    pool_ref = weakref.ref(pool)
    native.graid_l1_prefetch_pool_close.return_value = -errno.EBUSY
    with pytest.raises(OSError):
        pool.close()
    del pool, owner
    gc.collect()
    assert owner_ref() is not None
    retained = pool_ref()
    assert retained is not None
    native.graid_l1_prefetch_pool_close.return_value = 0
    retained.close()
    del retained
    gc.collect()
    assert owner_ref() is None


def test_zero_copy_pointer_mismatch_rejected(
    native: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    pool = make_pool(native)
    lease = pool.prepare(4096, 0)
    assert lease is not None
    tensor = Mock(spec=torch.Tensor)
    tensor.data_ptr.return_value = 0x200000
    monkeypatch.setattr(torch, "as_tensor", Mock(return_value=tensor))
    with pytest.raises(RuntimeError, match="pointer"):
        lease.claim(10, torch.device("cuda:1"))
    lease.retire(10)
    lease.release()
    pool.close()


@pytest.mark.parametrize("size,offset", [(0, 0), (8193, 0), (4096, -1)])
def test_invalid_geometry_rejected_before_admission(
    native: Mock, size: int, offset: int
) -> None:
    pool = make_pool(native)
    with pytest.raises(ValueError):
        pool.prepare(size, offset)
    native.graid_l1_prefetch_prepare.assert_not_called()
    pool.close()


def test_registry_retains_registration_when_pool_is_busy(native: Mock) -> None:
    """Slab unregister cannot detach a pool whose cleanup is uncertain."""
    graid_prefetch.register_slab("test-slab", native, ctypes.c_void_p(7), object())
    pool = graid_prefetch.create_read_pool("test-slab", 9, 8192, 16384)
    native.graid_l1_prefetch_pool_close.return_value = -errno.EBUSY
    with pytest.raises(OSError):
        graid_prefetch.unregister_slab("test-slab")
    with pytest.raises(ValueError, match="already registered"):
        graid_prefetch.register_slab("test-slab", native, ctypes.c_void_p(8), object())
    native.graid_l1_prefetch_pool_close.return_value = 0
    pool.close()
    graid_prefetch.unregister_slab("test-slab")
    with pytest.raises(KeyError):
        graid_prefetch.create_read_pool("test-slab", 9, 8192, 16384)


def test_wrong_tensor_device_rejected_without_requesting_a_copy(
    native: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Device mismatch is an error rather than a cross-device payload copy."""
    pool = make_pool(native)
    lease = pool.prepare(4096, 0)
    assert lease is not None
    tensor = Mock(spec=torch.Tensor)
    tensor.data_ptr.return_value = 0x100000
    tensor.device = torch.device("cuda:0")

    def as_tensor(source: graid_prefetch.CudaWorkspaceView, **kwargs: object) -> Mock:
        if kwargs.get("device") is not None:
            pytest.fail("requested tensor device could copy the native workspace")
        return tensor

    monkeypatch.setattr(torch, "as_tensor", as_tensor)
    with pytest.raises(ValueError, match="device"):
        lease.claim(10, torch.device("cuda:1"))
    lease.retire(10)
    lease.release()
    pool.close()


def test_failed_pool_open_rollback_can_be_retried_by_slab_unregister(
    native: Mock,
) -> None:
    """A failed native startup may still own a workspace requiring safe cleanup."""
    owner = Mock()
    owner_ref = weakref.ref(owner)
    graid_prefetch.register_slab("failed-slab", native, ctypes.c_void_p(7), owner)

    def fail_open(*args: object) -> int:
        write_pointer(args[-1], 11)
        return -errno.EIO

    native.graid_l1_prefetch_pool_open.side_effect = fail_open
    native.graid_l1_prefetch_pool_close.return_value = -errno.EBUSY
    with pytest.raises(OSError) as error:
        graid_prefetch.create_read_pool("failed-slab", 9, 8192, 16384)
    assert error.value.errno == errno.EIO
    del owner
    gc.collect()
    assert owner_ref() is not None
    native.graid_l1_prefetch_pool_close.return_value = 0
    graid_prefetch.unregister_slab("failed-slab")
    gc.collect()
    # The recorded exception traceback also retains the constructor owner.
    del error
    gc.collect()
    assert owner_ref() is None


def test_backend_exposes_optional_pool_and_drains_before_closing_slab(
    native: Mock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The concrete backend shares its slab without extending common GDS APIs."""
    native.graid_l1_abi_version.return_value = 2

    def session_open(output: object) -> int:
        """Return a live native session through the caller's output pointer."""
        write_pointer(output, 7)
        return 0

    def slab_open(*args: object) -> int:
        """Return a live native slab through the final output pointer."""
        write_pointer(args[-1], 8)
        return 0

    native.graid_l1_open.side_effect = session_open
    native.graid_l1_slab_open.side_effect = slab_open
    native.graid_l1_slab_close.return_value = 0
    native.graid_l1_close.return_value = 0
    monkeypatch.setattr(graid.ctypes, "CDLL", Mock(return_value=native))
    backend = graid.Backend()
    handle = backend.open_slab("/test/prepared", 32768, True)
    native.graid_l1_prefetch_pool_open.assert_not_called()
    pool = backend.create_read_pool(9, 8192, 16384)
    native.graid_l1_prefetch_pool_close.return_value = -errno.EBUSY
    with pytest.raises(OSError):
        handle.close()
    native.graid_l1_slab_close.assert_not_called()
    native.graid_l1_prefetch_pool_close.return_value = 0
    handle.close()
    pool.close()
    backend.close_driver()


def test_backend_pool_requires_a_live_slab() -> None:
    """Pool construction cannot guess or lazily create its slab."""
    backend = graid.Backend()
    with pytest.raises(ValueError, match="slab"):
        backend.create_read_pool(9, 8192, 16384)
    backend.close_driver()


def test_independent_prepares_enter_native_concurrently(native: Mock) -> None:
    """The Python binding leaves independent native workspace admission parallel."""
    pool = make_pool(native)
    entered = threading.Barrier(2, timeout=1)

    def prepare(*args: object) -> int:
        entered.wait()
        write_pointer(args[-2], threading.get_ident())
        write_pointer(args[-1], 0x100000)
        return 0

    native.graid_l1_prefetch_prepare.side_effect = prepare
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(pool.prepare, 4096, offset) for offset in (0, 4096)]
        leases = [future.result(timeout=3) for future in futures]
    for lease in leases:
        assert lease is not None
        lease.cancel()
        lease.release()
    pool.close()


def test_close_keeps_native_pool_alive_during_unpublished_admission(
    native: Mock,
) -> None:
    """Closing cannot destroy a pool while native preparation is entering it."""
    pool = make_pool(native)
    entered = threading.Event()
    proceed = threading.Event()

    def prepare(*args: object) -> int:
        entered.set()
        if not proceed.wait(3):
            raise RuntimeError("test native admission did not resume")
        write_pointer(args[-2], 22)
        write_pointer(args[-1], 0x100000)
        return 0

    native.graid_l1_prefetch_prepare.side_effect = prepare
    with ThreadPoolExecutor(max_workers=1) as executor:
        admission = executor.submit(pool.prepare, 4096, 0)
        assert entered.wait(3)
        try:
            with pytest.raises(OSError) as error:
                pool.close()
            assert error.value.errno == errno.EBUSY
            native.graid_l1_prefetch_pool_close.assert_not_called()
            with pytest.raises(ValueError, match="closing"):
                pool.prepare(4096, 4096)
        finally:
            proceed.set()
        lease = admission.result(timeout=3)
    assert lease is not None
    lease.cancel()
    lease.release()
    pool.close()
