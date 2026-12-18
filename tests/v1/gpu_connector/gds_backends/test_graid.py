# SPDX-License-Identifier: Apache-2.0
"""The native slab ABI is exercised without loading CUDA or Graid drivers."""

# Standard
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from unittest.mock import MagicMock, Mock
import ctypes
import errno
import gc
import weakref

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
from lmcache.v1.distributed.config import (
    GdsL1Config,
    L1ManagerConfig,
    L1MemoryManagerConfig,
    parse_args,
)
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.l1_manager import GdsL1Manager, factory
from lmcache.v1.gpu_connector import gds_context
from lmcache.v1.gpu_connector._gds_backends import available_backends, create_backend
from lmcache.v1.gpu_connector.gds_backends import graid
from lmcache.v1.gpu_connector.gds_backends.base import Submission
from lmcache.v1.gpu_connector.gds_context import GDSContext, SlabDirection


def output_pointer(output: object, value: int) -> int:
    """Write an opaque native handle through the ABI output argument."""
    ctypes.cast(output, ctypes.POINTER(ctypes.c_void_p))[0] = value
    return 0


@pytest.fixture
def native(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Supply callable ABI symbols with deterministic opaque pointers."""
    lib = Mock()
    for name in (
        "close",
        "slab_close",
        "buffer_register",
        "buffer_unregister",
        "stream_register",
        "stream_unregister",
    ):
        getattr(lib, f"graid_l1_{name}").return_value = 0
    lib.graid_l1_abi_version.return_value = 2
    lib.graid_l1_open.side_effect = lambda output: output_pointer(output, 11)
    lib.graid_l1_slab_stripe_bytes.return_value = 4096
    lib.graid_l1_slab_open.side_effect = lambda session, path, size, output: (
        output_pointer(output, 22)
    )
    for name in ("read_async", "write_segment_async"):
        getattr(lib, f"graid_l1_{name}").side_effect = (
            lambda slab, buf, size, offset, buf_offset, stream, output: output_pointer(
                output, 33
            )
        )
    lib.graid_l1_request_result.return_value = 0
    monkeypatch.setattr(graid.ctypes, "CDLL", Mock(return_value=lib))
    monkeypatch.setattr(graid.ctypes.util, "find_library", lambda name: None)
    monkeypatch.setattr(torch.version, "cuda", "test")
    monkeypatch.setattr(torch.version, "hip", None)
    return lib


@pytest.fixture
def backend(native: Mock) -> Iterator[graid.Backend]:
    """Ensure each test releases its native session."""
    instance = graid.Backend()
    yield instance
    instance.close_driver()


def gpu_buffer() -> Mock:
    """Represent a live contiguous GPU allocation with a stable base pointer."""
    tensor = Mock(spec=torch.Tensor)
    tensor.is_cuda = True
    tensor.is_contiguous.return_value = True
    tensor.data_ptr.return_value = 0x100000
    tensor.numel.return_value = 4096
    tensor.element_size.return_value = 1
    return tensor


def test_discovery_and_construction_do_not_load_native(native: Mock) -> None:
    assert "graid" in available_backends()
    backend = create_backend("graid")
    assert backend.name == "graid"
    backend.close_driver()
    graid.ctypes.CDLL.assert_not_called()


@pytest.mark.parametrize("tagged", [False, True])
def test_raw_cli_passes_configured_size(native: Mock, tagged: bool) -> None:
    """Both CLI forms size the raw VD slab from the configured GiB value."""
    args = (
        [
            "--l1-manager",
            '{"type":"GDS","tag":"raw","backend":"graid",'
            '"path":"/dev/gdg0n1","size_gb":512}',
        ]
        if tagged
        else [
            "--gds-l1-path",
            "/dev/gdg0n1",
            "--gds-l1-backend",
            "graid",
            "--l1-size-gb",
            "512",
        ]
    )
    config = parse_args([*args, "--eviction-policy", "LRU"]).l1_manager_config
    assert config.memory_config.size_in_bytes == 512 << 30
    assert config.gds_l1_config is not None
    assert config.gds_l1_config.size_in_bytes == 512 << 30
    manager = GdsL1Manager(config)
    try:
        _, path, size, _ = native.graid_l1_slab_open.call_args.args
        assert (path, size.value) == (b"/dev/gdg0n1", 512 << 30)
    finally:
        manager.close()


@pytest.mark.parametrize("tagged", [False, True])
def test_raw_cli_requires_explicit_capacity(native: Mock, tagged: bool) -> None:
    """Missing capacity fails before trying to open the device."""
    args = (
        [
            "--l1-manager",
            '{"type":"GDS","tag":"raw","backend":"graid","path":"/dev/gdg0n1"}',
        ]
        if tagged
        else ["--gds-l1-path", "/dev/gdg0n1", "--gds-l1-backend", "graid"]
    )
    with pytest.raises(ValueError, match="size"):
        parse_args([*args, "--eviction-policy", "LRU"])
    native.graid_l1_open.assert_not_called()


def test_file_backends_still_require_explicit_capacity() -> None:
    with pytest.raises(ValueError, match="size"):
        parse_args(
            [
                "--gds-l1-path",
                "/cache",
                "--gds-l1-backend",
                "cufile",
                "--eviction-policy",
                "LRU",
            ]
        )


def test_reject_truncated_device_path(backend: graid.Backend, native: Mock) -> None:
    """A JSON path containing a NUL must never address a different device."""
    path = "/dev/gdg0n1\0p1"
    with pytest.raises(ValueError, match="NUL"):
        backend.open_slab(path, 4096, True)
    native.graid_l1_slab_open.assert_not_called()


def test_full_slab_path_and_logical_size(backend: graid.Backend, native: Mock) -> None:
    handle = backend.open_slab("/dev/gdg0n1", 123456, True)
    session, path, size, output = native.graid_l1_slab_open.call_args.args
    assert session.value == 11
    assert path == b"/dev/gdg0n1"
    assert size.value == 123456
    assert handle.path == "/dev/gdg0n1"
    handle.close()
    handle.close()
    native.graid_l1_slab_close.assert_called_once()


def test_direct_io_required_before_loading(backend: graid.Backend) -> None:
    with pytest.raises(ValueError, match="direct"):
        backend.open_slab("/dev/gdg0n1", 4096, False)
    graid.ctypes.CDLL.assert_not_called()


@pytest.mark.parametrize("operation", ["read", "write_segment"])
def test_pending_receipt_and_native_result(
    backend: graid.Backend, native: Mock, operation: str
) -> None:
    handle = backend.open_slab("/dev/gdg0n1", 16384, True)
    submit = handle.read_async if operation == "read" else handle.write_async
    receipt = submit(0x100000, 4096, 8192, 512, 0)
    assert isinstance(receipt, Submission)
    assert receipt.bytes_done == 0
    args = getattr(native, f"graid_l1_{operation}_async").call_args.args
    assert [arg.value for arg in args[:-1]] == [22, 0x100000, 4096, 8192, 512, None]
    native.graid_l1_request_result.return_value = 4096
    assert receipt.bytes_done == 4096
    native.graid_l1_request_result.return_value = -errno.EIO
    assert receipt.bytes_done == -errno.EIO
    del receipt
    gc.collect()
    native.graid_l1_request_release.assert_called_once()
    handle.close()


def test_failed_submission_raises(backend: graid.Backend, native: Mock) -> None:
    handle = backend.open_slab("/dev/gdg0n1", 4096, True)
    native.graid_l1_read_async.side_effect = None
    native.graid_l1_read_async.return_value = -errno.EINVAL
    with pytest.raises(OSError, match="graid_l1_read_async") as error:
        handle.read_async(0x100000, 4096, 0, 0, 7)
    assert error.value.errno == errno.EINVAL
    native.graid_l1_request_release.assert_not_called()
    handle.close()


@pytest.mark.parametrize("operation", ["read", "write_segment"])
def test_independent_streams_submit_concurrently(
    backend: graid.Backend, native: Mock, operation: str
) -> None:
    """A slab handle admits independent streams without a Python submission lock."""
    handle = backend.open_slab("/dev/gdg0n1", 8192, True)
    entered = Barrier(2, timeout=3)

    def admit(
        slab: object,
        buf: object,
        size: object,
        offset: object,
        buf_offset: object,
        stream: object,
        output: object,
    ) -> int:
        entered.wait()
        return output_pointer(output, 33)

    getattr(native, f"graid_l1_{operation}_async").side_effect = admit
    submit = handle.read_async if operation == "read" else handle.write_async
    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [
                executor.submit(submit, 0x100000, 4096, index * 4096, 0, index + 1)
                for index in range(2)
            ]
            receipts = [future.result(timeout=5) for future in futures]
        assert all(receipt.bytes_done == 0 for receipt in receipts)
    finally:
        handle.close()


def test_failed_cleanup_preserves_global_buffer_ownership(native: Mock) -> None:
    backend = graid.Backend()
    tensor = gpu_buffer()
    tensor_ref = weakref.ref(tensor)
    backend_ref = weakref.ref(backend)
    backend.register_buffer(tensor)
    native.graid_l1_buffer_unregister.return_value = -errno.EBUSY
    with pytest.raises(OSError):
        backend.deregister_buffer(tensor)
    with pytest.raises(RuntimeError, match="resources"):
        backend.close_driver()
    native.graid_l1_close.assert_not_called()
    del tensor, backend
    gc.collect()
    assert tensor_ref() is not None
    assert backend_ref() is not None
    native.graid_l1_buffer_unregister.return_value = 0
    retained_backend = backend_ref()
    retained_backend.deregister_buffer(tensor_ref())
    retained_backend.close_driver()
    del retained_backend
    gc.collect()
    assert tensor_ref() is None
    assert backend_ref() is None


def test_close_failure_can_be_retried(backend: graid.Backend, native: Mock) -> None:
    handle = backend.open_slab("/dev/gdg0n1", 4096, True)
    native.graid_l1_slab_close.return_value = -errno.EBUSY
    with pytest.raises(OSError):
        handle.close()
    with pytest.raises(RuntimeError, match="resources"):
        backend.close_driver()
    native.graid_l1_close.assert_not_called()
    native.graid_l1_slab_close.return_value = 0
    handle.close()
    assert native.graid_l1_slab_close.call_count == 2
    native.graid_l1_close.return_value = -errno.EBUSY
    with pytest.raises(OSError):
        backend.close_driver()
    native.graid_l1_close.return_value = 0
    backend.close_driver()
    backend.close_driver()
    assert native.graid_l1_close.call_count == 2


def test_stream_registration_and_cleanup(backend: graid.Backend, native: Mock) -> None:
    backend.register_stream(0)
    assert [arg.value for arg in native.graid_l1_stream_register.call_args.args] == [
        11,
        None,
    ]
    native.graid_l1_stream_unregister.return_value = -errno.EBUSY
    with pytest.raises(OSError):
        backend.deregister_stream(0)
    with pytest.raises(RuntimeError, match="resources"):
        backend.close_driver()
    native.graid_l1_close.assert_not_called()
    native.graid_l1_stream_unregister.return_value = 0
    backend.deregister_stream(0)


@pytest.mark.parametrize("abi", [1, 3])
def test_abi_mismatch_is_clear(backend: graid.Backend, native: Mock, abi: int) -> None:
    native.graid_l1_abi_version.return_value = abi
    with pytest.raises(RuntimeError, match="ABI 2"):
        backend.open_slab("/dev/gdg0n1", 4096, True)
    native.graid_l1_open.assert_not_called()


def test_missing_abi_symbol_is_clear(backend: graid.Backend, native: Mock) -> None:
    del native.graid_l1_slab_open
    with pytest.raises(RuntimeError, match="ABI 2"):
        backend.open_slab("/dev/gdg0n1", 4096, True)


@pytest.mark.parametrize("cuda,hip", [(None, None), (None, "hip"), ("cuda", "hip")])
def test_unsupported_environment_rejected(
    native: Mock, monkeypatch: pytest.MonkeyPatch, cuda: str | None, hip: str | None
) -> None:
    monkeypatch.setattr(torch.version, "cuda", cuda)
    monkeypatch.setattr(torch.version, "hip", hip)
    with pytest.raises(ValueError, match="CUDA"):
        create_backend("graid")
    graid.ctypes.CDLL.assert_not_called()


@pytest.mark.parametrize("cuda,contiguous", [(False, True), (True, False)])
def test_invalid_buffer_rejected(
    backend: graid.Backend, cuda: bool, contiguous: bool
) -> None:
    tensor = gpu_buffer()
    tensor.is_cuda = cuda
    tensor.is_contiguous.return_value = contiguous
    with pytest.raises(ValueError):
        backend.register_buffer(tensor)
    graid.ctypes.CDLL.assert_not_called()


@pytest.mark.parametrize("direction", [SlabDirection.READ, SlabDirection.WRITE])
def test_context_transfer_receipt(
    native: Mock, monkeypatch: pytest.MonkeyPatch, direction: SlabDirection
) -> None:
    """Drive the unchanged L1 context through setup, transfer, and teardown."""
    tensor = MagicMock(spec=torch.Tensor)
    tensor.is_cuda = True
    tensor.is_contiguous.return_value = True
    tensor.device = torch.device("cuda:0")
    tensor.data_ptr.return_value = 0x100000
    tensor.numel.return_value = 4096
    tensor.element_size.return_value = 1
    tensor.view.return_value = tensor
    tensor.__getitem__.return_value = tensor
    monkeypatch.setattr(gds_context.platform_stream, "current_stream", Mock())
    monkeypatch.setattr(gds_context.platform_stream, "stream_handle", lambda *args: 7)
    monkeypatch.setattr(gds_context.platform_stream, "synchronize_device", Mock())
    context = GDSContext()
    context.initialize(GdsL1Config("/dev/gdg0n1", 8192, backend="graid"))
    context.register_gpu_buffer(tensor)
    memory_object = Mock(slab_offset=4096)
    memory_object.get_size.return_value = 4096
    receipt = context.transfer_async(memory_object, tensor, direction)
    # Native completion is withheld while the outer call has already returned.
    native.graid_l1_request_result.return_value = 4096
    receipt.validate()
    native.graid_l1_request_result.return_value = -errno.EIO
    with pytest.raises(OSError, match="expected 4096"):
        receipt.validate()
    context.close()
    native.graid_l1_buffer_unregister.assert_called_once()
    native.graid_l1_stream_unregister.assert_called_once()
    native.graid_l1_slab_close.assert_called_once()
    native.graid_l1_close.assert_called_once()


@pytest.mark.parametrize("operation", ["open", "slab_open"])
def test_failed_context_setup_releases_only_created_session(
    native: Mock, operation: str
) -> None:
    """Native setup errors preserve errno and close an already opened session."""
    failing_symbol = getattr(native, f"graid_l1_{operation}")
    failing_symbol.side_effect = None
    failing_symbol.return_value = -errno.ENOMEM
    context = GDSContext()
    with pytest.raises(OSError) as error:
        context.initialize(GdsL1Config("/dev/gdg0n1", 4096, backend="graid"))
    assert error.value.errno == errno.ENOMEM
    assert not context.initialized
    assert native.graid_l1_close.call_count == (1 if operation == "slab_open" else 0)


def test_failed_registration_retains_tensor_until_native_close(native: Mock) -> None:
    """Admission can fail after native registration and uncertain rollback."""
    backend = graid.Backend()
    tensor = gpu_buffer()
    tensor_ref = weakref.ref(tensor)
    backend_ref = weakref.ref(backend)
    native.graid_l1_buffer_register.return_value = -errno.ENOMEM
    with pytest.raises(OSError):
        backend.register_buffer(tensor)
    del tensor, backend
    gc.collect()
    assert tensor_ref() is not None
    assert backend_ref() is not None
    retained_backend = backend_ref()
    native.graid_l1_close.return_value = -errno.EBUSY
    with pytest.raises(OSError):
        retained_backend.close_driver()
    gc.collect()
    assert tensor_ref() is not None
    native.graid_l1_close.return_value = 0
    retained_backend.close_driver()
    del retained_backend
    gc.collect()
    assert tensor_ref() is None
    assert backend_ref() is None


def test_receipt_preallocation_failure_precedes_native_admission(
    backend: graid.Backend, native: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    handle = backend.open_slab("/dev/gdg0n1", 4096, True)
    monkeypatch.setattr(graid.Submission, "__init__", Mock(side_effect=MemoryError))
    with pytest.raises(MemoryError):
        handle.read_async(0x100000, 4096, 0, 0, 7)
    native.graid_l1_read_async.assert_not_called()
    native.graid_l1_request_release.assert_not_called()
    handle.close()


def test_slab_handle_allocation_precedes_native_setup(
    backend: graid.Backend, native: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(graid, "AsyncHandle", Mock(side_effect=MemoryError))
    with pytest.raises(MemoryError):
        backend.open_slab("/dev/gdg0n1", 4096, True)
    native.graid_l1_open.assert_not_called()
    native.graid_l1_slab_open.assert_not_called()


def test_session_owner_allocation_precedes_native_open(
    backend: graid.Backend, native: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    class NoSpaceOwners(set[graid.Backend]):
        def add(self, owner: graid.Backend) -> None:
            raise MemoryError

    # The owner coordinator is the fault boundary; no native API can inject
    # failure into Python's set allocation before opening the session.
    monkeypatch.setattr(graid, "_OWNERS", NoSpaceOwners())
    with pytest.raises(MemoryError):
        backend.open_slab("/dev/gdg0n1", 4096, True)
    native.graid_l1_open.assert_not_called()


def test_buffer_tracking_failure_preserves_tensor_ownership(native: Mock) -> None:
    class AllocationAddress(int):
        lookups: int

        def __new__(cls) -> "AllocationAddress":
            value = super().__new__(cls, 0x100000)
            value.lookups = 0
            return value

        def __hash__(self) -> int:
            self.lookups += 1
            if self.lookups == 3:
                raise MemoryError
            return super().__hash__()

    backend = graid.Backend()
    tensor = gpu_buffer()
    tensor.data_ptr.return_value = AllocationAddress()
    tensor_ref = weakref.ref(tensor)
    backend_ref = weakref.ref(backend)
    with pytest.raises(MemoryError):
        backend.register_buffer(tensor)
    del tensor, backend
    gc.collect()
    assert tensor_ref() is not None
    retained = backend_ref()
    assert retained is not None
    retained.deregister_buffer(tensor_ref())
    retained.close_driver()
    del retained
    gc.collect()
    assert tensor_ref() is None
    assert backend_ref() is None


@pytest.mark.parametrize("operation", ["open", "slab_open", "read_async"])
def test_null_native_success_is_runtime_error(
    backend: graid.Backend, native: Mock, operation: str
) -> None:
    symbol = getattr(native, f"graid_l1_{operation}")
    symbol.side_effect = None
    symbol.return_value = 0
    if operation == "read_async":
        handle = backend.open_slab("/dev/gdg0n1", 4096, True)
        with pytest.raises(RuntimeError, match="null"):
            handle.read_async(0x100000, 4096, 0, 0, 7)
        handle.close()
    else:
        with pytest.raises(RuntimeError, match="null"):
            backend.open_slab("/dev/gdg0n1", 4096, True)


def test_stream_tracking_allocation_precedes_native_registration(
    backend: graid.Backend, native: Mock
) -> None:
    class StreamAddress(int):
        def __hash__(self) -> int:
            raise MemoryError

    with pytest.raises(MemoryError):
        backend.register_stream(StreamAddress(7))
    native.graid_l1_stream_register.assert_not_called()


@pytest.mark.parametrize("columns", [3, 5, 8])
def test_exclusive_slab_allocations(native: Mock, columns: int) -> None:
    """Live stripe geometry controls placement, capacity, and reclamation."""
    stripe = columns * 4096
    native.graid_l1_slab_stripe_bytes.return_value = stripe
    manager = GdsL1Manager(
        L1ManagerConfig(
            L1MemoryManagerConfig(0, False),
            gds_l1_config=GdsL1Config("/dev/gdg0n1", 4 * stripe, backend="graid"),
        )
    )
    keys = [ObjectKey(ObjectKey.IntHash2Bytes(i), "stripe", 0) for i in range(3)]
    layout = MemoryLayoutDesc(shapes=[torch.Size([stripe + 1])], dtypes=[torch.uint8])
    try:
        results = manager.reserve_write(keys[:2], [False] * 2, layout)
        objects = [results[k][1] for k in keys[:2]]
        assert [o.slab_offset for o in objects] == [0, 2 * stripe]
        assert all(
            o.get_size() == stripe + 1 and o.get_physical_size() == 2 * stripe
            for o in objects
        )
        assert (
            manager.reserve_write(keys[2:], [False], layout)[keys[2]][0]
            == L1Error.OUT_OF_MEMORY
        )
        manager.finish_write_and_delete(keys[:1])
        assert (
            manager.reserve_write(keys[2:], [False], layout)[keys[2]][1].slab_offset
            == 0
        )
        manager.finish_write_and_delete(keys[1:])
    finally:
        manager.close()


def test_missing_no_rmw_entrypoint(native: Mock) -> None:
    """An older library must never silently select read-modify-write."""
    del native.graid_l1_write_segment_async
    with pytest.raises(RuntimeError, match="write_segment_async"):
        graid.Backend().open_slab("/dev/gdg0n1", 65536, True)
    native.graid_l1_open.assert_not_called()


def test_original_context_splits_store_without_patching(
    native: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A second 24.5 MiB object spans three registrations without splitting stripes."""
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(gds_context.platform_stream, "current_stream", Mock())
    monkeypatch.setattr(gds_context.platform_stream, "stream_handle", lambda *args: 7)
    monkeypatch.setattr(gds_context.platform_stream, "synchronize_device", Mock())
    native.graid_l1_slab_stripe_bytes.return_value = 20480
    start = 25100 * 1024
    buffer = torch.empty(2 * start, dtype=torch.uint8)
    payload = 49 << 19
    obj = Mock(slab_offset=5 * 4096)
    obj.get_size.return_value = payload
    context = GDSContext()
    context.initialize(GdsL1Config("/dev/gdg0n1", 64 << 20, backend="graid"))
    try:
        context.register_gpu_buffer(buffer)
        receipt = context.transfer_async(
            obj, buffer[start : start + payload], SlabDirection.WRITE
        )
        parts = native.graid_l1_write_segment_async.call_args_list
        sizes = [7660 * 1024, 16380 * 1024, 1048 * 1024]
        assert len(parts) == 3
        for call, size, pos in zip(
            parts, sizes, [0, sizes[0], sum(sizes[:2])], strict=True
        ):
            _, base, length, offset, bo, stream, _ = call.args
            assert base.value + bo.value == buffer.data_ptr() + start + pos
            assert (length.value, offset.value, stream.value) == (
                size,
                obj.slab_offset + pos,
                7,
            )
        native.graid_l1_write_async.assert_not_called()
        native.graid_l1_request_result.side_effect = sizes
        receipt.validate()
    finally:
        context.close()


def test_alignment_setup_failure_releases_slab(native: Mock) -> None:
    """A bad geometry must not block a subsequent context on the same owner registry."""
    config = L1ManagerConfig(
        L1MemoryManagerConfig(0, False),
        gds_l1_config=GdsL1Config("/dev/gdg0n1", 1 << 20, backend="graid"),
    )
    native.graid_l1_slab_stripe_bytes.return_value = 0
    with pytest.raises(RuntimeError, match="stripe width"):
        GdsL1Manager(config)
    native.graid_l1_slab_close.assert_called_once()
    native.graid_l1_slab_stripe_bytes.return_value = 20480
    GdsL1Manager(config).close()


@pytest.mark.parametrize("mixed", [False, True])
def test_mp_uses_standard_stream_registration(
    native: Mock, monkeypatch: pytest.MonkeyPatch, mixed: bool
) -> None:
    """MP can attach a CUDA stream using the standard ABI in either topology."""
    del native.graid_l1_staging_stream_register
    monkeypatch.setattr(factory, "DramL1Manager", Mock())
    config = L1ManagerConfig(
        L1MemoryManagerConfig(0, False),
        gds_l1_config=GdsL1Config("/dev/gdg0n1", 1 << 20, backend="graid"),
    )
    configs = [config]
    if mixed:
        configs.insert(0, L1ManagerConfig(L1MemoryManagerConfig(4096, False)))
    managers = factory.create_l1_managers(configs)
    try:
        ctx = gds_context.get_l1_gds_context(managers[-1].l1_manager_id)
        ctx.backend.register_stream(7)
        ctx.backend.deregister_stream(7)
        native.graid_l1_stream_register.assert_called_once()
    finally:
        for manager in reversed(managers):
            manager.close()


@pytest.mark.parametrize(
    "step", ["buffer_unregister", "stream_unregister", "slab_close", "close"]
)
def test_owner_retries_native_cleanup(
    native: Mock, monkeypatch: pytest.MonkeyPatch, step: str
) -> None:
    """Busy teardown keeps the owner and retries only outstanding resources."""
    owner = 7101
    config = GdsL1Config("/dev/gdg0n1", 8192, backend="graid")
    monkeypatch.setattr(gds_context.platform_stream, "current_stream", Mock())
    monkeypatch.setattr(gds_context.platform_stream, "stream_handle", lambda *args: 7)
    monkeypatch.setattr(gds_context.platform_stream, "synchronize_device", Mock())
    tensor = gpu_buffer()
    tensor.device = torch.device("cuda:0")
    tensor.view.return_value = MagicMock(numel=lambda: 4096)
    tensor.view.return_value.__getitem__.return_value = tensor
    gds_context.initialize_l1_gds_context(owner, config)
    context = gds_context.get_l1_gds_context(owner)
    busy = getattr(native, f"graid_l1_{step}")
    try:
        context.register_gpu_buffer(tensor)
        busy.side_effect = [-errno.EBUSY, 0]
        with pytest.raises(OSError) as exc:
            gds_context.close_l1_gds_context(owner)
        assert exc.value.errno == errno.EBUSY
        assert gds_context.get_l1_gds_context(owner) is context
        with pytest.raises(ValueError, match="one GDS"):
            gds_context.initialize_l1_gds_context(owner + 1, config)
    finally:
        gds_context.close_l1_gds_context(owner)
    with pytest.raises(ValueError, match="Unknown GDS"):
        gds_context.get_l1_gds_context(owner)
    for name in ("buffer_unregister", "stream_unregister", "slab_close", "close"):
        assert getattr(native, f"graid_l1_{name}").call_count == (
            2 if name == step else 1
        )


def test_failed_setup_cleanup_is_retryable(native: Mock) -> None:
    """Failed geometry validation cannot orphan a busy slab during rollback."""
    owner = 7102
    config = GdsL1Config("/dev/gdg0n1", 8192, backend="graid")
    native.graid_l1_slab_stripe_bytes.return_value = 0
    native.graid_l1_slab_close.side_effect = [-errno.EBUSY, 0]
    try:
        with pytest.raises(OSError) as exc:
            gds_context.initialize_l1_gds_context(owner, config)
        assert exc.value.errno == errno.EBUSY
        with pytest.raises(ValueError, match="one GDS"):
            gds_context.initialize_l1_gds_context(owner + 1, config)
    finally:
        gds_context.close_l1_gds_context(owner)
    assert native.graid_l1_slab_close.call_count == 2
    native.graid_l1_close.assert_called_once()
