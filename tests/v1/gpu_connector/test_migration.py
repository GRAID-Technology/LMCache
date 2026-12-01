# SPDX-License-Identifier: Apache-2.0
"""Public bounded migration-copy contracts using CPU-backed platform services."""

# Standard
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock
import threading
import weakref

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.distributed.internal_api import MigrationCopyUncertainError
from lmcache.v1.gpu_connector import gpu_ops, migration
from lmcache.v1.gpu_connector.gds_backends.base import (
    GDSUncertainCompletionError,
    Submission,
)
from lmcache.v1.gpu_connector.gds_context import (
    GDSCompletion,
    GDSContext,
    SlabDirection,
)
from lmcache.v1.memory_allocators.lazy_memory_allocator import LazyMemoryAllocator
from lmcache.v1.memory_management import (
    GDSMemoryObject,
    MemoryObjMetadata,
    TensorMemoryObj,
)


class _Context(GDSContext):
    """Model SDK writes and deferred byte receipts without replacing the provider."""

    def __init__(self) -> None:
        super().__init__()
        self.initialized = True
        self.writes: list[tuple[int, torch.Tensor]] = []
        self.registrations: list[int] = []
        self.deregistrations: list[int] = []
        self.completed = threading.Event()
        self.completed.set()
        self.submitted = threading.Event()
        self.submit_error: RuntimeError | None = None
        self.query_error: RuntimeError | None = None
        self.result_bytes: int | None = None
        self.event_hook = lambda: None
        self.timeline: list[str] = []
        self.in_stream = False

    def register_gpu_buffer(self, buffer: torch.Tensor) -> None:
        assert self.in_stream
        self.registrations.append(buffer.nbytes)
        assert buffer.data_ptr() % 4096 == 0

    def deregister_gpu_buffer(self, buffer: torch.Tensor) -> None:
        assert self.in_stream
        self.deregistrations.append(buffer.nbytes)

    def transfer_async(
        self,
        memory_obj: GDSMemoryObject,
        gpu_buffer: torch.Tensor,
        direction: SlabDirection,
        *,
        for_migration: bool,
    ) -> GDSCompletion:
        assert self.in_stream
        assert direction == SlabDirection.WRITE
        assert for_migration
        assert memory_obj.get_l1_manager() == 7
        self.timeline.append("write")
        if self.submit_error is not None:
            raise self.submit_error
        self.writes.append((memory_obj.slab_offset, gpu_buffer.clone()))
        self.submitted.set()
        submission = Submission(gpu_buffer.nbytes, memory_obj.slab_offset, 0)
        submission.result.value = (
            gpu_buffer.nbytes if self.result_bytes is None else self.result_bytes
        )
        return GDSCompletion(((submission, gpu_buffer.nbytes),))


class _Event:
    def __init__(self, context: _Context) -> None:
        self.context = context

    def is_complete(self) -> bool:
        if self.context.query_error is not None:
            raise self.context.query_error
        self.context.event_hook()
        return self.context.completed.is_set()


@pytest.fixture
def context(monkeypatch: pytest.MonkeyPatch) -> Iterator[_Context]:
    """Supply CPU tensors and observable platform stream/event boundaries."""
    context = _Context()
    stream = object()
    real_empty = torch.empty
    real_validate = GDSCompletion.validate

    def allocate(
        size: int, *, dtype: torch.dtype, device: torch.device
    ) -> torch.Tensor:
        assert device == torch.device("cpu")
        return real_empty(size, dtype=dtype)

    def validate(receipt: GDSCompletion) -> None:
        context.timeline.append("validate")
        real_validate(receipt)

    @contextmanager
    def select_stream(device: object, selected: object) -> Iterator[None]:
        assert device == torch.device("cpu")
        assert selected is stream
        context.in_stream = True
        try:
            yield
        finally:
            context.in_stream = False

    monkeypatch.setattr(migration.torch, "empty", allocate)
    monkeypatch.setattr(
        migration.platform_stream, "create_background_stream", lambda device: stream
    )
    monkeypatch.setattr(
        migration.platform_stream,
        "stream_context",
        select_stream,
    )
    monkeypatch.setattr(
        migration.platform_stream,
        "record_completion_event",
        lambda device, selected: _Event(context),
    )
    monkeypatch.setattr(migration, "get_l1_gds_context", lambda owner: context)
    monkeypatch.setattr(GDSCompletion, "validate", validate)
    yield context


def _objects(size: int) -> tuple[TensorMemoryObj, GDSMemoryObject]:
    """Build actual byte-object metadata with aligned physical allocation sizes."""
    physical = ((size + 4095) // 4096) * 4096
    source = TensorMemoryObj(
        torch.full((size,), 37, dtype=torch.uint8),
        MemoryObjMetadata(
            torch.Size([size]),
            torch.uint8,
            0,
            physical,
            1,
            shapes=[torch.Size([size])],
            dtypes=[torch.uint8],
        ),
        parent_allocator=None,
    )
    destination = GDSMemoryObject(
        MemoryObjMetadata(
            torch.Size([size]),
            torch.uint8,
            8192,
            physical,
            1,
            shapes=[torch.Size([size])],
            dtypes=[torch.uint8],
        )
    )
    destination.set_l1_manager(7)
    return source, destination


def test_copy_larger_than_staging_preserves_offsets_and_validates_before_reuse(
    context: _Context,
) -> None:
    """More than 16 MiB moves in bounded chunks while retaining logical bytes."""
    size = 16 * 1024 * 1024 + 8192
    source, destination = _objects(size)
    source.raw_data[16 * 1024 * 1024 :].fill_(82)
    provider = migration.GDSMigrationCopyProvider(torch.device("cpu"))
    provider.copy(source, destination)
    assert torch.equal(
        torch.cat([payload for _offset, payload in context.writes]), source.raw_data
    )
    assert context.writes[0][0] == destination.slab_offset
    assert context.writes[1][0] == destination.slab_offset + context.writes[0][1].nbytes
    assert all(
        payload.nbytes <= 16 * 1024 * 1024 for _offset, payload in context.writes
    )
    assert context.timeline == ["write", "validate", "write", "validate"]
    status = provider.report_status()
    assert status["validated_bytes"] == size
    assert status["staging_allocated_bytes"] == 16 * 1024 * 1024
    provider.close()
    assert len(context.deregistrations) == 1
    assert provider.report_status()["staging_allocated_bytes"] == 0


def test_unaligned_logical_object_is_rejected_before_dma(context: _Context) -> None:
    """Demotion cannot create an object whose existing GDS demand read would fail."""
    source, destination = _objects(4097)
    provider = migration.GDSMigrationCopyProvider(torch.device("cpu"))
    with pytest.raises(ValueError, match="4096"):
        provider.copy(source, destination)
    assert context.writes == []
    assert context.registrations == []
    provider.close()


def test_operation_chunks_at_the_backends_usable_capacity(
    context: _Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A backend that reserves space for parity must still copy every data byte."""
    allocate = context.allocate_staging_buffer

    def allocate_with_sidecar(
        nbytes: int, device: torch.device, *, for_migration: bool = False
    ) -> torch.Tensor:
        assert for_migration
        return allocate(min(nbytes, 14 << 20), device, for_migration=True)

    monkeypatch.setattr(context, "allocate_staging_buffer", allocate_with_sidecar)
    size = 24 << 20
    source, destination = _objects(size)
    provider = migration.GDSMigrationCopyProvider(torch.device("cpu"))
    try:
        provider.copy(source, destination)
        (first_offset, first), (second_offset, second) = context.writes
        assert first_offset == destination.slab_offset
        assert second_offset == first_offset + first.nbytes
        assert first.nbytes + second.nbytes == size
        assert provider.report_status()["validated_bytes"] == size
    finally:
        provider.close()


@pytest.mark.parametrize("result", [-5, 4095])
def test_terminal_negative_or_short_receipt_allows_safe_rollback(
    context: _Context, result: int
) -> None:
    source, destination = _objects(4096)
    context.result_bytes = result
    provider = migration.GDSMigrationCopyProvider(torch.device("cpu"))
    with pytest.raises(OSError, match="completed"):
        provider.copy(source, destination)
    assert provider.report_status()["copy_active"] is False
    assert provider.report_status()["quarantine_reason"] == ""
    provider.close()
    assert len(context.deregistrations) == 1


def test_failed_descriptor_drain_retains_the_active_copy_after_stream_completion(
    context: _Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A terminal CUDA event does not prove that an ambiguous DMA lease drained."""
    validate_receipt = GDSCompletion.validate

    def validate(receipt: GDSCompletion) -> None:
        if len(context.writes) == 2:
            raise GDSUncertainCompletionError("descriptor drain failed")
        validate_receipt(receipt)

    monkeypatch.setattr(GDSCompletion, "validate", validate)
    source, destination = _objects(24 << 20)
    provider = migration.GDSMigrationCopyProvider(torch.device("cpu"))
    with pytest.raises(MigrationCopyUncertainError, match="descriptor drain"):
        provider.copy(source, destination)
    assert provider.report_status()["copy_active"] is True
    assert provider.report_status()["quarantine_reason"]
    with pytest.raises(MigrationCopyUncertainError):
        provider.close()
    assert context.deregistrations == []


@pytest.mark.parametrize("failure", ["submit", "event", "timeout"])
def test_unknown_completion_retains_objects_staging_and_refuses_close(
    context: _Context, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    source, destination = _objects(4096)
    if failure == "submit":
        context.submit_error = RuntimeError("stream submission failed")
    elif failure == "event":
        context.query_error = RuntimeError("cannot query stream")
    else:
        now = [100.0]
        context.completed.clear()
        context.event_hook = lambda: now.__setitem__(0, 200.0)
        monkeypatch.setattr(
            migration,
            "time",
            SimpleNamespace(monotonic=lambda: now[0], sleep=lambda _: None),
        )
    source_ref, destination_ref = weakref.ref(source), weakref.ref(destination)
    provider = migration.GDSMigrationCopyProvider(torch.device("cpu"))
    with pytest.raises(MigrationCopyUncertainError):
        provider.copy(source, destination)
    del source, destination
    assert source_ref() is not None and destination_ref() is not None
    assert provider.report_status()["copy_active"] is True
    assert provider.report_status()["quarantine_reason"]
    assert provider.report_status()["staging_allocated_bytes"] == 16 * 1024 * 1024
    with pytest.raises(MigrationCopyUncertainError):
        provider.close()
    assert context.deregistrations == []


def test_close_waits_for_copy_terminal_proof(context: _Context) -> None:
    source, destination = _objects(4096)
    provider = migration.GDSMigrationCopyProvider(torch.device("cpu"))
    context.completed.clear()
    with ThreadPoolExecutor(max_workers=2) as workers:
        copying = workers.submit(provider.copy, source, destination)
        assert context.submitted.wait(1)
        closing = workers.submit(provider.close)
        assert provider.report_status()["copy_active"] is True
        assert not closing.done()
        context.completed.set()
        copying.result(timeout=1)
        closing.result(timeout=1)
    assert len(context.deregistrations) == 1


def test_two_copies_share_only_one_staging_operation(context: _Context) -> None:
    source, destination = _objects(4096)
    provider = migration.GDSMigrationCopyProvider(torch.device("cpu"))
    context.completed.clear()
    with ThreadPoolExecutor(max_workers=2) as workers:
        first = workers.submit(provider.copy, source, destination)
        assert context.submitted.wait(1)
        second = workers.submit(provider.copy, source, destination)
        assert not second.done()
        assert len(context.writes) == 1
        context.completed.set()
        first.result(timeout=1)
        second.result(timeout=1)
    assert len(context.registrations) == 1
    assert provider.report_status()["validated_bytes"] == 8192
    provider.close()


@pytest.mark.parametrize("offset", [2048, 16 * 1024 * 1024 + 2048])
def test_lazy_ram_slice_preserves_offsets_across_pin_region(
    monkeypatch: pytest.MonkeyPatch,
    offset: int,
) -> None:
    """The shared helper forwards byte offset and lazy arena offset to DeviceOps."""
    source, _destination = _objects(offset + 8192)
    calls: list[tuple[int, int, int, object, int, int]] = []
    source.meta.address = LazyMemoryAllocator.PIN_CHUNK_SIZE - offset - 2048
    # Only allocator classification is replaced; offsets go through the public helper.
    lazy = MagicMock(spec=LazyMemoryAllocator)
    monkeypatch.setattr(TensorMemoryObj, "parent", lambda self: lazy)

    def record_copy(
        dst: int,
        src: int,
        size: int,
        direction: object,
        host_offset: int,
        pin_size: int,
    ) -> None:
        calls.append((dst, src, size, direction, host_offset, pin_size))

    monkeypatch.setattr(gpu_ops.device_ops, "lmcache_memcpy_async", record_copy)
    destination = torch.zeros(8192, dtype=torch.uint8)
    gpu_ops.lmcache_memcpy_slice_async_h2d(source, destination, offset)
    assert len(calls) == 1
    assert calls[0][1] == source.data_ptr + offset
    assert calls[0][4] == LazyMemoryAllocator.PIN_CHUNK_SIZE - 2048
    assert calls[0][4] + calls[0][2] > LazyMemoryAllocator.PIN_CHUNK_SIZE
    assert calls[0][5] == LazyMemoryAllocator.PIN_CHUNK_SIZE


def test_unexpected_stream_failure_still_retains_shutdown_resources(
    context: _Context,
) -> None:
    """Unexpected platform errors cannot silently clear an issued copy's lifetime."""
    source, destination = _objects(4096)
    provider = migration.GDSMigrationCopyProvider(torch.device("cpu"))

    def unknown_event_state() -> None:
        raise KeyError("platform lost event state")

    context.event_hook = unknown_event_state
    with pytest.raises(KeyError, match="event state"):
        provider.copy(source, destination)
    assert provider.report_status()["copy_active"] is True
    assert provider.report_status()["quarantine_reason"]
    with pytest.raises(MigrationCopyUncertainError):
        provider.close()
    assert context.deregistrations == []
