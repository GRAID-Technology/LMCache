# SPDX-License-Identifier: Apache-2.0
"""Windowed GDS transfers preserve logical bytes across bounded DMA slots."""

# Standard
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from threading import Barrier, Event
from types import SimpleNamespace
from unittest.mock import Mock
import ctypes

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.gpu_connector import gds_context
from lmcache.v1.gpu_connector.gds_backends.base import GDSBackend, Submission
from lmcache.v1.gpu_connector.gds_context import GDSContext, SlabDirection
from lmcache.v1.memory_management import GDSMemoryObject


class RankWorkspace(torch.Tensor):
    """Report a rank device while running tensor copies on CPU in software tests."""

    rank_device: torch.device

    @property
    def device(self) -> torch.device:
        """Return the externally selected rank's accelerator identity."""
        return self.rank_device


@pytest.fixture
def windowed(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> Iterator[SimpleNamespace]:
    """Use CPU byte tensors and a native-style memory DMA for contract tests."""
    backend = Mock(spec=GDSBackend)
    backend.name = "test"
    backend.configure_foreground_write_policy = Mock()
    backend.uses_windowed_transfers = True
    backend.restore_device = torch.device("cpu")
    backend.foreground_transfer_alignment = 12288
    backend.allocate_staging_buffer.side_effect = lambda n, d: torch.empty(
        n, dtype=torch.uint8, device=d
    )
    backend.allocate_foreground_staging_buffer = Mock(
        side_effect=lambda n, d: torch.empty(n // 12288 * 12288, dtype=torch.uint8)
    )
    backend.allocate_foreground_staging_group.side_effect = lambda n, d, c: (
        GDSBackend.allocate_foreground_staging_group(backend, n, d, c)
    )
    handle = Mock(path="fake")
    backend.open_slab.return_value = handle
    context = GDSContext(backend)
    context.initialize(
        SimpleNamespace(
            size_in_bytes=64 << 20,
            file_location="fake",
            use_direct_io=True,
            migration_write_mode="off",
            foreground_write_policy="producer_only",
            write_windows_per_rank=getattr(request, "param", 1),
        )
    )
    monkeypatch.setattr(gds_context.platform_stream, "current_stream", lambda d: 7)
    monkeypatch.setattr(gds_context.platform_stream, "stream_handle", lambda d, s: s)
    monkeypatch.setattr(
        gds_context.platform_stream, "stream_context", lambda d, s: nullcontext()
    )
    synchronized: list[torch.device] = []
    monkeypatch.setattr(
        gds_context.platform_stream,
        "synchronize_stream",
        lambda d, s: synchronized.append(d),
    )
    monkeypatch.setattr(
        gds_context.platform_stream, "synchronize_device", lambda d: None
    )
    storage = bytearray(64 << 20)
    operations: list[tuple[str, int, int]] = []
    settings = SimpleNamespace(fail_offset=None, before_write=lambda: None)

    def transfer(
        kind: str, base: int, size: int, offset: int, buf_offset: int, stream: int
    ) -> Submission:
        operations.append((kind, offset, size))
        if kind == "read":
            ctypes.memmove(
                base + buf_offset, bytes(storage[offset : offset + size]), size
            )
        else:
            settings.before_write()
            storage[offset : offset + size] = ctypes.string_at(base + buf_offset, size)
        submission = Submission(size, offset, buf_offset)
        submission.result.value = (
            size if offset != settings.fail_offset else size - 4096
        )
        return submission

    handle.read_async.side_effect = lambda *args: transfer("read", *args)
    handle.write_async.side_effect = lambda *args: transfer("write", *args)
    yield SimpleNamespace(
        context=context,
        backend=backend,
        handle=handle,
        storage=storage,
        operations=operations,
        settings=settings,
        synchronized=synchronized,
    )
    context.close()


@pytest.mark.parametrize("fail", [False, True])
@pytest.mark.parametrize("windowed", [2], indirect=True)
def test_one_producer_pipelines_and_drains_distinct_windows(
    windowed: SimpleNamespace, fail: bool
) -> None:
    """Two sub-writes can overlap and both drain before returning or raising."""
    nbytes = 12288
    windowed.backend.allocate_foreground_staging_buffer.side_effect = lambda n, d: (
        torch.empty(nbytes, dtype=torch.uint8)
    )
    both_submitted = Barrier(2, timeout=3)
    windowed.settings.before_write = both_submitted.wait
    windowed.settings.fail_offset = 0 if fail else None
    source = torch.cat([torch.full((nbytes,), i, dtype=torch.uint8) for i in (3, 7)])
    obj = slab_object(2 * nbytes, 2 * nbytes)
    if fail:
        with pytest.raises(OSError, match="completed.*expected"):
            windowed.context.transfer_async(obj, source, SlabDirection.WRITE)
    else:
        windowed.context.transfer_async(obj, source, SlabDirection.WRITE).validate()
    assert windowed.storage[nbytes : 2 * nbytes] == b"\x07" * nbytes
    assert windowed.backend.allocate_foreground_staging_buffer.call_count == 2
    pointers = {call.args[0] for call in windowed.handle.write_async.call_args_list}
    assert len(pointers) == 2


def slab_object(logical: int, physical: int, offset: int = 0) -> GDSMemoryObject:
    """Describe the externally allocated logical and padded slab extents."""
    obj = Mock(spec=GDSMemoryObject)
    obj.get_size.return_value = logical
    obj.get_physical_size.return_value = physical
    obj.slab_offset = offset
    return obj


@pytest.mark.parametrize("ranks", [1, 2, 4, 8])
def test_restore_large_padded_objects_reuses_bounded_read_pool(
    windowed: SimpleNamespace, ranks: int
) -> None:
    """All rank workspaces receive logical bytes, including a partial final page."""
    nbytes = (16 << 20) + 17
    physical = (nbytes + 12287) // 12288 * 12288
    windowed.storage[:physical] = b"\x63" * physical
    for rank in range(ranks):
        workspace = torch.empty(nbytes, dtype=torch.uint8).as_subclass(RankWorkspace)
        workspace.rank_device = torch.device("cuda", rank)
        windowed.context.transfer_async(
            slab_object(nbytes, physical), workspace, SlabDirection.READ
        ).validate()
        assert torch.all(workspace.as_subclass(torch.Tensor) == 0x63)
        assert windowed.synchronized[-1] == torch.device("cuda", rank)
    assert windowed.backend.allocate_staging_buffer.call_count == 1
    assert all(
        size <= 16 << 20 and size % 4096 == 0 for _, _, size in windowed.operations
    )


def test_failed_later_read_never_copies_its_bytes(windowed: SimpleNamespace) -> None:
    """A later short read raises before its bytes enter the rank workspace."""
    nbytes = (16 << 20) + 4096
    windowed.settings.fail_offset = 16 << 20
    workspace = torch.full((nbytes,), 0xAA, dtype=torch.uint8)
    with pytest.raises(OSError, match="completed.*expected"):
        windowed.context.transfer_async(
            slab_object(nbytes, nbytes), workspace, SlabDirection.READ
        )
    assert torch.all(workspace[-4096:] == 0xAA)


def test_foreground_write_zeroes_padding_and_splits_complete_stripes(
    windowed: SimpleNamespace,
) -> None:
    """A large GPU-originated object writes whole stripes and initialized padding."""
    nbytes = (16 << 20) + 17
    physical = (nbytes + 12287) // 12288 * 12288
    source = torch.full((nbytes,), 0x49, dtype=torch.uint8)
    windowed.context.transfer_async(
        slab_object(nbytes, physical), source, SlabDirection.WRITE
    ).validate()
    assert windowed.storage[:nbytes] == b"\x49" * nbytes
    assert windowed.storage[nbytes:physical] == bytes(physical - nbytes)
    assert all(
        offset % 12288 == size % 12288 == 0 for _, offset, size in windowed.operations
    )
    assert len(windowed.operations) == 2


def test_two_producers_write_concurrently_without_overwriting_windows(
    windowed: SimpleNamespace,
) -> None:
    """Both ranks reach the backend before either completes its write."""
    nbytes = 12288
    both_submitted = Barrier(2, timeout=3)
    windowed.settings.before_write = both_submitted.wait

    def store(rank: int) -> None:
        source = torch.full((nbytes,), 0x49 + rank, dtype=torch.uint8).as_subclass(
            RankWorkspace
        )
        source.rank_device = torch.device("cuda", rank)
        obj = slab_object(nbytes, nbytes, rank * nbytes)
        windowed.context.transfer_async(obj, source, SlabDirection.WRITE).validate()

    with ThreadPoolExecutor(max_workers=2) as pool:
        stores = [pool.submit(store, rank) for rank in range(2)]
        for store_future in stores:
            store_future.result(timeout=5)

    assert windowed.backend.allocate_foreground_staging_buffer.call_count == 2
    assert windowed.storage[: 2 * nbytes] == b"\x49" * nbytes + b"\x4a" * nbytes


def test_close_drains_an_active_window_before_releasing_it(
    windowed: SimpleNamespace,
) -> None:
    """Shutdown waits for the active writer before closing its slab."""
    submitted, release, closing = Event(), Event(), Event()

    def wait_for_release() -> None:
        submitted.set()
        assert release.wait(timeout=5)

    def close() -> None:
        closing.set()
        windowed.context.close()

    windowed.settings.before_write = wait_for_release
    obj = slab_object(12288, 12288)
    source = torch.full((12288,), 0x49, dtype=torch.uint8)
    with ThreadPoolExecutor(max_workers=2) as pool:
        write = pool.submit(
            windowed.context.transfer_async, obj, source, SlabDirection.WRITE
        )
        try:
            assert submitted.wait(timeout=3)
            shutdown = pool.submit(close)
            assert closing.wait(timeout=3)
            with pytest.raises(TimeoutError):
                shutdown.result(timeout=0.1)
            windowed.handle.close.assert_not_called()
        finally:
            release.set()
        write.result(timeout=3).validate()
        shutdown.result(timeout=3)

    windowed.handle.close.assert_called_once()


def test_restore_registers_new_stream_for_existing_controller_window(
    windowed: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A shared controller slot works for ranks served on different CUDA streams."""
    stream = 7
    monkeypatch.setattr(gds_context.platform_stream, "current_stream", lambda d: stream)
    obj = slab_object(4096, 12288)
    workspace = torch.empty(4096, dtype=torch.uint8)
    for stream in (7, 8):
        windowed.context.transfer_async(obj, workspace, SlabDirection.READ).validate()
    assert [
        call.args[0] for call in windowed.backend.register_stream.call_args_list
    ] == [7, 8]
    assert windowed.backend.allocate_staging_buffer.call_count == 1


def test_uncertain_windowed_write_quarantines_foreground_and_host_io(
    windowed: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A destination with uncertain I/O must remain inaccessible through both paths."""
    obj = slab_object(4096, 12288)
    workspace = torch.full((4096,), 0x49, dtype=torch.uint8)

    def fail_sync(device: torch.device, stream: int) -> None:
        raise RuntimeError("device lost")

    monkeypatch.setattr(gds_context.platform_stream, "synchronize_stream", fail_sync)
    with pytest.raises(RuntimeError, match="uncertain"):
        windowed.context.transfer_async(obj, workspace, SlabDirection.WRITE)
    with pytest.raises(OSError, match="quarantined"):
        windowed.context.transfer_async(obj, workspace, SlabDirection.READ)
    with memoryview(bytearray(4096)) as source:
        with pytest.raises(OSError, match="quarantined"):
            windowed.context.write_from_host(obj, source)
