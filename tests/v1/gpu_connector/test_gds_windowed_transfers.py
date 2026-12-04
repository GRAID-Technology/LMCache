# SPDX-License-Identifier: Apache-2.0
"""Windowed GDS transfers preserve logical bytes across bounded DMA slots."""

# Standard
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from itertools import count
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
    backend.uses_windowed_transfers = True
    backend.concurrent_write_windows = getattr(request, "param", 1)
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
            backend_config=None,
        )
    )
    current_streams: ContextVar[dict[torch.device, int]] = ContextVar("current_streams")

    @contextmanager
    def stream_context(device: torch.device, stream: int) -> Iterator[None]:
        token = current_streams.set({**current_streams.get({}), device: stream})
        try:
            yield
        finally:
            current_streams.reset(token)

    stream_ids = count(1000)
    monkeypatch.setattr(
        gds_context,
        "torch_dev",
        SimpleNamespace(Stream=lambda device: next(stream_ids)),
    )
    monkeypatch.setattr(
        gds_context.platform_stream,
        "current_stream",
        lambda d: current_streams.get({}).get(d, 7),
    )
    monkeypatch.setattr(gds_context.platform_stream, "stream_handle", lambda d, s: s)
    monkeypatch.setattr(gds_context.platform_stream, "stream_context", stream_context)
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
    settings = SimpleNamespace(
        fail_offset=None, before_read=lambda: None, before_write=lambda: None
    )

    def transfer(
        kind: str, base: int, size: int, offset: int, buf_offset: int, stream: int
    ) -> Submission:
        operations.append((kind, offset, size))
        if kind == "read":
            settings.before_read()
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

    handle.read_window.side_effect = lambda *args: transfer("read", *args)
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
def test_restore_large_padded_objects_reuses_one_read_window_per_rank(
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
    assert windowed.backend.allocate_staging_buffer.call_count == ranks
    assert all(
        call.args == (16 << 20, torch.device("cpu"))
        for call in windowed.backend.allocate_staging_buffer.call_args_list
    )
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


@pytest.mark.parametrize("direction", [SlabDirection.READ, SlabDirection.WRITE])
def test_close_drains_an_active_window_before_releasing_it(
    windowed: SimpleNamespace, direction: SlabDirection
) -> None:
    """Shutdown waits for an active transfer before freeing registered staging."""
    submitted, release, closing = Event(), Event(), Event()

    def wait_for_release() -> None:
        submitted.set()
        assert release.wait(timeout=5)

    def close() -> None:
        closing.set()
        windowed.context.close()

    if direction is SlabDirection.READ:
        windowed.settings.before_read = wait_for_release
    else:
        windowed.settings.before_write = wait_for_release
    obj = slab_object(12288, 12288)
    source = torch.full((12288,), 0x49, dtype=torch.uint8)
    with ThreadPoolExecutor(max_workers=2) as pool:
        transfer = pool.submit(windowed.context.transfer_async, obj, source, direction)
        try:
            assert submitted.wait(timeout=3)
            shutdown = pool.submit(close)
            assert closing.wait(timeout=3)
            with pytest.raises(TimeoutError):
                shutdown.result(timeout=0.1)
            windowed.handle.close.assert_not_called()
            windowed.backend.deregister_buffer.assert_not_called()
        finally:
            release.set()
        transfer.result(timeout=3).validate()
        shutdown.result(timeout=3)

    windowed.handle.close.assert_called_once()
    windowed.backend.deregister_buffer.assert_called_once()


def test_rank_reuses_its_read_window_across_caller_streams(
    windowed: SimpleNamespace,
) -> None:
    """The native read uses a retained controller stream for its rank."""
    obj = slab_object(4096, 12288)
    workspace = torch.empty(4096, dtype=torch.uint8)
    for stream in (7, 8):
        with gds_context.platform_stream.stream_context(workspace.device, stream):
            windowed.context.transfer_async(
                obj, workspace, SlabDirection.READ
            ).validate()
    first, second = windowed.handle.read_window.call_args_list
    assert first.args[0] == second.args[0]
    assert first.args[-1] == second.args[-1]
    assert first.args[-1] not in (7, 8)
    windowed.backend.register_stream.assert_called_once_with(first.args[-1])
    assert windowed.backend.allocate_staging_buffer.call_count == 1


def test_two_ranks_restore_concurrently_into_separate_windows(
    windowed: SimpleNamespace,
) -> None:
    """Both readers can reach storage concurrently and receive their own data."""
    nbytes = 4096
    for rank in range(2):
        windowed.storage[rank * nbytes : (rank + 1) * nbytes] = (
            bytes([0x49 + rank]) * nbytes
        )
    both_submitted = Barrier(2, timeout=3)
    windowed.settings.before_read = both_submitted.wait

    def restore(rank: int) -> None:
        workspace = torch.empty(nbytes, dtype=torch.uint8).as_subclass(RankWorkspace)
        workspace.rank_device = torch.device("cuda", rank)
        obj = slab_object(nbytes, nbytes, rank * nbytes)
        windowed.context.transfer_async(obj, workspace, SlabDirection.READ).validate()
        assert torch.all(workspace.as_subclass(torch.Tensor) == 0x49 + rank)

    with ThreadPoolExecutor(max_workers=2) as pool:
        restores = [pool.submit(restore, rank) for rank in range(2)]
        for restore_future in restores:
            restore_future.result(timeout=5)

    calls = windowed.handle.read_window.call_args_list
    assert len({call.args[0] for call in calls}) == 2
    assert len({call.args[-1] for call in calls}) == 2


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
