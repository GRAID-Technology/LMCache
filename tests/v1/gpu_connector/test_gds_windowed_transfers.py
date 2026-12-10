# SPDX-License-Identifier: Apache-2.0
"""Windowed GDS transfers preserve logical bytes across bounded DMA slots."""

# Standard
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from itertools import count
from threading import Barrier, Event, Lock
from types import SimpleNamespace
from typing import Literal
from unittest.mock import Mock
import ctypes
import errno
import sys

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.common.group_view import EngineGroupInfo
from lmcache.v1.gpu_connector import gds_context, gpu_ops
from lmcache.v1.gpu_connector.gds_backends.base import (
    GDSBackend,
    GDSUncertainCompletionError,
    PeerReadState,
    ReadSegment,
    Submission,
)
from lmcache.v1.gpu_connector.gds_context import GDSContext, SlabDirection
from lmcache.v1.memory_management import GDSMemoryObject
from lmcache.v1.multiprocess.object_group_transfer import nvme_dma, staged
from lmcache.v1.multiprocess.object_group_transfer.nvme_dma import NvmeDmaEngine
from lmcache.v1.platform.devices.cuda import cache_context
import lmcache.lmcache_native as lmcache_native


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
    write_windows, read_windows, *budget = getattr(request, "param", (1, 1))
    backend.read_max_bytes_in_flight = budget[0] if budget else 0
    backend.direct_read_max_bytes_in_flight = budget[1] if len(budget) > 1 else 0
    backend.requires_registered_read_workspace = False
    backend.concurrent_write_windows = write_windows
    backend.restore_device = torch.device("cpu")
    backend.direct_read_workspace_limit = 30 << 20
    backend.supports_direct_read_workspace = Mock(
        side_effect=lambda device: device == backend.restore_device
    )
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
    handle.concurrent_read_windows = read_windows
    handle.supports_read_batch = False
    handle.peer_read_state.return_value = None
    handle.prepare_peer_read_workspace.return_value = False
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


@pytest.fixture
def strict_rank(
    windowed: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> SimpleNamespace:
    """Run the worker's public cache-context API with CPU tensors and fake DMA."""
    windowed.backend.requires_registered_read_workspace = True
    windowed.backend.read_workspace_bytes = 8192
    monkeypatch.setattr(gds_context, "get_gds_context", lambda: windowed.context)
    monkeypatch.setattr(nvme_dma, "get_l1_gds_context", lambda owner: windowed.context)
    stream = SimpleNamespace(cuda_stream=7, synchronize=lambda: None)
    monkeypatch.setattr(
        cache_context,
        "torch_dev",
        SimpleNamespace(
            Stream=lambda device: stream,
            stream=lambda s: gds_context.platform_stream.stream_context(
                torch.device("cpu"), s.cuda_stream
            ),
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "cupy",
        SimpleNamespace(
            cuda=SimpleNamespace(
                ExternalStream=lambda *args: SimpleNamespace(
                    launch_host_func=lambda *args: None
                )
            )
        ),
    )
    return windowed


def register_strict_rank(
    *, chunk_tokens: int = 32, sliding_window: bool = False
) -> cache_context.GPUCacheContext:
    """Register 128 bytes per token with a 32-token sliding window if enabled."""
    kv = torch.empty((2, 16, 16, 1, 32), dtype=torch.float16)
    wrapper = Mock()
    wrapper.to_tensor.return_value = kv
    return cache_context.GPUCacheContext(
        [wrapper],
        lmcache_tokens_per_chunk=chunk_tokens,
        layout_hints={"kv_layout": "NHD"},
        engine_group_infos=(
            [EngineGroupInfo(0, (0,), tokens_per_block=16, sw_size_tokens=32)]
            if sliding_window
            else []
        ),
    )


@pytest.mark.parametrize("windowed", [(1, 2)], indirect=True)
@pytest.mark.parametrize("failure", ["ineligible", "native", "full", "unfull"])
def test_strict_gds_rejects_worker_startup(
    strict_rank: SimpleNamespace,
    failure: Literal["ineligible", "native", "full", "unfull"],
) -> None:
    """A rank is rejected if direct DMA or the largest aligned object cannot fit."""
    if failure == "ineligible":
        strict_rank.backend.supports_direct_read_workspace.return_value = False
        strict_rank.backend.supports_direct_read_workspace.side_effect = None
    elif failure == "native":
        strict_rank.backend.register_buffer.side_effect = OSError("pin failed")
    else:
        strict_rank.backend.read_workspace_bytes = 4096
    with pytest.raises((OSError, ValueError), match="workspace|pin failed"):
        register_strict_rank(
            chunk_tokens=64 if failure in ("full", "unfull") else 32,
            sliding_window=failure == "unfull",
        )
    if failure == "native":
        strict_rank.backend.release_staging_buffer.assert_called_once()


@pytest.mark.parametrize("windowed", [(1, 2, 8192, 8192)], indirect=True)
@pytest.mark.parametrize("aio", [False, True])
def test_strict_gds_worker_batches_larger_restore(
    strict_rank: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, aio: bool
) -> None:
    """A five-object restore batches two per DMA and drains scatter before reuse."""
    rank = register_strict_rank()
    size = 4096
    objects = [slab_object(size, size, index * size) for index in range(5)]
    for index, obj in enumerate(objects):
        obj.get_l1_manager.return_value = 1
        strict_rank.storage[index * size : (index + 1) * size] = bytes([index]) * size

    def native_read_batch(
        segments: Sequence[ReadSegment], stream: int
    ) -> list[Submission]:
        return [
            strict_rank.handle.read_window(
                segment.buf_base,
                segment.size,
                segment.file_offset,
                segment.buf_offset,
                stream,
            )
            for segment in segments
        ]

    strict_rank.handle.supports_read_batch = aio
    strict_rank.handle.read_batch.side_effect = native_read_batch

    pending_scatter: list[list[int]] = []
    observed: list[list[int]] = []

    def complete_scatter(device: torch.device, stream: object) -> None:
        while pending_scatter:
            pointers = pending_scatter.pop(0)
            observed.append(
                [ctypes.c_uint8.from_address(ptr).value for ptr in pointers]
            )

    def scatter(kv_pointers: torch.Tensor, buffers: list[int], *args: object) -> None:
        pending_scatter.append(buffers)

    monkeypatch.setattr(
        gds_context.platform_stream, "synchronize_stream", complete_scatter
    )
    monkeypatch.setattr(
        staged, "device_ops", SimpleNamespace(multi_layer_block_kv_transfer=scatter)
    )
    try:
        with nvme_dma.scope_direct_read_batch([], True) as batch:
            rank.transfer_object_group(
                [torch.arange(10)],
                objects,
                object_group_id=0,
                batch_size=rank.max_batch_size,
                skip_first_n_tokens=0,
                direction=lmcache_native.TransferDirection.H2D,
                transfer_key="strict-restore",
            )
            assert batch is not None
            batch.flush()
        complete_scatter(rank.device, rank.stream)
        assert observed == [[0, 1], [2, 3], [4]]
        if aio:
            assert [
                len(call.args[0])
                for call in strict_rank.handle.read_batch.call_args_list
            ] == [2, 2, 1]
        strict_rank.backend.allocate_staging_buffer.assert_called_once_with(
            8192, rank.device
        )
    finally:
        rank.close()


@pytest.mark.parametrize("windowed", [(1, 2, 8192)], indirect=True)
@pytest.mark.parametrize("prefetch", [False, True])
def test_strict_gds_rejects_unregistered_restore_destination(
    strict_rank: SimpleNamespace, prefetch: bool
) -> None:
    """Both restore entry points reject an unregistered buffer before any I/O."""
    obj = slab_object(4096, 4096)
    buffer = torch.empty(4096, dtype=torch.uint8)
    with pytest.raises(ValueError, match="registered"):
        if prefetch:
            strict_rank.context.prefetch_reads([(obj, buffer)])
        else:
            strict_rank.context.transfer_async(obj, buffer, SlabDirection.READ)
    strict_rank.handle.read_window.assert_not_called()
    strict_rank.backend.allocate_staging_buffer.assert_not_called()


@pytest.mark.parametrize("windowed", [(1, 2, 8192)], indirect=True)
def test_gds_read_cannot_bypass_workspace_requirement_for_migration(
    strict_rank: SimpleNamespace,
) -> None:
    """A general DMA registration is insufficient for a required rank workspace."""
    context = strict_rank.context
    buffer = torch.empty(4096, dtype=torch.uint8)
    context.register_gpu_buffer(buffer)
    try:
        with pytest.raises(ValueError, match="require a registered workspace"):
            context.transfer_async(
                slab_object(4096, 4096),
                buffer,
                SlabDirection.READ,
                for_migration=True,
            )
        strict_rank.handle.read_async.assert_not_called()
        strict_rank.handle.read_window.assert_not_called()
    finally:
        context.deregister_gpu_buffer(buffer)


@pytest.mark.parametrize("fail", [False, True])
@pytest.mark.parametrize("windowed", [(2, 1)], indirect=True)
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


@pytest.mark.parametrize("windowed", [(1, 2, 8192)], indirect=True)
@pytest.mark.parametrize("direct", [False, True])
@pytest.mark.parametrize("short_read", [False, True])
def test_nvme_stage_prefetches_multiple_objects_under_the_rank_budget(
    windowed: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    direct: bool,
    short_read: bool,
) -> None:
    """The regular batch entry point overlaps objects and drains a failed batch."""
    page = 4096
    logical = page - 17
    values = [0x24, 0x46, 0x68]
    objects = [slab_object(logical, page, n * page) for n in range(len(values))]
    for obj in objects:
        obj.get_l1_manager.return_value = 1
    for i, value in enumerate(values):
        windowed.storage[i * page : (i + 1) * page] = bytes([value]) * page
    context = windowed.context
    buffers = []
    for _ in objects:
        if direct:
            buffer = context.allocate_direct_read_workspace(
                logical, torch.device("cpu")
            )
            assert buffer is not None
        else:
            buffer = torch.empty(logical, dtype=torch.uint8)
        buffers.append(buffer)

    both_submitted = Barrier(2, timeout=3)
    lock = Lock()
    active = 0
    peak_bytes = 0
    offsets = []
    completed = []
    read = windowed.handle.read_window.side_effect

    def transfer(
        base: int, size: int, offset: int, buf_offset: int, stream: int
    ) -> Submission:
        nonlocal active, peak_bytes
        with lock:
            active += size
            peak_bytes = max(peak_bytes, active)
            offsets.append(offset)
        if offset < 2 * page:
            both_submitted.wait()
        try:
            return read(base, size, offset, buf_offset, stream)
        finally:
            with lock:
                active -= size
                completed.append(offset)

    if short_read:
        windowed.settings.fail_offset = 0
    windowed.handle.read_window.side_effect = transfer
    monkeypatch.setattr(
        "lmcache.v1.multiprocess.object_group_transfer.nvme_dma.get_l1_gds_context",
        lambda owner: context,
    )
    engine = NvmeDmaEngine()
    if short_read:
        with pytest.raises(OSError, match="completed.*expected"):
            engine.stage(objects, buffers, lmcache_native.TransferDirection.H2D)
        assert {0, page}.issubset(completed)
        assert active == 0
    else:
        receipts = engine.stage(objects, buffers, lmcache_native.TransferDirection.H2D)
        assert len(receipts) == len(objects)
        assert all(
            torch.all(buf == val) for buf, val in zip(buffers, values, strict=True)
        )
    assert peak_bytes == 2 * page


@pytest.mark.parametrize("windowed", [(1, 2, 4096)], indirect=True)
def test_nvme_stage_splits_one_object_larger_than_the_prefetch_budget(
    windowed: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A small budget also bounds reads of a lone object and its final padding."""
    page = 4096
    logical = page * 3 - 17
    windowed.storage[: page * 3] = b"\x6b" * (page * 3)
    workspace = torch.empty(logical, dtype=torch.uint8)
    monkeypatch.setattr(
        "lmcache.v1.multiprocess.object_group_transfer.nvme_dma.get_l1_gds_context",
        lambda owner: windowed.context,
    )
    receipts = NvmeDmaEngine().stage(
        [slab_object(logical, page * 3)],
        [workspace],
        lmcache_native.TransferDirection.H2D,
    )
    assert len(receipts) == 1
    receipts[0].validate()
    assert all(count == page for _, _, count in windowed.operations)
    assert [offset for _, offset, _ in windowed.operations] == [0, page, 2 * page]
    assert torch.all(workspace == 0x6B)


@pytest.mark.parametrize(
    "windowed", [(1, 2, 16 << 20), (1, 2, 64 << 20)], indirect=True
)
@pytest.mark.parametrize("direct", [False, True])
def test_read_prefetch_refills_on_completion_under_the_rank_cap(
    windowed: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, direct: bool
) -> None:
    """Refill after the second read while its earlier sibling still owns budget."""
    segment = 8 << 20
    device = torch.device("cpu")
    read = windowed.handle.read_window.side_effect
    first_pair = Barrier(2, timeout=3)
    third_started = Event()
    second_window = None
    active_bytes = peak_bytes = 0
    lock = Lock()
    objects = [slab_object(segment, segment, i * segment) for i in range(3)]
    workspaces = []
    for i, obj in enumerate(objects):
        obj.get_l1_manager.return_value = 1
        windowed.storage[i * segment : (i + 1) * segment] = bytes([i + 1]) * segment
        if direct:
            workspace = windowed.context.allocate_direct_read_workspace(segment, device)
            assert workspace is not None
        else:
            workspace = torch.empty(segment, dtype=torch.uint8)
        workspaces.append(workspace)

    def transfer(
        base: int, size: int, offset: int, buf_offset: int, stream: int
    ) -> Submission:
        nonlocal active_bytes, peak_bytes, second_window
        with lock:
            active_bytes += size
            peak_bytes = max(peak_bytes, active_bytes)
        try:
            if offset == 0:
                first_pair.wait()
                assert third_started.wait(3), "refill waited for the earlier read"
            elif offset == segment:
                second_window = base
                first_pair.wait()
            else:
                try:
                    if not direct:
                        assert base == second_window
                        assert windowed.synchronized == [device, device]
                finally:
                    third_started.set()
            return read(base, size, offset, buf_offset, stream)
        finally:
            with lock:
                active_bytes -= size

    windowed.handle.read_window.side_effect = transfer
    monkeypatch.setattr(
        "lmcache.v1.multiprocess.object_group_transfer.nvme_dma.get_l1_gds_context",
        lambda owner: windowed.context,
    )
    receipts = NvmeDmaEngine().stage(
        objects, workspaces, lmcache_native.TransferDirection.H2D
    )
    assert len(receipts) == 3
    for receipt in receipts:
        receipt.validate()
    assert peak_bytes == 2 * segment
    assert all(torch.all(buf == val) for val, buf in enumerate(workspaces, start=1))


@pytest.mark.parametrize("windowed", [(1, 2), (1, 2, 16 << 20)], indirect=True)
def test_restore_into_an_interior_workspace_slice(
    windowed: SimpleNamespace,
) -> None:
    """A slice spanning a native region boundary uses its original pin."""
    context = windowed.context
    pool = context.allocate_direct_read_workspace(20 << 20, torch.device("cpu"))
    assert pool is not None
    offset, length = (16 << 20) - 4096, 8192
    view = pool[offset : offset + length]
    windowed.storage[:length] = b"\x42" * length
    obj = slab_object(length, length)
    if windowed.backend.read_max_bytes_in_flight:
        (completion,) = context.prefetch_reads([(obj, view)])
    else:
        completion = context.transfer_async(obj, view, SlabDirection.READ)
    completion.validate()
    assert torch.all(view == 0x42)
    assert windowed.backend.allocate_staging_buffer.call_count == 1
    windowed.handle.peer_read_state.assert_not_called()
    context.release_direct_read_workspace(pool)


@pytest.mark.parametrize("short_read", [False, True])
@pytest.mark.parametrize("windowed", [(1, 2)], indirect=True)
def test_controller_restore_targets_the_registered_workspace(
    windowed: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, short_read: bool
) -> None:
    """Disjoint DMA segments overlap and target the padded workspace directly."""
    logical = (16 << 20) + 17
    extent = (16 << 20) + 4096
    windowed.storage[:extent] = b"\x76" * extent
    first_pair = Barrier(2, timeout=3)
    reads = count()

    def wait_for_overlap() -> None:
        if next(reads) < 2:
            first_pair.wait()

    windowed.settings.before_read = wait_for_overlap
    if short_read:
        windowed.settings.fail_offset = 0
    context = windowed.context
    workspace = context.allocate_direct_read_workspace(logical, torch.device("cpu"))
    assert workspace is not None and workspace.numel() == logical
    monkeypatch.setattr(gpu_ops, "get_l1_gds_context", lambda owner: context)
    obj = slab_object(logical, extent)

    if short_read:
        with pytest.raises(OSError, match="completed.*expected"):
            gpu_ops.lmcache_memcpy_async_h2d(obj, workspace)
    else:
        completion = gpu_ops.lmcache_memcpy_async_h2d(obj, workspace)
        assert completion is not None
        completion.validate()
        assert torch.all(workspace == 0x76)

    ranges = sorted(
        (base + buf_offset - workspace.data_ptr(), size, file_offset)
        for base, size, file_offset, buf_offset, _ in (
            call.args for call in windowed.handle.read_window.call_args_list
        )
    )
    expected = [(0, 8 << 20, 0), (8 << 20, 8 << 20, 8 << 20)]
    if not short_read:
        expected.append((16 << 20, 4096, 16 << 20))
    assert ranges == expected
    assert workspace[8 << 20].item() == 0x76
    assert windowed.backend.allocate_staging_buffer.call_count == 1
    context.release_direct_read_workspace(workspace)


@pytest.mark.parametrize("windowed", [(1, 2)], indirect=True)
def test_direct_read_workspace_requires_an_eligible_local_gpu_allocation(
    windowed: SimpleNamespace,
) -> None:
    """Peer GPUs and objects above the pin limit keep their staging path."""
    assert (
        windowed.context.allocate_direct_read_workspace(4096, torch.device("cuda", 1))
        is None
    )
    assert (
        windowed.context.allocate_direct_read_workspace(
            (30 << 20) + 1, torch.device("cpu")
        )
        is None
    )
    windowed.backend.allocate_staging_buffer.assert_not_called()


@pytest.mark.parametrize("windowed", [(1, 2)], indirect=True)
@pytest.mark.parametrize("qualified", [True, False])
def test_peer_read_workspace_requires_native_qualification(
    windowed: SimpleNamespace, qualified: bool
) -> None:
    """A peer slot is usable only after its slab accepts the DMA destination."""
    windowed.backend.restore_device = torch.device("cuda", 0)
    windowed.backend.supports_direct_read_workspace.side_effect = None
    windowed.backend.supports_direct_read_workspace.return_value = True
    windowed.handle.prepare_peer_read_workspace.return_value = qualified
    context = windowed.context
    workspace = context.allocate_direct_read_workspace(4096, torch.device("cpu"))
    if qualified:
        assert workspace is not None
        windowed.storage[:4096] = b"\x6a" * 4096
        context.transfer_async(slab_object(4096, 4096), workspace, SlabDirection.READ)
        assert torch.all(workspace == 0x6A)
        assert windowed.handle.read_window.call_args.args[0] == workspace.data_ptr()
        context.release_direct_read_workspace(workspace)
    else:
        assert workspace is None
    windowed.handle.prepare_peer_read_workspace.assert_called_once()
    windowed.backend.release_staging_buffer.assert_called_once()


@pytest.mark.parametrize("windowed", [(1, 2, 8192, 8192)], indirect=True)
@pytest.mark.parametrize(
    "case",
    [
        "healthy",
        "degraded-start",
        "transition",
        "terminal-transition",
        "unsettled",
        "short",
        "uncertain",
        "copy-failure",
        "recovered",
        "unqualified",
    ],
)
def test_peer_restore_uses_controller_staging_after_degradation(
    windowed: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """Exercise normal peer restore and a member loss while native AIO is pending."""
    controller = torch.device("cuda", 0)
    peer = torch.device("cpu")
    backend, io, context = windowed.backend, windowed.handle, windowed.context
    backend.restore_device = controller
    backend.requires_registered_read_workspace = True
    backend.read_workspace_bytes = 8192
    backend.supports_direct_read_workspace.return_value = True
    backend.supports_direct_read_workspace.side_effect = None
    placements: dict[int, torch.device] = {}

    def alloc(size: int, device: torch.device) -> torch.Tensor:
        buffer = torch.empty(size, dtype=torch.uint8)
        placements[buffer.data_ptr()] = device
        return buffer

    backend.allocate_staging_buffer.side_effect = alloc
    io.prepare_peer_read_workspace.return_value = True
    io.supports_read_batch = True

    def copy(source: torch.Tensor, destination: torch.Tensor, stream: int) -> None:
        if case == "copy-failure":
            raise RuntimeError("CUDA copy failed")
        destination.copy_(source)

    io.copy_read_staging.side_effect = copy
    generation = (
        2
        if case
        in {"degraded-start", "short", "copy-failure", "recovered", "unqualified"}
        else 1
    )

    def state() -> PeerReadState:
        if generation == 0:
            raise OSError(errno.EAGAIN, "DG state is changing")
        return PeerReadState(generation=generation, degraded=generation == 2)

    io.peer_read_state.side_effect = state
    if case == "unqualified":
        io.prepare_read_staging.side_effect = OSError(errno.EOPNOTSUPP, "no peer copy")
        with pytest.raises(OSError, match="no peer copy"):
            context.allocate_direct_read_workspace(8192, peer)
        io.prepare_peer_read_workspace.assert_not_called()
        io.read_batch.assert_not_called()
        return
    workspace = context.allocate_direct_read_workspace(8192, peer)
    assert workspace is not None
    if case == "recovered":
        io.prepare_peer_read_workspace.assert_not_called()
        generation = 3
    workspace.fill_(0)
    monkeypatch.setattr(gpu_ops, "get_l1_gds_context", lambda owner: context)
    observed: list[torch.device] = []

    def batch(segments: Sequence[ReadSegment], stream: int) -> list[Submission]:
        nonlocal generation
        receipts = []
        for segment in segments:
            device = placements[segment.buf_base]
            observed.append(device)
            value = 0x71 if device == peer else 0x72
            if case != "terminal-transition" or device != peer:
                ctypes.memset(
                    segment.buf_base + segment.buf_offset, value, segment.size
                )
            receipt = Submission(segment.size, segment.file_offset, segment.buf_offset)
            receipt.result.value = (
                segment.size - 4096 if case == "short" else segment.size
            )
            receipts.append(receipt)
        if generation == 1 and case in {
            "transition",
            "terminal-transition",
            "uncertain",
        }:
            generation = 2
            if case == "uncertain":
                raise GDSUncertainCompletionError("DMA is still active")
            if case == "terminal-transition":
                raise OSError(errno.EAGAIN, "native work did not enter the queue")
        if case == "unsettled" and generation == 1:
            generation = 0
        return receipts

    io.read_batch.side_effect = batch
    obj = slab_object(4097, 8192)
    if case in {"short", "uncertain", "copy-failure", "unsettled"}:
        error = (
            OSError if case in {"short", "unsettled"} else GDSUncertainCompletionError
        )
        with pytest.raises(error):
            gpu_ops.lmcache_memcpy_async_h2d(obj, workspace[:4097])
        assert observed == [controller if case in {"short", "copy-failure"} else peer]
        if case in {"short", "copy-failure"}:
            assert torch.all(workspace == 0)
        if case == "unsettled":
            generation = 2
            result = gpu_ops.lmcache_memcpy_async_h2d(obj, workspace[:4097])
            assert result is not None
            result.validate()
            assert observed == [peer, controller]
            assert torch.all(workspace[:4097] == 0x72)
    else:
        result = gpu_ops.lmcache_memcpy_async_h2d(obj, workspace[:4097])
        assert result is not None
        result.validate()
        direct = case in {"healthy", "recovered"}
        expected = [peer] if direct else [controller]
        if case in {"transition", "terminal-transition"}:
            expected.insert(0, peer)
        assert observed == expected
        assert torch.all(workspace[:4097] == (0x71 if direct else 0x72))
        if case == "degraded-start":
            assert torch.all(workspace[4097:] == 0)
            io.prepare_peer_read_workspace.assert_not_called()
    if case in {"uncertain", "copy-failure"}:
        with pytest.raises(OSError, match="quarantined"):
            context.release_direct_read_workspace(workspace)
    else:
        context.release_direct_read_workspace(workspace)


@pytest.mark.parametrize("windowed", [(1, 2)], indirect=True)
def test_rank_restore_pipelines_storage_and_preserves_payload(
    windowed: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """GDS KV restore submits both segments before either native read returns."""
    window_bytes = 8 << 20
    extent = 2 * window_bytes + 4096
    logical = 2 * window_bytes + 17
    windowed.storage[:window_bytes] = b"\x43" * window_bytes
    windowed.storage[window_bytes : 2 * window_bytes] = b"\x55" * window_bytes
    windowed.storage[2 * window_bytes : extent] = b"\x76" * 4096
    first_pair = Barrier(2, timeout=3)
    reads = count()

    def wait_for_overlap() -> None:
        if next(reads) < 2:
            first_pair.wait()

    windowed.settings.before_read = wait_for_overlap
    monkeypatch.setattr(gpu_ops, "get_l1_gds_context", lambda owner: windowed.context)
    workspace = torch.empty(logical, dtype=torch.uint8)

    completion = gpu_ops.lmcache_memcpy_async_h2d(
        slab_object(logical, extent), workspace
    )

    assert completion is not None
    completion.validate()
    assert torch.all(workspace[:window_bytes] == 0x43)
    assert torch.all(workspace[window_bytes : 2 * window_bytes] == 0x55)
    assert torch.all(workspace[2 * window_bytes :] == 0x76)
    calls = windowed.handle.read_window.call_args_list
    assert len({call.args[0] for call in calls}) == 2
    assert len({call.args[-1] for call in calls}) == 2
    assert sorted(call.args[1] for call in calls) == [4096, window_bytes, window_bytes]


@pytest.mark.parametrize("windowed", [(1, 2), (1, 2, 16 << 20)], indirect=True)
@pytest.mark.parametrize("uncertain", [False, True])
@pytest.mark.parametrize("direct", [False, True])
def test_rank_restore_drains_other_read_on_short_completion(
    windowed: SimpleNamespace, uncertain: bool, direct: bool
) -> None:
    """Drain sibling DMA and quarantine only when completion is uncertain."""
    window_bytes = 8 << 20
    extent = window_bytes + 4096
    both_submitted = Barrier(2, timeout=3)
    sibling_finished = Event()
    read = windowed.handle.read_window.side_effect
    windowed.settings.fail_offset = 0

    def complete(
        base: int, size: int, offset: int, buf_offset: int, stream: int
    ) -> Submission:
        both_submitted.wait()
        if offset:
            sibling_finished.set()
            if uncertain:
                raise GDSUncertainCompletionError("DMA lease did not drain")
        return read(base, size, offset, buf_offset, stream)

    windowed.handle.read_window.side_effect = complete
    if direct:
        workspace = windowed.context.allocate_direct_read_workspace(
            extent, torch.device("cpu")
        )
        assert workspace is not None
        workspace.fill_(0xAA)
    else:
        workspace = torch.full((extent,), 0xAA, dtype=torch.uint8)
    obj = slab_object(extent, extent)

    def restore() -> None:
        if windowed.backend.read_max_bytes_in_flight:
            windowed.context.prefetch_reads([(obj, workspace)])
        else:
            windowed.context.transfer_async(obj, workspace, SlabDirection.READ)

    if uncertain:
        with pytest.raises(GDSUncertainCompletionError):
            restore()
    else:
        with pytest.raises(OSError, match="completed.*expected"):
            restore()
    assert sibling_finished.is_set()
    if not direct:
        assert torch.all(workspace[:window_bytes] == 0xAA)
    if uncertain:
        with pytest.raises(OSError, match="quarantined"):
            restore()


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


@pytest.mark.parametrize("windowed", [(128, 1)], indirect=True)
def test_producer_reuses_windows_after_a_128_window_batch(
    windowed: SimpleNamespace,
) -> None:
    """A write spanning multiple allocation groups drains before reusing a window."""
    size = 12288

    def allocate_group(
        capacity: int, device: torch.device, count: int
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        group = torch.empty((min(count, 16), size), dtype=torch.uint8, device=device)
        return group.flatten(), group.unbind()

    windows = windowed.backend.allocate_foreground_staging_group
    windows.side_effect = allocate_group
    payload = torch.arange(1, 130, dtype=torch.uint8).repeat_interleave(size)
    obj = slab_object(payload.nbytes, payload.nbytes)
    windowed.context.transfer_async(obj, payload, SlabDirection.WRITE).validate()

    writes = windowed.handle.write_async.call_args_list
    by_offset = {call.args[2]: call.args[0] for call in writes}
    assert len(by_offset) == 129 and len(set(by_offset.values())) == 128
    assert by_offset[0] == by_offset[128 * size]
    assert windowed.storage[: payload.nbytes] == payload.numpy().tobytes()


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


@pytest.mark.parametrize("windowed", [(1, 2, 24 << 20, 24 << 20)], indirect=True)
def test_combined_direct_batches_fill_22_slots_before_scatter(
    windowed: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Distinct slots from successive groups can be DMA destinations together."""
    size = 1 << 20
    device = torch.device("cpu")
    context = windowed.context
    workspace = context.allocate_direct_read_workspace(22 * size, device)
    assert workspace is not None
    monkeypatch.setattr(nvme_dma, "get_l1_gds_context", lambda owner: context)
    objects = [slab_object(size, size, index * size) for index in range(22)]
    for obj in objects:
        obj.get_l1_manager.return_value = 1
    buffers = [workspace[i * size : (i + 1) * size] for i in range(22)]
    windowed.storage[: 22 * size] = b"\x6d" * (22 * size)
    concurrent = Barrier(22, timeout=6)
    windowed.settings.before_read = concurrent.wait
    received = []
    scattered = []
    batch = nvme_dma.DirectReadBatch(received)
    assert batch.enqueue(objects[:16], buffers[:16], lambda: scattered.append(0))
    assert batch.enqueue(objects[16:], buffers[16:], lambda: scattered.append(1))
    assert not scattered
    batch.flush()
    assert scattered == [0, 1]
    assert len(received) == 22
    assert torch.all(workspace == 0x6D)
    context.release_direct_read_workspace(workspace)


@pytest.mark.parametrize("windowed", [(1, 2, 24 << 20, 24 << 20)], indirect=True)
def test_combined_direct_batches_scatter_before_overwriting_a_slot(
    windowed: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reused slot drains its previous contents before accepting more DMA."""
    context = windowed.context
    workspace = context.allocate_direct_read_workspace(4096, torch.device("cpu"))
    assert workspace is not None
    monkeypatch.setattr(nvme_dma, "get_l1_gds_context", lambda owner: context)
    first = slab_object(4096, 4096)
    second = slab_object(4096, 4096, 4096)
    first.get_l1_manager.return_value = second.get_l1_manager.return_value = 1
    windowed.storage[:8192] = b"\x04" * 4096 + b"\x09" * 4096
    observed = []
    batch = nvme_dma.DirectReadBatch([])
    assert batch.enqueue(
        [first], [workspace], lambda: observed.append(workspace[0].item())
    )
    assert batch.enqueue(
        [second], [workspace], lambda: observed.append(workspace[0].item())
    )
    assert observed == [4]
    batch.flush()
    assert observed == [4, 9]
    context.release_direct_read_workspace(workspace)


@pytest.mark.parametrize("short", [False, True])
@pytest.mark.parametrize("windowed", [(1, 2, 24 << 20, 24 << 20)], indirect=True)
def test_registered_read_prefetch_uses_one_native_batch(
    windowed: SimpleNamespace, short: bool
) -> None:
    """Send all 22 direct segments to the native backend and validate receipts."""
    ctx = windowed.context
    size = 1 << 20
    workspace = ctx.allocate_direct_read_workspace(22 * size, torch.device("cpu"))
    assert workspace is not None
    io = windowed.handle
    io.supports_read_batch = True
    windowed.storage[: 22 * size] = b"\x71" * (22 * size)
    pairs = [
        (slab_object(size, size, i * size), workspace[i * size : (i + 1) * size])
        for i in range(22)
    ]

    def batch(segments: Sequence[SimpleNamespace], stream: int) -> list[Submission]:
        receipts = []
        for i, segment in enumerate(segments):
            assert segment.size == size
            data = windowed.storage[
                segment.file_offset : segment.file_offset + segment.size
            ]
            ctypes.memmove(
                segment.buf_base + segment.buf_offset, bytes(data), segment.size
            )
            receipt = Submission(segment.size, segment.file_offset, segment.buf_offset)
            receipt.result.value = segment.size - (4096 if short and i == 21 else 0)
            receipts.append(receipt)
        return receipts

    io.read_batch.side_effect = batch
    if short:
        with pytest.raises(OSError, match="completed"):
            ctx.prefetch_reads(pairs)
    else:
        receipts = ctx.prefetch_reads(pairs)
        assert len(receipts) == 22
        assert torch.all(workspace == 0x71)
    io.read_batch.assert_called_once()
    assert len(io.read_batch.call_args.args[0]) == 22
    io.read_window.assert_not_called()
    ctx.release_direct_read_workspace(workspace)
