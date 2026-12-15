# SPDX-License-Identifier: Apache-2.0
"""MP shared workspace configuration and ownership contracts."""

# Standard
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock
import errno

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.distributed.config import parse_args
from lmcache.v1.platform.devices.cuda import gds_workspace as ws


def test_shared_workspace_cli() -> None:
    """A single GDS tier can request a per-device pool and LOOKUP prefetch."""
    config = parse_args(
        [
            "--l1-size-gb",
            "96",
            "--eviction-policy",
            "noop",
            "--gds-l1-path",
            "/data",
            "--gds-l1-workspace-size-gb",
            "4",
            "--gds-l1-lookup-prefetch",
        ]
    )
    assert config.gds_workspace_bytes == 4 << 30
    assert config.gds_lookup_prefetch


@pytest.mark.parametrize(
    "args",
    [
        ["--gds-l1-lookup-prefetch"],
        ["--gds-l1-workspace-size-gb", "4"],
        ["--gds-l1-path", "/data", "--gds-l1-workspace-size-gb", "-1"],
        ["--gds-l1-path", "/data", "--gds-l1-lookup-prefetch"],
    ],
)
def test_invalid_workspace_options(args: list[str]) -> None:
    """Reject incomplete budgets and configurations without a slab."""
    with pytest.raises(ValueError):
        parse_args(["--l1-size-gb", "96", "--eviction-policy", "noop", *args])


class Fence:
    """Controllable stream marker."""

    def __init__(self) -> None:
        self.done = False

    def query(self) -> bool:
        return self.done

    def synchronize(self) -> None:
        self.done = True


Fixture = tuple[ws.SharedWorkspace, Mock, Mock, list[Fence], Mock, Mock]


@pytest.fixture
def workspace(monkeypatch: pytest.MonkeyPatch) -> Fixture:
    """Use CPU storage and independently controlled IO and scatter fences."""
    events = []

    def record() -> Fence:
        events.append(Fence())
        return events[-1]

    stream = Mock(record_event=record, cuda_stream=71)
    api = SimpleNamespace(
        Stream=Mock(return_value=stream),
        ExternalStream=Mock(return_value=stream),
        device=Mock(return_value=nullcontext()),
        stream=Mock(return_value=nullcontext()),
    )
    monkeypatch.setattr(ws, "torch_dev", api)
    registered = Mock()
    released = Mock()
    monkeypatch.setattr(ws, "register_gds_gpu_buffer", registered)
    monkeypatch.setattr(ws, "deregister_gds_gpu_buffer", released)
    ctx = Mock()
    monkeypatch.setattr(ws, "get_l1_gds_context", lambda owner: ctx)
    pool = ws.SharedWorkspace(torch.device("cpu"), 12288, 8192)
    pool.attach(4096)
    obj = Mock(spec=ws.GDSMemoryObject)
    obj.get_size.return_value = 4100
    return pool, obj, ctx, events, registered, released


def test_shared_lookup_dma_and_scatter_lifetime(workspace: Fixture) -> None:
    """A claimed DMA destination stays exclusive until the consumer retires."""
    pool, obj, ctx, events, registered, released = workspace
    op = pool.prepare(obj)
    assert op is not None
    assert op.query().bytes_done == 0
    target = ctx.transfer_async.call_args.args[1]
    assert op.claim(71, torch.device("cpu")).data_ptr() == target.data_ptr()
    op.retire(71)
    events[0].done = True
    assert op.query().bytes_done == 4100
    assert not op.query().retired
    assert pool.prepare(obj) is None
    with pytest.raises(RuntimeError):
        op.release()
    events[-1].done = True
    op.release()
    next_read = pool.prepare(obj)
    assert next_read is not None
    next_read.cancel()
    assert not next_read.query().retired
    events[-1].done = True
    next_read.release()
    pool.detach(4096)
    registered.assert_called_once()
    released.assert_called_once()


def test_shared_short_read(workspace: Fixture) -> None:
    """A completion event alone does not certify a successful DMA."""
    pool, obj, ctx, events, *_ = workspace
    ctx.transfer_async.return_value.validate.side_effect = OSError("short read")
    op = pool.prepare(obj)
    assert op is not None
    events[0].done = True
    assert op.query().bytes_done < 0
    op.cancel()
    op.release()
    pool.detach(4096)


def test_shared_reservation_limit(workspace: Fixture) -> None:
    """Independent contexts cannot each spend the full device budget."""
    pool, obj, *_ = workspace
    pool.attach(4096)
    assert pool.prepare(obj) is None
    with pytest.raises(ValueError):
        pool.attach(8192)
    pool.detach(4096)
    pool.detach(4096)


def test_lane_registration_pressure(workspace: Fixture) -> None:
    """An optional registration failure preserves mandatory foreground IO."""
    pool, obj, ctx, _, registered, _ = workspace
    registered.side_effect = BlockingIOError(errno.EAGAIN, "mapping table full")
    assert pool.prepare(obj) is None
    source = torch.empty(4100, dtype=torch.uint8)
    receipts = []
    with pool.batch([obj], [source], Mock(), False, receipts):
        pass
    assert ctx.transfer_async.call_args.args[1] is source
    assert receipts == [ctx.transfer_async.return_value]
    registered.assert_called_once()
    pool.detach(4096)


@pytest.mark.parametrize("reading", [True, False])
def test_foreground_and_lookup_share_leases(workspace: Fixture, reading: bool) -> None:
    """A STORE or ordinary RETRIEVE owns its range until the terminal fence."""
    pool, obj, ctx, events, _, _ = workspace
    consumer = Mock(record_event=Mock(side_effect=Fence))
    reserved = torch.empty(4100, dtype=torch.uint8)
    views = [reserved]
    with pool.batch([obj], views, consumer, reading, []):
        assert views[0] is not reserved
        assert ctx.transfer_async.called == reading
    assert ctx.transfer_async.call_args.args[1] is views[0]
    assert pool.prepare(obj) is None
    assert consumer.wait_event.call_args.args[0] is events[0]
    pool.detach(4096)


def test_foreground_lost_join_retains_dma(workspace: Fixture) -> None:
    """A consumer fence cannot retire IO that failed to join its stream."""
    pool, obj, _, _, _, _ = workspace
    consumer = Mock()
    consumer.wait_event.side_effect = RuntimeError("lost join")
    consumer.record_event.return_value.query.return_value = True
    with pytest.raises(RuntimeError, match="lost join"):
        with pool.batch(
            [obj], [torch.empty(4100, dtype=torch.uint8)], consumer, True, []
        ):
            pytest.fail("scatter may not run after a failed join")
    assert pool.prepare(obj) is None
    with pytest.raises(RuntimeError, match="active leases"):
        pool.detach(4096)


def test_mixed_lookup_and_foreground_scatter(
    workspace: Fixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Scatter receives both actual DMA views and reads only the missing object."""
    # First Party
    from lmcache.v1.multiprocess.object_group_transfer import staged
    from lmcache.v1.multiprocess.object_group_transfer.engines import TransferEngine
    from lmcache.v1.platform.base.cache_context import BaseCacheContext
    import lmcache.lmcache_native as native

    pool, obj, ctx, _, _, _ = workspace
    first = Mock(spec=ws.GDSMemoryObject)
    first.get_size.return_value = 4100
    cc = Mock(spec=BaseCacheContext)
    cc.gds_workspace = pool
    cc.stream = Mock(record_event=Mock(side_effect=Fence))
    cc.device = torch.device("cpu")
    cc.lmcache_tokens_per_chunk = 16
    cc.kv_layer_groups_manager.object_groups = [
        SimpleNamespace(kernel_group_indices=[0])
    ]
    cc.kv_layer_groups_manager.get_subchunk_sw_size_tokens.return_value = 16
    cc.calculate_num_blocks.return_value = 1
    cc.get_kernel_group_offset_in_object.return_value = 0
    cc.get_temp_object_group_buffer.side_effect = lambda *args: torch.empty(
        4100, dtype=torch.uint8
    )
    first_view = torch.empty(4100, dtype=torch.uint8)
    ops = Mock()
    monkeypatch.setattr(staged, "device_ops", ops)
    receipts = staged.run_staged_loop(
        cc,
        [torch.arange(2)],
        [first, obj],
        0,
        2,
        0,
        native.TransferDirection.H2D,
        engine=TransferEngine.NVME_DMA,
        prepared_buffers={0: first_view},
    )
    assert len(receipts) == 1
    ctx.transfer_async.assert_called_once()
    source, second_view, _ = ctx.transfer_async.call_args.args
    assert source is obj
    assert ops.multi_layer_block_kv_transfer.call_args.args[1] == [
        first_view.data_ptr(),
        second_view.data_ptr(),
    ]
    pool.detach(4096)


def test_reservation_rolls_back_on_pressure(workspace: Fixture) -> None:
    """A pending request neither submits nor hoards part of its working set."""
    pool, obj, ctx, events, _, _ = workspace
    obj.get_size.return_value = 4096
    first = pool.prepare(obj)
    assert first
    with pool.reserve_reads([obj, obj]) as reserved:
        assert reserved is None
    assert ctx.transfer_async.call_count == 1
    other = pool.prepare(obj)
    assert other
    for op in (first, other):
        op.cancel()
    for event in events:
        event.done = True
    first.release()
    other.release()
    with pool.reserve_reads([obj, obj]) as reserved:
        assert reserved is not None
        assert len(reserved) == 2
        assert pool.prepare(obj) is None
    pool.detach(4096)


def test_oversized_prefix_and_streaming_tail(
    workspace: Fixture,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Oversized requests can read a bounded prefix and scatter the tail."""
    monkeypatch.setattr(ws.logger, "handlers", [caplog.handler])
    pool, obj, ctx, events, _, _ = workspace
    with pool.reserve_reads([obj, obj]) as reserved:
        assert reserved is not None and len(reserved) == 1
        op = reserved[0]()
    assert "--gds-l1-workspace-size-gb" in caplog.text
    assert op is not None
    op.claim(71, torch.device("cpu"))
    fallback = torch.empty(4100, dtype=torch.uint8)
    with pool.batch([obj], [fallback], Mock(), True, []):
        assert ctx.transfer_async.call_args.args[1] is fallback
    op.retire(71)
    for event in events:
        event.done = True
    op.release()
    pool.detach(4096)
