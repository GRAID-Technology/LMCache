# SPDX-License-Identifier: Apache-2.0
"""Opted-in slab restores validate completed reads before touching KV pages."""

# Standard
from types import SimpleNamespace
from unittest.mock import MagicMock

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.gpu_connector.gds_backends.base import Submission
from lmcache.v1.gpu_connector.gds_context import GDSCompletion, SlabDirection
from lmcache.v1.memory_management import GDSMemoryObject, MemoryObj
from lmcache.v1.multiprocess.object_group_transfer import (
    dispatch,
    nvme_dma,
    staged,
    transfer_kv_per_object_group,
    transfer_unfull_chunk,
    unfull_chunk,
)
from lmcache.v1.platform import stream as platform_stream
import lmcache.lmcache_native as lmcache_native

H2D = lmcache_native.TransferDirection.H2D
D2H = lmcache_native.TransferDirection.D2H


@pytest.fixture
def restore_harness(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Run public transfer APIs with CPU staging and deferred native receipts."""
    log: list[str] = []
    pending: list[Submission] = []
    settings = SimpleNamespace(
        actual=16, requires_read_validation=True, read_max_bytes_in_flight=0
    )
    buffer = torch.empty(16, dtype=torch.uint8)
    obj = MagicMock(spec=GDSMemoryObject)
    obj.get_size.return_value = 16
    obj.get_l1_manager.return_value = 7

    def submit(
        memory_obj: GDSMemoryObject, gpu_buffer: torch.Tensor, direction: SlabDirection
    ) -> GDSCompletion:
        log.append("read" if direction is SlabDirection.READ else "write")
        submission = Submission(16, 0, 0)
        pending.append(submission)
        return GDSCompletion(((submission, 16),))

    context = SimpleNamespace(backend=settings, transfer_async=submit)
    monkeypatch.setattr(nvme_dma, "get_l1_gds_context", lambda owner: context)

    def synchronize(device: object, stream: object) -> None:
        log.append("complete")
        for submission in pending:
            submission.result.value = settings.actual

    monkeypatch.setattr(platform_stream, "current_stream", lambda device: "issuing")
    monkeypatch.setattr(platform_stream, "synchronize_stream", synchronize)
    cc = MagicMock()
    cc.device = buffer.device
    cc.lmcache_tokens_per_chunk = 16
    cc.max_batch_size = 2
    cc.kv_layer_groups_manager = SimpleNamespace(
        object_groups=[SimpleNamespace(kernel_group_indices=[0])],
        get_attn_desc=lambda: SimpleNamespace(is_full_attention=lambda group: True),
        get_subchunk_sw_size_tokens=lambda group: 16,
    )
    cc.calculate_num_blocks.side_effect = lambda tokens, group: tokens // 4
    cc.get_temp_object_group_buffer.return_value = buffer
    cc.get_temp_kernel_group_buffer.return_value = buffer
    ops = MagicMock()
    ops.multi_layer_block_kv_transfer.side_effect = lambda *args: log.append("scatter")
    monkeypatch.setattr(staged, "device_ops", ops)
    monkeypatch.setattr(unfull_chunk, "device_ops", ops)
    monkeypatch.setattr(dispatch, "batch_memcpy_available", lambda: False)
    monkeypatch.setattr(dispatch, "native_plan_available", lambda: False)
    return SimpleNamespace(log=log, settings=settings, obj=obj, buffer=buffer, cc=cc)


@pytest.mark.parametrize("path", ["full", "mixed", "tail"])
@pytest.mark.parametrize("actual", [16, 8, -5])
def test_restore_checks_read_before_scatter(
    restore_harness: SimpleNamespace, path: str, actual: int
) -> None:
    """Full, mixed, and trailing chunks never scatter an incomplete read."""
    h = restore_harness
    h.settings.actual = actual

    def restore() -> None:
        if path == "tail":
            transfer_unfull_chunk(
                h.cc, [torch.arange(4)], [0], [0], h.obj, 0, h.buffer, H2D
            )
        else:
            objects = [h.obj]
            if path == "mixed":
                host = MagicMock(spec=MemoryObj)
                # Skip the host chunk, while retaining a real mixed-engine run.
                objects.insert(0, host)
            transfer_kv_per_object_group(
                h.cc,
                [torch.arange(4 * len(objects))],
                objects,
                0,
                2,
                16 if path == "mixed" else 0,
                H2D,
                transfer_key="restore-gate",
            )

    if actual == 16:
        restore()
        assert h.log == ["read", "complete", "scatter"]
    else:
        with pytest.raises(OSError, match="completed.*expected 16"):
            restore()
        assert h.log == ["read", "complete"]


def test_restore_scatters_from_the_lookup_workspace(
    restore_harness: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A ready lookup object supplies the kernel pointer without another read."""
    h = restore_harness
    ready = torch.empty_like(h.buffer)
    h.cc.get_temp_kernel_group_buffer.return_value = h.buffer[4:]
    transfer = MagicMock()
    monkeypatch.setattr(staged.device_ops, "multi_layer_block_kv_transfer", transfer)

    with nvme_dma.scope_direct_read_batch([], True, prefetched={h.obj: ready}) as batch:
        transfer_kv_per_object_group(
            h.cc,
            [torch.arange(4)],
            [h.obj],
            0,
            2,
            0,
            H2D,
            transfer_key="lookup-restore",
        )
        assert batch is not None
        batch.flush()

    assert h.log == []
    transfer.assert_called_once()
    assert transfer.call_args.args[1] == [ready.data_ptr() + 4]


@pytest.mark.parametrize(
    "required,direction,expected",
    [
        (True, H2D, ["read", "read", "complete"]),
        (False, H2D, ["read", "read"]),
        (True, D2H, ["write", "write"]),
    ],
)
def test_stage_gates_only_opted_in_reads_once_per_batch(
    restore_harness: SimpleNamespace,
    required: bool,
    direction: lmcache_native.TransferDirection,
    expected: list[str],
) -> None:
    """Only reads requiring validation wait; all receipts remain operation-owned."""
    h = restore_harness
    h.settings.requires_read_validation = required
    receipts = nvme_dma.NvmeDmaEngine().stage(
        [h.obj, h.obj], [h.buffer, h.buffer], direction
    )
    assert len(receipts) == 2
    assert h.log == expected
    if required and direction == H2D:
        for receipt in receipts:
            receipt.validate()
