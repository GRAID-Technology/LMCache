# SPDX-License-Identifier: Apache-2.0
"""Prepared NVMe workspaces feed scatter directly, without a second read."""

# Standard
from types import SimpleNamespace
from typing import cast
from unittest.mock import MagicMock

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.memory_management import GDSMemoryObject, MemoryObj
from lmcache.v1.multiprocess.object_group_transfer import dispatch, nvme_dma, staged
import lmcache.lmcache_native as lmcache_native

H2D = lmcache_native.TransferDirection.H2D
D2H = lmcache_native.TransferDirection.D2H


@pytest.fixture
def harness(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Expose staged storage reads and final scatter pointers without a GPU."""
    cc = MagicMock()
    cc.device = torch.device("cpu")
    cc.lmcache_tokens_per_chunk = 16
    cc.kv_layer_groups_manager = SimpleNamespace(
        object_groups=[SimpleNamespace(kernel_group_indices=[0, 1])],
        get_attn_desc=lambda: SimpleNamespace(is_full_attention=lambda group: True),
        get_subchunk_sw_size_tokens=lambda group: 16,
    )
    cc.calculate_num_blocks.side_effect = lambda tokens, group: tokens // 4
    cc.get_kernel_group_offset_in_object.side_effect = lambda group, kernel: kernel * 16
    temporary = [torch.empty(32, dtype=torch.uint8) for _ in range(2)]
    cc.get_temp_object_group_buffer.side_effect = lambda slot, group: temporary[slot]
    cc.get_temp_kernel_group_buffer.side_effect = lambda slot, group: temporary[slot][
        group * 16 :
    ]
    reads: list[tuple[list[MemoryObj], list[torch.Tensor]]] = []
    launches: list[tuple[list[int], list[int], int]] = []

    def stage(
        engine: object,
        objects: list[MemoryObj],
        buffers: list[torch.Tensor],
        direction: object,
    ) -> list[object]:
        reads.append((list(objects), list(buffers)))
        return []

    def kernel(
        pointers: object,
        buffers: list[int],
        blocks: torch.Tensor,
        device: object,
        direction: object,
        *rest: object,
    ) -> None:
        launches.append((list(buffers), blocks.tolist(), cast(int, rest[-1])))

    # The CPU harness has no registered slab or optional native read group.
    monkeypatch.setattr(
        nvme_dma, "get_l1_gds_context", lambda owner: SimpleNamespace(backend=object())
    )
    monkeypatch.setattr(staged, "stage", stage)
    monkeypatch.setattr(staged.device_ops, "multi_layer_block_kv_transfer", kernel)
    return SimpleNamespace(cc=cc, temporary=temporary, reads=reads, launches=launches)


def objects(count: int) -> list[MemoryObj]:
    """Create slab-backed objects with the workspace byte geometry."""
    result = []
    for _ in range(count):
        obj = MagicMock(spec=GDSMemoryObject)
        obj.get_size.return_value = 32
        result.append(obj)
    return result


def transfer(
    harness: SimpleNamespace,
    memory_objs: list[MemoryObj],
    prepared: dict[int, torch.Tensor],
    skip: int = 0,
    direction: "lmcache_native.TransferDirection" = H2D,
) -> None:
    """Drive the outer transfer dispatch with global prepared chunk indices."""
    dispatch.transfer_kv_per_object_group(
        harness.cc,
        [torch.arange(len(memory_objs) * 4)] * 2,
        memory_objs,
        0,
        2,
        skip,
        direction,
        transfer_key="prepared-test",
        prepared_buffers=prepared,
    )


def test_mixed_batch_reads_only_missing_and_scatters_from_prepared_pointer(
    harness: SimpleNamespace,
) -> None:
    memory_objs = objects(2)
    prepared = torch.empty(32, dtype=torch.uint8)
    transfer(harness, memory_objs, {0: prepared})
    assert harness.reads == [([memory_objs[1]], [harness.temporary[1]])]
    for group, launch in enumerate(harness.launches):
        assert launch == (
            [
                prepared.data_ptr() + group * 16,
                harness.temporary[1].data_ptr() + group * 16,
            ],
            list(range(8)),
            0,
        )


def test_prepared_chunks_preserve_token_and_window_skips(
    harness: SimpleNamespace,
) -> None:
    harness.cc.kv_layer_groups_manager.get_attn_desc = lambda: SimpleNamespace(
        is_full_attention=lambda group: False, num_chunks_in_sw=[3]
    )
    memory_objs = objects(4)
    buffers = {index: torch.empty(32, dtype=torch.uint8) for index in range(4)}
    transfer(harness, memory_objs, buffers, skip=2 * 16 + 4)
    assert harness.reads == []
    assert len(harness.launches) == 4
    assert harness.launches[0] == (
        [buffers[1].data_ptr(), buffers[2].data_ptr()],
        list(range(4, 12)),
        5,
    )
    assert harness.launches[2] == ([buffers[3].data_ptr()], list(range(12, 16)), 0)


@pytest.mark.parametrize("case", ["negative", "past_end", "size", "host", "store"])
def test_invalid_prepared_mapping_fails_before_io(
    harness: SimpleNamespace,
    case: str,
) -> None:
    memory_objs = objects(2)
    buffer = torch.empty(32, dtype=torch.uint8)
    prepared = {0: buffer}
    direction = H2D
    if case == "negative":
        prepared = {-1: buffer}
    elif case == "past_end":
        prepared = {2: buffer}
    elif case == "size":
        prepared = {0: buffer[:16]}
    elif case == "host":
        memory_objs[0] = MagicMock(spec=MemoryObj)
    elif case == "store":
        direction = D2H
    with pytest.raises(ValueError):
        transfer(harness, memory_objs, prepared, direction=direction)
    assert harness.reads == []
    assert harness.launches == []
