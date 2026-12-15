# SPDX-License-Identifier: Apache-2.0
"""Tests for the mamba store-skip / retrieve-window logic in
``lmcache_driven_transfer``.

- ``all_null_chunk_masks`` (store side): mark chunks whose block ids are all the
  null block so ``store`` never commits them.
- ``retrieve`` (read side): read/transfer only each object group's in-window
  suffix, None-padding the skipped prefix so the transfer path is unchanged.
"""

# Standard
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, call
import threading

# Third Party
import pytest
import torch

# First Party
from lmcache.utils import EngineType
from lmcache.v1.distributed.api import L1BackendType, MemoryLayoutDesc
from lmcache.v1.gpu_connector.gds_backends.base import Submission
from lmcache.v1.gpu_connector.gds_context import GDSCompletion
from lmcache.v1.kv_layer_groups import ObjectGroupInfo
from lmcache.v1.memory_management import GDSMemoryObject, MemoryObjMetadata
from lmcache.v1.mp_observability.event import Event as ObservedEvent
from lmcache.v1.multiprocess.modules import lmcache_driven_transfer as mod
from lmcache.v1.multiprocess.modules.lmcache_driven_transfer import (
    LMCacheDrivenTransferModule,
    all_null_chunk_masks,
)
from lmcache.v1.multiprocess.object_group_transfer import (
    downsample_and_stage_block_ids,
)

# ------------------------------------------------------------------ #
#  all_null_chunk_masks (store-side skip)                              #
# ------------------------------------------------------------------ #


def _og(kernel_group_indices):
    return ObjectGroupInfo(kernel_group_indices=list(kernel_group_indices))


def test_full_attention_group_never_null():
    # One real block per chunk -> nothing skipped.
    masks = all_null_chunk_masks(
        block_ids=[[1, 2, 3]],
        object_groups=[_og([0])],
        blocks_per_chunk=[1],
        num_chunks=3,
    )
    assert masks == [[False, False, False]]


def test_mamba_group_one_block_per_chunk_marks_null_prefix():
    # Align-mamba: only the last block is real; earlier chunks are the null
    # block (id 0) and must be marked skippable.
    masks = all_null_chunk_masks(
        block_ids=[[0, 0, 0, 7]],
        object_groups=[_og([0])],
        blocks_per_chunk=[1],
        num_chunks=4,
    )
    assert masks == [[True, True, True, False]]


def test_multi_block_per_chunk_null_only_when_all_blocks_zero():
    # chunk size = 2 blocks. Chunk 0 = [0, 0] (null), chunk 1 = [0, 9] (has a
    # real block in its second slot) -> not null.
    masks = all_null_chunk_masks(
        block_ids=[[0, 0, 0, 9]],
        object_groups=[_og([0])],
        blocks_per_chunk=[2],
        num_chunks=2,
    )
    assert masks == [[True, False]]


def test_two_object_groups_independent():
    # Group 0 = full attention (kernel group 0, all real); group 1 = mamba
    # (kernel group 1, null prefix). Masks are per object group.
    masks = all_null_chunk_masks(
        block_ids=[[1, 2, 3], [0, 0, 5]],
        object_groups=[_og([0]), _og([1])],
        blocks_per_chunk=[1, 1],
        num_chunks=3,
    )
    assert masks == [[False, False, False], [True, True, False]]


def test_object_group_null_only_when_all_its_kernel_groups_null():
    # An object group spanning two kernel groups: a chunk is null only if every
    # kernel group's blocks for that chunk are null.
    masks = all_null_chunk_masks(
        block_ids=[[0, 0], [0, 4]],
        object_groups=[_og([0, 1])],
        blocks_per_chunk=[1, 1],
        num_chunks=2,
    )
    # chunk 0: kg0=0 and kg1=0 -> null; chunk 1: kg0=0 but kg1=4 -> not null.
    assert masks == [[True, False]]


def test_zero_is_real_with_negative_null_block() -> None:
    masks = all_null_chunk_masks([[0, 0]], [_og([0])], [1], 2, -1)
    assert masks == [[False, False]]


def test_negative_null_marker_preserves_checkpoint_zero() -> None:
    masks = all_null_chunk_masks([[-1, 0, -1, 1]], [_og([0])], [1], 4, -1)
    assert masks == [[True, False, True, False]]


def _staging_context(
    num_kernel_groups: int,
    object_groups: list[ObjectGroupInfo],
    *,
    window_tokens: int = 2,
) -> MagicMock:
    """Build a CPU-only context that captures staged block IDs."""
    context = MagicMock()
    context.lmcache_tokens_per_chunk = 2
    context.calculate_num_blocks.side_effect = lambda tokens, group: tokens
    context.kv_layer_groups_manager = SimpleNamespace(
        num_kernel_groups=num_kernel_groups,
        object_groups=object_groups,
        get_subchunk_sw_size_tokens=lambda group: window_tokens,
    )
    context.stage_block_ids.side_effect = lambda ids: ids
    return context


# ------------------------------------------------------------------ #
#  retrieve (read-side window)                                         #
# ------------------------------------------------------------------ #


def _register_test_context(
    monkeypatch: pytest.MonkeyPatch,
    module: LMCacheDrivenTransferModule,
    cache_context: object,
    backend: object,
) -> mod.ContextEntry:
    """Register a fake platform through the public registration/lifecycle API."""
    monkeypatch.setattr(
        mod, "create_cache_context", lambda *args, **kwargs: cache_context
    )
    monkeypatch.setattr(mod, "get_event_ipc_backend", lambda device: backend)
    monkeypatch.setattr(
        mod,
        "get_layout_desc",
        lambda *args, **kwargs: MemoryLayoutDesc(
            shapes=[torch.Size([1])],
            dtypes=[torch.float32],
        ),
    )
    monkeypatch.setattr(mod, "get_unfull_chunk_layout_desc", mod.get_layout_desc)
    module.register_kv_cache(1, [], "m", 1, EngineType.MOCK, {}, [])
    entry = module.get_and_touch_context_entry(1)
    assert entry is not None
    return entry


def _make_module(monkeypatch, num_chunks, num_chunks_in_sw, group_kinds=()):
    """Build an LMCacheDrivenTransferModule with its collaborators mocked, and
    return (module, read_calls, transfer_calls) capturing what retrieve reads
    and transfers per object group."""
    num_object_groups = len(num_chunks_in_sw)

    kvlgm = SimpleNamespace(
        num_object_groups=num_object_groups,
        num_kernel_groups=num_object_groups,
        get_attn_desc=lambda: SimpleNamespace(
            num_chunks_in_sw=num_chunks_in_sw, group_kinds=tuple(group_kinds)
        ),
        object_groups=[],
    )
    cache_context = MagicMock()
    cache_context.kv_layer_groups_manager = kvlgm
    cache_context.calculate_num_blocks.return_value = 1  # 1 block per chunk
    cache_context.max_batch_size = 8

    event_backend = MagicMock()
    # Object keys: one distinct key per (group, chunk).
    obj_keys = [
        [f"g{g}c{c}" for c in range(num_chunks)] for g in range(num_object_groups)
    ]
    ctx = MagicMock()
    ctx.read_preparation.current_handle.return_value = None
    ctx.storage_manager.hierarchy_enabled = False
    ctx.get_read_owners.return_value = None
    ctx.chunk_size = 256
    ctx.null_block_id = 0
    ctx.resolve_obj_keys.return_value = obj_keys

    read_calls: list[list[str]] = []

    def fake_read(keys, l1_owners=None):
        read_calls.append(list(keys))
        return list(keys), [
            MagicMock(get_size=MagicMock(return_value=10)) for _ in keys
        ]

    ctx.storage_manager.unsafe_read = MagicMock(side_effect=fake_read)
    dispatcher = MagicMock()
    monkeypatch.setattr(mod, "DeviceHostFuncDispatcher", lambda: dispatcher)
    module = LMCacheDrivenTransferModule(ctx)
    _register_test_context(monkeypatch, module, cache_context, event_backend)

    transfer_calls: list[tuple[int, list]] = []

    def fake_transfer(
        block_ids,
        memory_objs,
        *,
        object_group_id,
        batch_size,
        skip_first_n_tokens,
        direction,
        transfer_key,
        block_ids_host=(),
    ):
        transfer_calls.append((object_group_id, list(memory_objs)))
        return []

    cache_context.transfer_object_group.side_effect = fake_transfer
    monkeypatch.setattr(mod, "downsample_and_stage_block_ids", lambda cc, b: b)
    monkeypatch.setattr(mod, "submit_callback_to_stream", lambda *a, **k: None)
    monkeypatch.setattr(mod, "torch_dev", MagicMock())
    monkeypatch.setattr(mod, "Event", MagicMock())

    return module, read_calls, transfer_calls


def _make_checkpoint_module(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[LMCacheDrivenTransferModule, MagicMock, list, list]:
    module, reads, transfers = _make_module(monkeypatch, 2, [-1, 1])
    context = _staging_context(3, [_og([0]), _og([1, 2])])
    context.kv_layer_groups_manager.num_object_groups = 2
    context.kv_layer_groups_manager.get_attn_desc = lambda: SimpleNamespace(
        num_chunks_in_sw=[-1, 1], group_kinds=("attention", "recurrent")
    )
    entry = module.get_and_touch_context_entry(1)
    # Keep recording the copies made through the replacement context.
    context.transfer_object_group = entry.cache_context.transfer_object_group
    entry.cache_context = context
    module.context.chunk_size = 2
    module.context.null_block_id = -1
    module.context.session_manager.get.return_value = None
    module.context.storage_manager.reserve_write.side_effect = lambda keys, layout: {
        key: MagicMock(get_size=MagicMock(return_value=10)) for key in keys
    }
    monkeypatch.setattr(
        mod, "downsample_and_stage_block_ids", downsample_and_stage_block_ids
    )
    monkeypatch.setattr(mod, "get_layout_desc", lambda *a, **kw: object())
    return module, context, reads, transfers


def test_store_reserves_real_page_zero_and_only_present_state_objects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module, context, _reads, transfers = _make_checkpoint_module(monkeypatch)
    _handle, ok = module.store(
        SimpleNamespace(request_id="req", worker_id=1, has_unfull_chunk=_no_unfull),
        1,
        [[0, 1, 2, 3], [-1, -1, 0, 1], [-1, -1, 2, 3]],
        b"producer",
    )
    assert ok
    assert [
        call.args[0]
        for call in cast(
            MagicMock, module.context.storage_manager.reserve_write
        ).call_args_list
    ] == [["g0c0", "g0c1"], ["g1c1"]]
    assert [obj is None for obj in transfers[1][1]] == [True, False]
    assert context.stage_block_ids.call_args.args[0] == [
        [0, 1, 2, 3],
        [-1, -1, 0, 1],
        [-1, -1, 2, 3],
    ]


def test_store_skip_chunks_drops_caller_masked_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A caller-masked chunk (blend ``--enable-dedup-content-kv``) is never
    reserved in any object group and reports False in the stored mask."""
    module, _context, _reads, _transfers = _make_checkpoint_module(monkeypatch)
    key: Any = SimpleNamespace(
        request_id="req", worker_id=1, has_unfull_chunk=_no_unfull
    )
    _handle, ok, mask = module.store_with_chunk_mask(
        key,
        1,
        [[0, 1, 2, 3], [-1, -1, 0, 1], [-1, -1, 2, 3]],
        b"producer",
        skip_chunks=[False, True],
    )
    assert ok
    reserved = [
        call.args[0]
        for call in cast(
            MagicMock, module.context.storage_manager.reserve_write
        ).call_args_list
    ]
    assert all("g0c1" not in keys and "g1c1" not in keys for keys in reserved)
    assert ["g0c0"] in reserved
    assert mask[1] is False


@pytest.mark.parametrize(
    ("mask_object_groups", "expected"),
    [(None, [False, True]), ([0], [True, True]), ([1], [False, True])],
)
def test_store_mask_checks_only_the_requested_object_groups(
    monkeypatch: pytest.MonkeyPatch,
    mask_object_groups: list[int] | None,
    expected: list[bool],
) -> None:
    """Chunk 0's recurrent-state blocks are all null (align-mode Mamba keeps
    state for the checkpoint chunk only), so that group skips it. Checking
    every group reports chunk 0 unstored; checking only the attention group
    reports it stored."""
    module, _context, _reads, _transfers = _make_checkpoint_module(monkeypatch)
    key: Any = SimpleNamespace(
        request_id="req", worker_id=1, has_unfull_chunk=_no_unfull
    )
    _handle, ok, mask = module.store_with_chunk_mask(
        key,
        1,
        [[0, 1, 2, 3], [-1, -1, 0, 1], [-1, -1, 2, 3]],
        b"producer",
        mask_object_groups=mask_object_groups,
    )
    assert ok
    assert mask == expected


def test_retrieve_reads_and_transfers_only_in_window(monkeypatch):
    # Group 0 = full attention (-1): whole prefix; group 1 = mamba window 1:
    # only the last chunk.
    num_chunks = 5
    module, read_calls, transfer_calls = _make_module(
        monkeypatch, num_chunks, num_chunks_in_sw=[-1, 1]
    )
    # 1 block per chunk -> block-id lists of length num_chunks (avoid underflow).
    gpu_block_ids = [[1, 2, 3, 4, 5], [0, 0, 0, 0, 9]]

    _handle, ok = module.retrieve(
        key=SimpleNamespace(
            request_id="req",
            worker_id=0,
            cache_salt="salt",
            has_unfull_chunk=_no_unfull,
        ),
        instance_id=1,
        gpu_block_ids=gpu_block_ids,
        event_ipc_handle=b"x",
    )
    assert ok is True

    # Full-attention group reads all 5 keys; mamba group reads only the last.
    assert read_calls[0] == [f"g0c{c}" for c in range(5)]
    assert read_calls[1] == ["g1c4"]

    # memory_objs handed to the transfer stay full-length; the mamba group's
    # skipped prefix is None-padded (skip = num_chunks - window = 4).
    grp0, mem0 = transfer_calls[0]
    grp1, mem1 = transfer_calls[1]
    assert grp0 == 0 and len(mem0) == 5 and all(o is not None for o in mem0)
    assert grp1 == 1 and len(mem1) == 5
    assert [o is None for o in mem1] == [True, True, True, True, False]


@pytest.mark.parametrize("skip_tokens", [0, 128])
def test_retrieve_completion_reports_logical_tokens_and_bytes(
    monkeypatch: pytest.MonkeyPatch, skip_tokens: int
) -> None:
    """Telemetry counts completed payload once across full and sliding groups."""
    module, _, _ = _make_module(monkeypatch, 3, [-1, 1])
    monkeypatch.setattr(mod, "Event", ObservedEvent)
    entry = module.get_and_touch_context_entry(1)
    assert entry is not None
    entry.cache_context.device = torch.device("cpu")
    _, ok = module.retrieve(
        key=SimpleNamespace(
            request_id="counted-retrieve",
            worker_id=1,
            cache_salt="salt",
            has_unfull_chunk=_no_unfull,
        ),
        instance_id=1,
        gpu_block_ids=[[1, 2, 3], [0, 0, 9]],
        event_ipc_handle=b"producer",
        skip_first_n_tokens=skip_tokens,
    )
    assert ok
    publish = cast(MagicMock, module.context.event_bus.publish_on_stream)
    events = [
        invocation.args[1]
        for invocation in publish.call_args_list
        if invocation.args[1].event_type is mod.EventType.MP_RETRIEVE_END
    ]
    (end,) = events
    assert end.session_id == "counted-retrieve"
    assert end.metadata["device"] == "cpu"
    assert end.metadata["num_tokens"] == 768 - skip_tokens
    assert end.metadata["retrieved_count"] == 4
    assert end.metadata["total_bytes"] == 40


def test_retrieve_full_attention_only_reads_everything(monkeypatch):
    # No sliding-window group: behavior is unchanged (read all, no None-pad).
    num_chunks = 3
    module, read_calls, transfer_calls = _make_module(
        monkeypatch, num_chunks, num_chunks_in_sw=[-1]
    )
    _handle, ok = module.retrieve(
        key=SimpleNamespace(
            request_id="req",
            worker_id=0,
            cache_salt="salt",
            has_unfull_chunk=_no_unfull,
        ),
        instance_id=1,
        gpu_block_ids=[[1, 2, 3]],
        event_ipc_handle=b"x",
    )
    assert ok is True
    assert read_calls == [["g0c0", "g0c1", "g0c2"]]
    _grp, mem = transfer_calls[0]
    assert len(mem) == 3 and all(o is not None for o in mem)


def test_retrieve_never_reads_aux_groups(monkeypatch):
    """The std retrieve skips connector-private aux object groups.

    Their consumer is the CB retrieve, the op's block-id entry for them is a
    discard placeholder, and the lookup does not lock their keys -- reading
    them here would be an unlocked read of a plane nobody consumes.
    """
    num_chunks = 3
    module, read_calls, transfer_calls = _make_module(
        monkeypatch,
        num_chunks,
        num_chunks_in_sw=[1, -1, -1],
        group_kinds=("recurrent", "attention", "aux"),
    )
    gpu_block_ids = [[0, 0, 7], [1, 2, 3], [9, 9, 9]]

    _handle, ok = module.retrieve(
        key=SimpleNamespace(
            request_id="req",
            worker_id=0,
            cache_salt="salt",
            has_unfull_chunk=_no_unfull,
        ),
        instance_id=1,
        gpu_block_ids=gpu_block_ids,
        event_ipc_handle=b"x",
    )
    assert ok is True

    # Recurrent group reads its one-block window; attention reads everything;
    # the aux group is read by NOBODY and transferred by nobody.
    assert read_calls == [["g0c2"], [f"g1c{c}" for c in range(3)]]
    assert [g for g, _ in transfer_calls] == [0, 1]


def test_failed_copy_releases_all_retained_owners_on_stream(monkeypatch):
    module, reads, _ = _make_module(monkeypatch, 2, [-1, 1])
    cache_context = module.get_and_touch_context_entry(1).cache_context
    cache_context.hold_imported_event.return_value = 7
    owners = {"g0c0": 10, "g0c1": 10, "g1c1": 20}
    completion = [(10, ["g0c0", "g0c1"]), (20, ["g1c1"])]
    module.context.get_read_owners.return_value = owners
    module.context.storage_manager.prepare_read_completion.return_value = completion
    callback = MagicMock()
    monkeypatch.setattr(mod, "submit_callback_to_stream", callback)
    cache_context.transfer_object_group.side_effect = RuntimeError(
        "partly enqueued transfer"
    )
    _, ok = module.retrieve(
        SimpleNamespace(
            request_id="req",
            worker_id=0,
            cache_salt="salt",
            has_unfull_chunk=_no_unfull,
        ),
        1,
        [[1, 2], [0, 3]],
        b"producer",
    )
    assert not ok
    assert reads == [["g0c0", "g0c1"]]
    module.context.storage_manager.prepare_read_completion.assert_called_once_with(
        ["g0c0", "g0c1", "g1c1"], owners
    )
    assert callback.call_args_list == [
        call(cache_context.cupy_stream, "release_imported_event", (1, 7)),
        call(cache_context.cupy_stream, "finish_read_by_owner", completion),
    ]
    module.context.storage_manager.finish_read_prefetched.assert_not_called()


# ------------------------------------------------------------------ #
#  downsample_and_stage_block_ids (DSv4 sub-chunk SWA)
# ------------------------------------------------------------------ #


def _dsv4_swa_cache_context(chunk_tokens: int, sw_tokens: int, tpb: int):
    """Fake context: slots_per_block == tpb so calculate_num_blocks = tokens/tpb."""

    def calculate_num_blocks(num_tokens: int, kernel_group_idx: int) -> int:
        del kernel_group_idx
        return num_tokens // tpb

    kgm = SimpleNamespace(
        num_kernel_groups=1,
        get_subchunk_sw_size_tokens=lambda kg: sw_tokens,
    )
    ctx = SimpleNamespace(
        kv_layer_groups_manager=kgm,
        lmcache_tokens_per_chunk=chunk_tokens,
        calculate_num_blocks=calculate_num_blocks,
        stage_block_ids=lambda ids: ids,
    )
    return ctx


@pytest.mark.no_shared_allocator
def test_downsample_keeps_last_window_of_each_chunk_dsv4_swa():
    """DSv4 SWA: chunk 4096, window 128, tpb 32 → keep last 4 block ids / chunk."""
    chunk, sw, tpb, n_chunks = 4096, 128, 32, 19
    ctx = _dsv4_swa_cache_context(chunk, sw, tpb)
    bpc = chunk // tpb  # 128
    keep = sw // tpb  # 4
    original = list(range(n_chunks * bpc))
    out = mod.downsample_and_stage_block_ids(ctx, [list(original)])
    assert len(out[0]) == n_chunks * keep
    for c in range(n_chunks):
        src = original[c * bpc : (c + 1) * bpc]
        got = out[0][c * keep : (c + 1) * keep]
        assert got == src[-keep:]
    # Retrieve of the last object uses start_object_idx = n_chunks-1.
    start = (n_chunks - 1) * keep
    assert out[0][start:] == original[-keep:]


@pytest.mark.no_shared_allocator
def test_downsample_full_attention_keeps_every_block():
    chunk, tpb, n_chunks = 4096, 128, 19
    ctx = _dsv4_swa_cache_context(chunk, sw_tokens=chunk, tpb=tpb)
    bpc = chunk // tpb
    raw = [list(range(n_chunks * bpc))]
    out = mod.downsample_and_stage_block_ids(ctx, [list(raw[0])])
    assert out[0] == raw[0]


# ------------------------------------------------------------------ #
#  unfull chunk (store / retrieve in the same transaction)             #
# ------------------------------------------------------------------ #


def _unfull_key(**kwargs):
    return SimpleNamespace(
        request_id="req",
        worker_id=1,
        cache_salt="salt",
        end=3,
        has_unfull_chunk=lambda chunk_size: True,
        **kwargs,
    )


def _make_unfull_store_module(monkeypatch, obj_keys):
    """``obj_keys`` lists each object group's keys, its unfull chunk's last."""
    module, context, _reads, _transfers = _make_checkpoint_module(monkeypatch)
    module.context.resolve_obj_keys.return_value = [keys[:-1] for keys in obj_keys]
    module.context.resolve_unfull_chunk_obj_keys.return_value = [
        keys[-1] for keys in obj_keys
    ]
    reserved: list[tuple[list, bool]] = []

    def reserve_write(keys, layout, is_temporary=False):
        reserved.append((list(keys), is_temporary))
        return {key: MagicMock(get_size=MagicMock(return_value=10)) for key in keys}

    module.context.storage_manager.reserve_write.side_effect = reserve_write
    unfull_transfers: list[tuple[int, list, list]] = []
    monkeypatch.setattr(
        mod,
        "transfer_unfull_chunk",
        lambda cc, block_ids, skips, leads, memory_obj, group, buffer, direction: (
            unfull_transfers.append((group, list(block_ids), list(skips)))
        ),
    )
    monkeypatch.setattr(mod, "get_unfull_chunk_layout_desc", lambda *a: object())
    monkeypatch.setattr(mod, "get_unfull_chunk_staging_buffer", lambda *a: object())
    return module, reserved, unfull_transfers


def test_store_of_only_an_unfull_chunk_reserves_temporary_objects(monkeypatch):
    module, reserved, unfull_transfers = _make_unfull_store_module(
        monkeypatch, [["g0u"], ["g1u"]]
    )

    _handle, ok, mask = module.store_with_chunk_mask(
        _unfull_key(request_configs={"lmcache.temporary_unfull_chunk": True}),
        1,
        [[5], [6], [7]],
        b"producer",
    )

    assert ok and mask == [True]
    assert reserved[-2:] == [(["g0u"], True), (["g1u"], True)]
    # Each list is right-aligned to the 2-block window; the padding is skipped.
    fitted = ([[5, 5], [6, 6], [7, 7]], [1, 1, 1])
    assert unfull_transfers == [(0, *fitted), (1, *fitted)]


def test_store_skips_an_unfull_chunk_that_does_not_fit_the_staging_buffer(
    monkeypatch,
):
    module, reserved, unfull_transfers = _make_unfull_store_module(
        monkeypatch, [["g0c0", "g0u"], ["g1c0", "g1u"]]
    )
    monkeypatch.setattr(
        mod,
        "get_unfull_chunk_staging_buffer",
        lambda cc, group: None if group == 1 else object(),
    )

    _handle, ok, _mask = module.store_with_chunk_mask(
        _unfull_key(request_configs=None),
        1,
        [[0, 1, 5], [-1, 1, 6], [-1, 1, 7]],
        b"producer",
    )

    # The full chunk is still stored; no group of the tail is reserved.
    assert ok
    assert (["g0c0"], False) in reserved
    assert all(keys not in (["g0u"], ["g1u"]) for keys, _ in reserved)
    assert unfull_transfers == []


def test_store_appends_the_unfull_chunk_after_full_chunks(monkeypatch):
    module, reserved, unfull_transfers = _make_unfull_store_module(
        monkeypatch, [["g0c0", "g0u"], ["g1c0", "g1u"]]
    )

    _handle, ok, mask = module.store_with_chunk_mask(
        _unfull_key(request_configs=None),
        1,
        # Two blocks per full chunk, then the unfull chunk's block.
        [[0, 1, 5], [-1, 1, 6], [-1, 1, 7]],
        b"producer",
    )

    assert ok and mask == [True, True]
    assert (["g0c0"], False) in reserved and (["g0u"], False) in reserved
    assert [group for group, _, _ in unfull_transfers] == [0, 1]
    assert unfull_transfers[0][1:] == ([[5, 5], [6, 6], [7, 7]], [1, 1, 1])


def test_retrieve_of_only_an_unfull_chunk_skips_aux_groups(monkeypatch):
    module, read_calls, transfer_calls = _make_module(
        monkeypatch,
        1,
        num_chunks_in_sw=[1, -1, -1],
        group_kinds=("recurrent", "attention", "aux"),
    )
    module.context.resolve_obj_keys.return_value = [[], [], []]
    module.context.resolve_unfull_chunk_obj_keys.return_value = ["g0u", "g1u", "g2u"]
    monkeypatch.setattr(
        mod,
        "trim_and_stage_unfull_chunk_block_ids",
        lambda cc, b, num_tokens, skip_tokens: (b, [0] * len(b), [0] * len(b)),
    )
    monkeypatch.setattr(mod, "get_unfull_chunk_staging_buffer", lambda *a: object())
    unfull_transfers: list[int] = []
    monkeypatch.setattr(
        mod,
        "transfer_unfull_chunk",
        lambda cc, block_ids, skips, leads, memory_obj, group, buffer, direction: (
            unfull_transfers.append(group)
        ),
    )

    _handle, ok = module.retrieve(_unfull_key(), 1, [[4], [5], [6]], b"x")

    assert ok is True
    assert read_calls == [["g0u", "g1u"]]
    assert transfer_calls == []
    assert unfull_transfers == [0, 1]


def _no_unfull(chunk_size: int) -> bool:
    """``has_unfull_chunk`` of a key double that addresses full chunks only."""
    return False


def test_hierarchy_partial_gpu_copy_holds_pins_until_terminal_callback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A submission failure does not release allocations before stream drain."""
    fixture_module, reads, _ = _make_module(monkeypatch, 1, [-1])
    storage = fixture_module.context.storage_manager
    storage.hierarchy_enabled = True
    storage.acquire_io_pins.return_value = [mod.L1IOPin(10, 1)]
    completion = [(10, ["g0c0"])]
    storage.prepare_read_completion.return_value = completion
    handlers = {}
    dispatcher = MagicMock()
    dispatcher.register.side_effect = lambda name, handler, **kw: handlers.update(
        {name: handler}
    )
    monkeypatch.setattr(mod, "DeviceHostFuncDispatcher", lambda: dispatcher)
    module = LMCacheDrivenTransferModule(fixture_module.context)
    fixture_entry = fixture_module.get_and_touch_context_entry(1)
    assert fixture_entry is not None and fixture_entry.event_backend is not None
    _register_test_context(
        monkeypatch,
        module,
        fixture_entry.cache_context,
        fixture_entry.event_backend,
    )
    entry = module.get_and_touch_context_entry(1)
    assert entry is not None
    cache_context = entry.cache_context
    failing_transfer = MagicMock(side_effect=RuntimeError("partially submitted"))
    monkeypatch.setattr(cache_context, "transfer_object_group", failing_transfer)
    pending = []
    monkeypatch.setattr(
        mod,
        "submit_callback_to_stream",
        lambda stream, kind, payload: pending.append((kind, payload)),
    )
    _, ok = module.retrieve(
        SimpleNamespace(
            request_id="req",
            worker_id=0,
            cache_salt="salt",
            has_unfull_chunk=_no_unfull,
        ),
        1,
        [[1, 2]],
        b"producer",
    )
    assert not ok
    assert reads == [["g0c0"]]
    storage.acquire_io_pins.assert_called_once()
    storage.release_io_pins.assert_not_called()
    storage.finish_read_by_owner.assert_not_called()
    for kind, payload in pending:
        if kind == "finish_pinned_read":
            handlers[kind](payload)
    storage.finish_read_with_io_pins.assert_called_once_with([mod.L1IOPin(10, 1)])
    storage.release_io_pins.assert_called_once_with([mod.L1IOPin(10, 1)])


@pytest.mark.parametrize("hierarchy", [True, False], ids=["hierarchy", "pure-gds"])
@pytest.mark.parametrize("method", ["store", "retrieve"])
@pytest.mark.parametrize("bytes_done", [-5, 7, 8])
def test_deferred_gds_result_controls_rpc_commit_and_end_event(
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    bytes_done: int,
    hierarchy: bool,
) -> None:
    """The RPC waits for completed byte counts; short/error I/O never succeeds."""
    if method == "store":
        fixture_module, cache_context, _, _ = _make_checkpoint_module(monkeypatch)
        key = SimpleNamespace(
            request_id="req", worker_id=1, has_unfull_chunk=_no_unfull
        )
        block_ids = [[0, 1, 2, 3], [-1, -1, 0, 1], [-1, -1, 2, 3]]
    else:
        fixture_module, _, _ = _make_module(monkeypatch, 1, [-1])
        entry = fixture_module.get_and_touch_context_entry(1)
        assert entry is not None
        cache_context = entry.cache_context
        key = SimpleNamespace(
            request_id="req",
            worker_id=0,
            cache_salt="salt",
            has_unfull_chunk=_no_unfull,
        )
        block_ids = [[1, 2]]
    storage = cast(MagicMock, fixture_module.context.storage_manager)
    storage.hierarchy_enabled = hierarchy
    if not hierarchy:
        storage.l1_managers.return_value = [
            SimpleNamespace(backend_type=L1BackendType.GDS)
        ]

        def gds_object() -> GDSMemoryObject:
            obj = GDSMemoryObject(
                MemoryObjMetadata(
                    shape=torch.Size([8]),
                    dtype=torch.uint8,
                    address=0,
                    phy_size=4096,
                    ref_count=0,
                )
            )
            obj.set_l1_manager(10)
            return obj

        storage.reserve_write.side_effect = lambda keys, layout: {
            key: gds_object() for key in keys
        }
        storage.unsafe_read.side_effect = lambda keys, **kwargs: (
            keys,
            [gds_object() for key in keys],
        )
    storage.acquire_io_pins.return_value = [mod.L1IOPin(10, 1)]
    storage.acquire_write_io_pins.return_value = [mod.L1IOPin(10, 1)]
    submission = Submission(8, 0, 0)
    receipt = GDSCompletion(((submission, 8),))
    monkeypatch.setattr(
        cache_context,
        "transfer_object_group",
        MagicMock(return_value=[receipt]),
    )
    handlers = {}
    dispatcher = MagicMock()
    dispatcher.register.side_effect = lambda name, handler, **kw: handlers.update(
        {name: handler}
    )
    monkeypatch.setattr(mod, "DeviceHostFuncDispatcher", lambda: dispatcher)
    monkeypatch.setattr(mod, "Event", ObservedEvent)
    module = LMCacheDrivenTransferModule(fixture_module.context)
    fixture_entry = fixture_module.get_and_touch_context_entry(1)
    assert fixture_entry is not None and fixture_entry.event_backend is not None
    _register_test_context(
        monkeypatch,
        module,
        fixture_entry.cache_context,
        fixture_entry.event_backend,
    )
    ready = threading.Event()
    pending = []

    def enqueue(stream: object, kind: str, payload: object) -> None:
        if kind in ("finish_pinned_store", "finish_pinned_read"):
            pending.append((kind, payload))
            ready.set()

    monkeypatch.setattr(mod, "submit_callback_to_stream", enqueue)
    results = []
    failures = []

    def invoke() -> None:
        try:
            results.append(getattr(module, method)(key, 1, block_ids, b"producer"))
        except Exception as exc:
            failures.append(exc)

    thread = threading.Thread(target=invoke, daemon=True)
    thread.start()
    assert ready.wait(2)
    assert thread.is_alive()
    assert results == []
    with pytest.raises(RuntimeError, match="Pending GPU I/O completions"):
        module.close()
    dispatcher.stop.assert_not_called()
    storage.finish_write.assert_not_called()
    storage.release_io_pins.assert_not_called()
    submission.result.value = bytes_done
    for kind, payload in pending:
        handlers[kind](payload)
    thread.join(2)
    assert not thread.is_alive()
    assert failures == []
    assert results[0][1] == (bytes_done == 8)
    if method == "store":
        assert storage.finish_write.call_count == int(bytes_done == 8)
        assert storage.abort_write_by_owner.call_count == int(bytes_done != 8)
    event = cast(MagicMock, module.context.event_bus.publish).call_args.args[0]
    assert event.metadata["io_succeeded"] == (bytes_done == 8)
    if bytes_done != 8:
        assert event.metadata["num_tokens"] == 0
        assert event.metadata["total_bytes"] == 0
    elif method == "retrieve":
        assert event.metadata["num_tokens"] == 256
        assert event.metadata["total_bytes"] == (10 if hierarchy else 8)
        assert event.metadata["retrieved_count"] == 1
    storage.release_io_pins.assert_called_once()
    module.close()
    dispatcher.stop.assert_called_once()


@pytest.mark.parametrize("failure_stage", ["callback", "event"])
@pytest.mark.parametrize("method", ["store", "retrieve"])
def test_callback_enqueue_failure_quarantines_context_before_more_pins(
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    failure_stage: str,
) -> None:
    """Repeated RPCs cannot grow quarantined receipts or physical pin counts."""
    if method == "store":
        module, cache_context, _, _ = _make_checkpoint_module(monkeypatch)
        key = SimpleNamespace(
            request_id="req", worker_id=1, has_unfull_chunk=_no_unfull
        )
        block_ids = [[0, 1, 2, 3], [-1, -1, 0, 1], [-1, -1, 2, 3]]
    else:
        module, _, _ = _make_module(monkeypatch, 1, [-1])
        context_entry = module.get_and_touch_context_entry(1)
        assert context_entry is not None
        cache_context = context_entry.cache_context
        key = SimpleNamespace(
            request_id="req",
            worker_id=0,
            cache_salt="salt",
            has_unfull_chunk=_no_unfull,
        )
        block_ids = [[1, 2]]
    storage = cast(MagicMock, module.context.storage_manager)
    storage.hierarchy_enabled = True
    storage.acquire_io_pins.return_value = [mod.L1IOPin(10, 1)]
    storage.acquire_write_io_pins.return_value = [mod.L1IOPin(10, 1)]
    receipt = GDSCompletion(((Submission(8, 0, 0), 8),))
    monkeypatch.setattr(
        cache_context,
        "transfer_object_group",
        MagicMock(return_value=[receipt]),
    )

    def reject_terminal(stream: object, kind: str, payload: object) -> None:
        if kind in ("finish_pinned_store", "finish_pinned_read"):
            raise RuntimeError("callback enqueue rejected")

    monkeypatch.setattr(mod, "submit_callback_to_stream", reject_terminal)
    if failure_stage == "event":
        context_entry = module.get_and_touch_context_entry(1)
        assert context_entry is not None and context_entry.event_backend is not None
        monkeypatch.setattr(
            context_entry.event_backend,
            "record_event",
            MagicMock(
                side_effect=RuntimeError("terminal event rejected"),
            ),
        )
    with pytest.raises(RuntimeError, match="rejected"):
        getattr(module, method)(key, 1, block_ids, b"producer")
    before = (
        storage.acquire_io_pins.call_count + storage.acquire_write_io_pins.call_count
    )
    assert before > 0
    for _ in range(2):
        assert getattr(module, method)(key, 1, block_ids, b"producer") == (b"", False)
    after = (
        storage.acquire_io_pins.call_count + storage.acquire_write_io_pins.call_count
    )
    assert after == before
    storage.release_io_pins.assert_not_called()
    assert module.report_status()["pending_io_completions"] == int(
        failure_stage == "callback"
    )
    context_entry = module.get_and_touch_context_entry(1)
    assert context_entry is not None
    assert context_entry.io_quarantine_reason


def test_ram_pinned_callback_keeps_dispatcher_alive_until_close_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RAM RPC replies keep their timing while shutdown awaits physical release."""
    fixture_module, _, _ = _make_module(monkeypatch, 1, [-1])
    storage = cast(MagicMock, fixture_module.context.storage_manager)
    storage.hierarchy_enabled = True
    storage.acquire_io_pins.return_value = [mod.L1IOPin(10, 1)]
    handlers = {}
    dispatcher = MagicMock()
    dispatcher.register.side_effect = lambda name, handler, **kw: handlers.update(
        {name: handler}
    )
    monkeypatch.setattr(mod, "DeviceHostFuncDispatcher", lambda: dispatcher)
    module = LMCacheDrivenTransferModule(fixture_module.context)
    fixture_entry = fixture_module.get_and_touch_context_entry(1)
    assert fixture_entry is not None and fixture_entry.event_backend is not None
    _register_test_context(
        monkeypatch,
        module,
        fixture_entry.cache_context,
        fixture_entry.event_backend,
    )
    pending = []
    monkeypatch.setattr(
        mod,
        "submit_callback_to_stream",
        lambda stream, kind, payload: pending.append((kind, payload)),
    )
    _, ok = module.retrieve(
        SimpleNamespace(
            request_id="req",
            worker_id=0,
            cache_salt="salt",
            has_unfull_chunk=_no_unfull,
        ),
        1,
        [[1, 2]],
        b"producer",
    )
    assert ok
    assert module.report_status()["pending_io_completions"] == 1
    with pytest.raises(RuntimeError, match="Pending GPU I/O completions"):
        module.close()
    dispatcher.stop.assert_not_called()
    storage.release_io_pins.assert_not_called()
    for kind, payload in pending:
        if kind == "finish_pinned_read":
            handlers[kind](payload)
    assert module.report_status()["pending_io_completions"] == 0
    module.close()
    dispatcher.stop.assert_called_once()
    storage.release_io_pins.assert_called_once()


@pytest.mark.parametrize("method", ["store", "retrieve"])
def test_nonhierarchy_ram_first_group_and_gds_later_group_keep_all_owners(
    monkeypatch: pytest.MonkeyPatch,
    method: str,
) -> None:
    """Topology selects pins before RAM work, so later GDS cannot omit owners."""
    fixture_module, cache_context, _, _ = _make_checkpoint_module(monkeypatch)
    storage = cast(MagicMock, fixture_module.context.storage_manager)
    storage.hierarchy_enabled = False
    storage.l1_managers.return_value = [
        SimpleNamespace(backend_type=L1BackendType.DRAM),
        SimpleNamespace(backend_type=L1BackendType.GDS),
    ]
    owners = {"g0c0": 10, "g0c1": 10, "g1c1": 20}
    storage.reserve_write.side_effect = lambda keys, layout: {
        key: MagicMock(
            get_size=MagicMock(return_value=8),
            get_l1_manager=MagicMock(return_value=owners[key]),
        )
        for key in keys
    }
    storage.unsafe_read.side_effect = lambda keys, **kwargs: (
        keys,
        [
            MagicMock(
                get_size=MagicMock(return_value=8),
                get_l1_manager=MagicMock(return_value=owners[key]),
            )
            for key in keys
        ],
    )
    storage.acquire_write_io_pins.side_effect = lambda objects: [
        mod.L1IOPin(owners[key], index) for index, key in enumerate(objects)
    ]
    storage.acquire_io_pins.side_effect = lambda objects, **kwargs: [
        mod.L1IOPin(owners[key], index) for index, key in enumerate(objects)
    ]
    submission = Submission(8, 0, 0)
    submission.result.value = 8
    receipt = GDSCompletion(((submission, 8),))

    def copy_group(*args: object, **kwargs: object) -> list[mod.TransferCompletion]:
        group = kwargs["object_group_id"]
        assert isinstance(group, int)
        if method == "store":
            assert storage.acquire_write_io_pins.call_count == group + 1
        else:
            storage.acquire_io_pins.assert_called_once()
            assert set(storage.acquire_io_pins.call_args.args[0]) == set(owners)
        return [] if group == 0 else [receipt]

    monkeypatch.setattr(cache_context, "transfer_object_group", copy_group)
    handlers = {}
    dispatcher = MagicMock()
    dispatcher.register.side_effect = lambda name, handler, **kw: handlers.update(
        {name: handler}
    )
    monkeypatch.setattr(mod, "DeviceHostFuncDispatcher", lambda: dispatcher)
    monkeypatch.setattr(mod, "Event", ObservedEvent)
    module = LMCacheDrivenTransferModule(fixture_module.context)
    fixture_entry = fixture_module.get_and_touch_context_entry(1)
    assert fixture_entry is not None
    _register_test_context(
        monkeypatch, module, cache_context, fixture_entry.event_backend
    )
    ready = threading.Event()
    pending = []

    def enqueue(stream: object, kind: str, payload: object) -> None:
        if kind in ("finish_pinned_store", "finish_pinned_read"):
            pending.append((kind, payload))
            ready.set()

    monkeypatch.setattr(mod, "submit_callback_to_stream", enqueue)
    results = []
    thread = threading.Thread(
        target=lambda: results.append(
            getattr(module, method)(
                SimpleNamespace(
                    request_id="req",
                    worker_id=1,
                    cache_salt="salt",
                    has_unfull_chunk=_no_unfull,
                ),
                1,
                [[0, 1, 2, 3], [-1, -1, 0, 1], [-1, -1, 2, 3]],
                b"producer",
            )
        ),
        daemon=True,
    )
    thread.start()
    assert ready.wait(2)
    for kind, payload in pending:
        handlers[kind](payload)
    thread.join(2)
    assert not thread.is_alive()
    assert results[0][1]
    if method == "store":
        assert storage.finish_write.call_args.args[1] == owners
    else:
        pins = storage.finish_read_with_io_pins.call_args.args[0]
        assert [pin.owner_id for pin in pins] == [10, 10, 20]
    module.close()


def test_context_lifecycle_is_borrowed_before_enqueue_and_through_terminal_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lifecycle operations cannot remove active or terminal-cleanup contexts."""
    module, _, _ = _make_module(monkeypatch, 1, [-1])
    storage = cast(MagicMock, module.context.storage_manager)
    storage.hierarchy_enabled = True
    storage.acquire_io_pins.return_value = [mod.L1IOPin(10, 1)]
    entry = module.get_and_touch_context_entry(1)
    assert entry is not None
    entered = threading.Event()
    release_submission = threading.Event()

    def copy_group(*args: object, **kwargs: object) -> list[mod.TransferCompletion]:
        entered.set()
        assert release_submission.wait(2)
        return []

    monkeypatch.setattr(entry.cache_context, "transfer_object_group", copy_group)
    pending = []
    monkeypatch.setattr(
        mod,
        "submit_callback_to_stream",
        lambda stream, kind, payload: pending.append((kind, payload)),
    )
    results = []
    thread = threading.Thread(
        target=lambda: results.append(
            module.retrieve(
                SimpleNamespace(
                    request_id="req",
                    worker_id=0,
                    cache_salt="salt",
                    has_unfull_chunk=_no_unfull,
                ),
                1,
                [[1, 2]],
                b"producer",
            )
        ),
        daemon=True,
    )
    thread.start()
    assert entered.wait(2)

    def reject_lifecycle() -> None:
        assert module.reap_stale_instances(-1, -1) == []
        with pytest.raises(RuntimeError, match="must drain"):
            module.unregister_kv_cache(1)
        with pytest.raises(RuntimeError, match="must drain"):
            module.register_kv_cache(1, [], "m", 1, EngineType.MOCK, {}, [])
        with pytest.raises(RuntimeError, match="must drain"):
            module.close()

    status = module.report_status()["cache_context_meta"]["1"]
    assert status["active_operations"] == 1 and status["pending_callbacks"] == 0
    reject_lifecycle()
    release_submission.set()
    thread.join(2)
    assert not thread.is_alive() and results[0][1]
    status = module.report_status()["cache_context_meta"]["1"]
    assert status["active_operations"] == 0 and status["pending_callbacks"] == 1
    reject_lifecycle()
    cleanup_started = threading.Event()
    finish_cleanup = threading.Event()

    def cleanup(pins: object) -> None:
        cleanup_started.set()
        assert finish_cleanup.wait(2)

    storage.finish_read_with_io_pins.side_effect = cleanup
    dispatcher = cast(MagicMock, mod.DeviceHostFuncDispatcher())
    handlers = {
        call.args[0]: call.args[1] for call in dispatcher.register.call_args_list
    }
    callbacks = [item for item in pending if item[0] == "finish_pinned_read"]
    callback_thread = threading.Thread(
        target=lambda: handlers[callbacks[0][0]](callbacks[0][1]), daemon=True
    )
    callback_thread.start()
    assert cleanup_started.wait(2)
    assert module.report_status()["pending_io_completions"] == 0
    assert module.report_status()["cache_context_meta"]["1"]["pending_callbacks"] == 1
    reject_lifecycle()
    finish_cleanup.set()
    callback_thread.join(2)
    assert not callback_thread.is_alive()
    module.unregister_kv_cache(1)
    assert module.tracked_instance_count() == 0
    module.close()


def test_retrieve_scatter_uses_prepared_buffer_and_retires_lease(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A claimed object remains owned through the GDS completion callback."""
    fixture, _reads, ordinary_transfers = _make_module(monkeypatch, 2, [-1])
    storage = fixture.context.storage_manager
    storage.l1_managers.return_value = [SimpleNamespace(backend_type=L1BackendType.GDS)]
    pins = [mod.L1IOPin(10, 1)]
    storage.acquire_io_pins.return_value = pins
    preparation = MagicMock()
    fixture.context.read_preparation = preparation
    handle = object()
    preparation.current_handle.return_value = handle
    lease = MagicMock()
    prepared = torch.arange(10, dtype=torch.uint8)
    lease.buffers = {"g0c0": prepared}
    preparation.claim.return_value = lease
    dispatch = MagicMock(return_value=[])
    monkeypatch.setattr(mod, "transfer_kv_per_object_group", dispatch)
    handlers = {}
    dispatcher = MagicMock()
    dispatcher.register.side_effect = lambda name, handler, **kw: handlers.update(
        {name: handler}
    )
    monkeypatch.setattr(mod, "DeviceHostFuncDispatcher", lambda: dispatcher)
    monkeypatch.setattr(mod, "Event", ObservedEvent)
    module = LMCacheDrivenTransferModule(fixture.context)
    entry = fixture.get_and_touch_context_entry(1)
    assert entry is not None and entry.event_backend is not None
    _register_test_context(
        monkeypatch, module, entry.cache_context, entry.event_backend
    )
    callbacks = []
    ready = threading.Event()

    def enqueue(stream: object, kind: str, payload: object) -> None:
        callbacks.append((kind, payload))
        if kind == "finish_pinned_read":
            ready.set()

    monkeypatch.setattr(mod, "submit_callback_to_stream", enqueue)
    results = []
    worker = threading.Thread(
        target=lambda: results.append(
            module.retrieve(
                key=SimpleNamespace(
                    request_id="req",
                    worker_id=0,
                    cache_salt="salt",
                    has_unfull_chunk=_no_unfull,
                ),
                instance_id=1,
                gpu_block_ids=[[1, 2]],
                event_ipc_handle=b"producer",
            )
        ),
        daemon=True,
    )
    worker.start()
    assert ready.wait(2)
    preparation.claim.assert_called_once_with(handle, 0, 1, keys=["g0c0", "g0c1"])
    dispatch.assert_called_once()
    assert dispatch.call_args.kwargs["prepared_buffers"][0] is prepared
    assert set(dispatch.call_args.kwargs["prepared_buffers"]) == {0}
    assert not ordinary_transfers
    lease.retire.assert_called_once_with()
    lease.validate.assert_not_called()
    storage.release_io_pins.assert_not_called()
    for kind, payload in callbacks:
        if kind == "finish_pinned_read":
            handlers[kind](payload)
    worker.join(2)
    assert not worker.is_alive() and results[0][1]
    lease.validate.assert_called_once_with()
    storage.release_io_pins.assert_called_once_with(pins)
    module.close()


def test_failed_preparation_claim_returns_terminal_retrieve_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unavailable native preparation reports failure through normal completion."""
    module, _reads, transfers = _make_module(monkeypatch, 2, [-1])
    storage = module.context.storage_manager
    storage.l1_managers.return_value = [SimpleNamespace(backend_type=L1BackendType.GDS)]
    module.context.read_preparation.current_handle.return_value = object()
    module.context.read_preparation.claim.side_effect = OSError(5, "prepared IO failed")
    _event, succeeded = module.retrieve(
        SimpleNamespace(
            request_id="req",
            worker_id=0,
            cache_salt="salt",
            has_unfull_chunk=_no_unfull,
        ),
        1,
        [[1, 2]],
        b"producer",
    )
    assert not succeeded
    assert not transfers


def test_stale_preparation_cleanup_does_not_remove_replacement_registration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A delayed stale cleanup must not pop a newly registered worker generation."""
    module, _reads, _transfers = _make_module(monkeypatch, 2, [-1])
    old = module.get_and_touch_context_entry(1)
    assert old is not None and old.event_backend is not None
    entered = threading.Event()
    proceed = threading.Event()
    calls = 0
    call_lock = threading.Lock()

    def unregister(instance_id: int) -> None:
        nonlocal calls
        with call_lock:
            calls += 1
            first = calls == 1
        if first:
            entered.set()
            assert proceed.wait(3)

    module.context.read_preparation.unregister_target.side_effect = unregister
    reaped: list[list[int]] = []
    thread = threading.Thread(
        target=lambda: reaped.append(module.reap_stale_instances(0, 0)), daemon=True
    )
    thread.start()
    assert entered.wait(3)
    try:
        module.unregister_kv_cache(1)
        replacement_context = MagicMock()
        replacement_context.kv_layer_groups_manager = (
            old.cache_context.kv_layer_groups_manager
        )
        replacement = _register_test_context(
            monkeypatch, module, replacement_context, old.event_backend
        )
    finally:
        proceed.set()
    thread.join(3)
    assert not thread.is_alive()
    assert module.get_and_touch_context_entry(1) is replacement
    assert not replacement_context.close.called
    assert reaped == [[]]
