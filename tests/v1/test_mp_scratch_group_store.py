# SPDX-License-Identifier: Apache-2.0
"""Scratch groups (tokens_per_block=0) must not stall the store path."""

# Standard
from types import SimpleNamespace

# Third Party
import pytest
import torch

pytest.importorskip("vllm", reason="MP metadata imports vLLM at module top")

# Third Party
from vllm.v1.utils import ConstantList  # noqa: E402

# First Party
from lmcache.integration.vllm.kv_cache_groups import (  # noqa: E402
    get_tokens_per_block,
    is_scratch_spec,
)
from lmcache.integration.vllm.lmcache_mp_metadata import (  # noqa: E402
    LMCacheMPRequestMetadata,
    LMCacheMPRequestTracker,
)


def _tracker(prompt_len: int = 1200) -> LMCacheMPRequestTracker:
    request = SimpleNamespace(
        request_id="req-0",
        cache_salt="",
        prompt_token_ids=list(range(prompt_len)),
        all_token_ids=ConstantList(list(range(prompt_len))),
        mm_features=[],
        sampling_params=SimpleNamespace(extra_args=None),
    )
    return LMCacheMPRequestTracker(request)


def test_scratch_spec_detection_and_tokens_per_block():
    scratch = SimpleNamespace(block_size=128, prefix_cacheable=False)
    cacheable = SimpleNamespace(block_size=128, prefix_cacheable=True)
    legacy = SimpleNamespace(block_size=128)  # older vLLM: no attribute
    assert is_scratch_spec(scratch)
    assert not is_scratch_spec(cacheable)
    assert not is_scratch_spec(legacy)
    assert get_tokens_per_block(scratch, dcp_size=1) == 0
    assert get_tokens_per_block(cacheable, dcp_size=1) == 128


def test_scratch_group_does_not_zero_out_store_chunks():
    """A store must proceed when the scratch group has no tracked blocks.

    Regression for the field failure where every chunk contained an
    all-null scratch group: the per-group min collapsed to zero tokens and
    GetStoreMetadata returned None every step, so nothing ever reached L1.
    """
    tracker = _tracker()
    # Attention group 0 covers tokens; scratch group 1 has no blocks at all.
    tracker.append_block_ids(([10, 11], ()))
    tracker.increase_num_scheduled_tokens(1200)

    meta = LMCacheMPRequestMetadata.GetStoreMetadata(tracker, 256, [256, 0])

    assert meta is not None
    assert meta.direction == "STORE"
    assert meta.op.start == 0
    assert meta.op.end == 1024  # 4 full chunks of 256
    assert meta.op.block_ids[0] == [10, 11]
    assert meta.op.block_ids[1] == []  # scratch slices empty, never stores
    assert tracker.num_stored_tokens == 1024


def test_relocated_speculative_block_is_nulled():
    """A block vLLM relocates to the tail keeps its id; its old slot nulls."""
    tracker = _tracker(337)
    tracker.append_block_ids(([50], [10, 11, 12, 13]), relocation_window=4)
    tracker.increase_num_scheduled_tokens(100)
    tracker.append_block_ids(([51], [15]), relocation_window=4)
    tracker.increase_num_scheduled_tokens(100)
    tracker.append_block_ids(([52], [12, 16]), relocation_window=4)
    tracker.increase_num_scheduled_tokens(137)
    assert tracker.allocated_block_ids[1] == [10, 11, 0, 13, 15, 12, 16]


def test_scratch_group_recovery_alignment():
    """Slicing skips zero-span groups instead of raising on modulo-by-zero."""
    tracker = _tracker(512)
    tracker.append_block_ids(([10, 11], ()))
    tracker.increase_num_scheduled_tokens(512)
    meta = LMCacheMPRequestMetadata.GetStoreMetadata(tracker, 256, [256, 0])
    assert meta is not None
    assert torch.tensor(meta.op.block_ids[1]).numel() == 0
