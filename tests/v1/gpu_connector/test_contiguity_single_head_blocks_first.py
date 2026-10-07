# SPDX-License-Identifier: Apache-2.0
"""Contiguity recovery for size-1 dims under blocks-first layouts.

vLLM BLNHC with one KV head exposes shape=(NB, 1, BS, HS) whose head and
token dims tie on stride (head_size). The stride sort previously kept the
size-1 dim before the 8-element token dim, making the dim-0-padded view's
interior-dim check compare 140 != 8 * 140 and reject a valid layout.
Ties must place the size-1 dim innermost, matching the shape the
contiguous branch re-derives from strides.
"""

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.gpu_connector.kv_format.contiguity import (
    attempt_permute_to_contiguous_view,
)


def make_single_head_blocks_first_view() -> torch.Tensor:
    """Dim-0-padded BLNHC-with-one-head view, shaped like the field report."""
    NB, NH, BS, HS = 230, 1, 8, 140
    block_step = 11315200
    # Field-shaped storage: 230 blocks at the full per-block step.
    storage = torch.zeros(NB * block_step, dtype=torch.bfloat16)
    return storage.as_strided(
        (NB, NH, BS, HS),
        (block_step, HS, HS, 1),
    )


def test_single_head_blocks_first_padded_view_is_recovered_zero_copy():
    view = make_single_head_blocks_first_view()
    assert not view.is_contiguous()

    out = attempt_permute_to_contiguous_view(view)

    # Same storage, no copy.
    assert out.data_ptr() == view.data_ptr()
    # Addressing unchanged; dim-1 padding travels in stride(0) untouched.
    assert out.stride() == view.stride()
    # Storage offset and dtype preserved.
    assert out.storage_offset() == view.storage_offset()
    assert out.dtype == view.dtype


def test_tie_break_matches_contiguous_branch_shape():
    """For a tight (unpadded) view, the recovered shape equals the
    contiguous branch's stride-truthful shape."""
    storage = torch.zeros(230 * 1 * 8 * 140, dtype=torch.bfloat16)
    view = storage.as_strided((230, 1, 8, 140), (8 * 140, 140, 140, 1))
    assert view.is_contiguous()

    out = attempt_permute_to_contiguous_view(view)

    assert tuple(out.shape) == (230, 8, 1, 140)
    assert out.data_ptr() == view.data_ptr()


def test_interior_dim_padding_still_fails_loudly():
    """Genuine interior-dim padding is unrelated to size-1 tie handling
    and must still be rejected."""
    # dim-1 stride 512 != tight 32: real interior padding on a 4-D tensor
    # with contiguous innermost dim and tight last two dims.
    # Storage covers the last element: 1536 + 2*512 + 3*8 + 8.
    storage = torch.zeros(2600, dtype=torch.bfloat16)
    padded = storage.as_strided((2, 3, 4, 8), (1536, 512, 8, 1))
    assert not padded.is_contiguous()

    with pytest.raises(ValueError, match="interior-dim padding"):
        attempt_permute_to_contiguous_view(padded)
