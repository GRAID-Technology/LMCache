# SPDX-License-Identifier: Apache-2.0
"""vLLM-free coverage for the Mamba unified-state view edit.

Companion to `test_vllm_mamba_unified_view_layouts.py`: drives
`_MambaUnifiedViewEdit.apply` directly with a minimal spec stub so the
blocks-first layouts (BLNHC / BLHNC) are exercised even when vLLM is not
installed in the test environment.
"""

# Standard
from enum import Enum
from types import ModuleType, SimpleNamespace
from typing import cast
import sys

# Third Party
import pytest
import torch

# Stub the tiny vLLM enum surface imported at the top of
# kv_cache_group_edits.py so this test can run without a vLLM install.
if "vllm.v1.kv_cache_interface" not in sys.modules:
    _iface = ModuleType("vllm.v1.kv_cache_interface")

    class _StubKind(str, Enum):
        FULL_ATTENTION = "FULL_ATTENTION"
        SLIDING_WINDOW = "SLIDING_WINDOW"
        CHUNKED_LOCAL_ATTENTION = "CHUNKED_LOCAL_ATTENTION"
        SINK_FULL_ATTENTION = "SINK_FULL_ATTENTION"
        CROSS_ATTENTION = "CROSS_ATTENTION"
        MLA_ATTENTION = "MLA_ATTENTION"
        MAMBA = "MAMBA"
        ENCODER_ONLY = "ENCODER_ONLY"

    _iface.__dict__.update(
        KVCacheConfig=object,
        KVCacheSpec=object,
        KVCacheSpecKind=_StubKind,
        get_kv_cache_spec_kind=lambda spec: getattr(
            spec, "kind", _StubKind.ENCODER_ONLY
        ),
    )
    for _name in ("vllm", "vllm.v1"):
        sys.modules.setdefault(_name, ModuleType(_name))
    sys.modules["vllm.v1.kv_cache_interface"] = _iface

# First Party
from lmcache.integration.vllm.kv_cache_group_edits import _MambaUnifiedViewEdit
from lmcache.v1.common.utils import LayoutHints

NUM_BLOCKS = 3
BLOCK_SIZE = 16
STATE_ROW = 8000
BLOCK_STEP = 8064
HEAD_SIZE = 504


@pytest.mark.parametrize(
    ("kv_layout", "inner_shape"),
    [
        ("NHD", (BLOCK_SIZE, 1, HEAD_SIZE)),
        ("HND", (1, BLOCK_SIZE, HEAD_SIZE)),
        ("BLNHC", (BLOCK_SIZE, 1, HEAD_SIZE)),
        ("BLHNC", (1, BLOCK_SIZE, HEAD_SIZE)),
    ],
)
def test_mamba_unified_view_accepts_blocks_first(
    kv_layout: str, inner_shape: tuple[int, int, int]
) -> None:
    """BLNHC views like NHD and BLHNC like HND, over the same storage."""
    storage = torch.zeros(NUM_BLOCKS * BLOCK_STEP, dtype=torch.bfloat16)
    kv_cache = storage.as_strided(
        (NUM_BLOCKS, 1, 1, STATE_ROW), (BLOCK_STEP, STATE_ROW, STATE_ROW, 1)
    )
    spec = SimpleNamespace(
        block_size=BLOCK_SIZE,
        page_size_bytes=BLOCK_STEP * storage.element_size(),
    )

    edited = _MambaUnifiedViewEdit().apply(
        spec,  # type: ignore[arg-type]
        kv_cache,
        cast(LayoutHints, {"kv_layout": kv_layout}),
    )

    assert tuple(edited.shape) == (NUM_BLOCKS, *inner_shape)
    assert edited.stride(0) == BLOCK_STEP
    assert edited.data_ptr() == kv_cache.data_ptr()


def test_mamba_unified_view_rejects_unknown_layout() -> None:
    """An unknown layout still fails loudly instead of guessing."""
    storage = torch.zeros(NUM_BLOCKS * BLOCK_STEP, dtype=torch.bfloat16)
    kv_cache = storage.as_strided(
        (NUM_BLOCKS, 1, 1, STATE_ROW), (BLOCK_STEP, STATE_ROW, STATE_ROW, 1)
    )
    spec = SimpleNamespace(
        block_size=BLOCK_SIZE,
        page_size_bytes=BLOCK_STEP * storage.element_size(),
    )

    with pytest.raises(ValueError, match="Unsupported kv_layout"):
        _MambaUnifiedViewEdit().apply(
            spec,  # type: ignore[arg-type]
            kv_cache,
            cast(LayoutHints, {"kv_layout": "BHLNC"}),
        )
