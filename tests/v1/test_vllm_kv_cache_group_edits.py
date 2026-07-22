# SPDX-License-Identifier: Apache-2.0
# Standard
from collections.abc import Iterator
from dataclasses import dataclass, field
from enum import Enum
import importlib
import sys
import types

# Third Party
import pytest
import torch


class FakeKVCacheSpecKind(Enum):
    FULL_ATTENTION = "full"
    SLIDING_WINDOW = "sliding_window"
    CHUNKED_LOCAL_ATTENTION = "chunked_local"
    SINK_FULL_ATTENTION = "sink_full"
    MLA_ATTENTION = "mla"
    CROSS_ATTENTION = "cross"
    MAMBA = "mamba"


@dataclass
class FakeKVCacheSpec:
    kind: FakeKVCacheSpecKind
    block_size: int = 16
    mamba_cache_mode: str = "none"
    page_size_bytes: int = 0


@dataclass
class FakeUniformTypeKVCacheSpecs:
    kv_cache_specs: dict[str, FakeKVCacheSpec] = field(default_factory=dict)


@dataclass
class FakeKVCacheGroup:
    layer_names: list[str]
    kv_cache_spec: object


@dataclass
class FakeKVCacheConfig:
    kv_cache_groups: list[FakeKVCacheGroup]
    has_mamba_layers: bool = False


def fake_get_kv_cache_spec_kind(spec: FakeKVCacheSpec) -> FakeKVCacheSpecKind:
    """Return the fake spec kind for tests."""
    return spec.kind


@pytest.fixture
def kv_cache_group_edits(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[types.ModuleType]:
    """Import the edits module against a small fake vLLM KV cache interface."""
    module_name = "lmcache.integration.vllm.kv_cache_group_edits"
    original_module = sys.modules.pop(module_name, None)

    vllm_module = types.ModuleType("vllm")
    vllm_v1_module = types.ModuleType("vllm.v1")
    interface_module = types.ModuleType("vllm.v1.kv_cache_interface")
    interface_module.KVCacheConfig = FakeKVCacheConfig
    interface_module.KVCacheSpec = FakeKVCacheSpec
    interface_module.KVCacheSpecKind = FakeKVCacheSpecKind
    interface_module.get_kv_cache_spec_kind = fake_get_kv_cache_spec_kind

    monkeypatch.setitem(sys.modules, "vllm", vllm_module)
    monkeypatch.setitem(sys.modules, "vllm.v1", vllm_v1_module)
    monkeypatch.setitem(
        sys.modules,
        "vllm.v1.kv_cache_interface",
        interface_module,
    )

    module = importlib.import_module(module_name)
    try:
        yield module
    finally:
        sys.modules.pop(module_name, None)
        if original_module is not None:
            sys.modules[module_name] = original_module


def test_validate_kv_cache_groups_allows_mamba_align(
    kv_cache_group_edits: types.ModuleType,
) -> None:
    """Mamba groups in align mode are valid because they expose snapshots."""
    config = FakeKVCacheConfig(
        kv_cache_groups=[
            FakeKVCacheGroup(
                ["layer.0"],
                FakeKVCacheSpec(
                    kind=FakeKVCacheSpecKind.MAMBA,
                    mamba_cache_mode="align",
                ),
            )
        ],
        has_mamba_layers=True,
    )

    kv_cache_group_edits.validate_kv_cache_groups(config)


def test_validate_kv_cache_groups_rejects_mamba_none_with_flag_hint(
    kv_cache_group_edits: types.ModuleType,
) -> None:
    """Non-align Mamba mode is rejected with the vLLM flag needed to fix it."""
    config = FakeKVCacheConfig(
        kv_cache_groups=[
            FakeKVCacheGroup(
                ["layer.0"],
                FakeKVCacheSpec(kind=FakeKVCacheSpecKind.MAMBA),
            )
        ],
        has_mamba_layers=True,
    )

    with pytest.raises(ValueError) as exc_info:
        kv_cache_group_edits.validate_kv_cache_groups(
            config,
            mamba_cache_mode="none",
            enable_prefix_caching=False,
        )

    message = str(exc_info.value)
    assert "group 0: MambaSpec with mamba_cache_mode='none'" in message
    assert "mamba_cache_mode='none'" in message
    assert "enable_prefix_caching=False" in message
    assert "--enable-prefix-caching" in message
    assert "--mamba-cache-mode align" in message


def test_validate_kv_cache_groups_uses_runtime_mamba_mode(
    kv_cache_group_edits: types.ModuleType,
) -> None:
    """Runtime mode is authoritative when vLLM specs still say none."""
    config = FakeKVCacheConfig(
        kv_cache_groups=[
            FakeKVCacheGroup(
                ["layer.0"],
                FakeKVCacheSpec(kind=FakeKVCacheSpecKind.MAMBA),
            )
        ],
        has_mamba_layers=True,
    )

    kv_cache_group_edits.validate_kv_cache_groups(
        config,
        mamba_cache_mode="align",
    )


@pytest.mark.parametrize(
    ("kv_cache", "expected_shape"),
    [
        (
            torch.arange(9 * 2 * 4 * 1 * 2, dtype=torch.float32).reshape(
                9,
                2,
                4,
                1,
                2,
            ),
            (3, 2, 12, 1, 2),
        ),
        (
            torch.arange(2 * 9 * 4 * 1 * 2, dtype=torch.float32).reshape(
                2,
                9,
                4,
                1,
                2,
            ),
            (2, 3, 12, 1, 2),
        ),
    ],
)
def test_apply_kv_cache_group_edits_reviews_subpaged_attention_layouts(
    kv_cache_group_edits: types.ModuleType,
    kv_cache: torch.Tensor,
    expected_shape: tuple[int, int, int, int, int],
) -> None:
    """Subpaged attention edits preserve both supported K/V axis orders."""
    config = FakeKVCacheConfig(
        kv_cache_groups=[
            FakeKVCacheGroup(
                ["layer.0"],
                FakeKVCacheSpec(
                    kind=FakeKVCacheSpecKind.FULL_ATTENTION,
                    block_size=12,
                    page_size_bytes=2 * 12 * 1 * 2 * kv_cache.element_size(),
                ),
            )
        ],
        has_mamba_layers=True,
    )

    edited = kv_cache_group_edits.apply_kv_cache_group_edits(
        config,
        {"layer.0": kv_cache},
        layout_hints={},
        mamba_cache_mode="align",
        enable_prefix_caching=True,
    )

    edited_cache = edited["layer.0"]
    assert edited_cache.shape == expected_shape
    assert edited_cache.data_ptr() == kv_cache.data_ptr()
    assert torch.equal(edited_cache.flatten(), kv_cache.flatten())


def test_apply_kv_cache_group_edits_reviews_permuted_kv_first_layout(
    kv_cache_group_edits: types.ModuleType,
) -> None:
    """A K/V-first view of block-first storage is restored without copying."""
    block_first = torch.arange(9 * 2 * 4 * 1 * 2, dtype=torch.float32).reshape(
        9,
        2,
        4,
        1,
        2,
    )
    kv_cache = block_first.permute(1, 0, 2, 3, 4)
    config = FakeKVCacheConfig(
        kv_cache_groups=[
            FakeKVCacheGroup(
                ["layer.0"],
                FakeKVCacheSpec(
                    kind=FakeKVCacheSpecKind.FULL_ATTENTION,
                    block_size=12,
                    page_size_bytes=2 * 12 * 1 * 2 * kv_cache.element_size(),
                ),
            )
        ],
        has_mamba_layers=True,
    )

    edited = kv_cache_group_edits.apply_kv_cache_group_edits(
        config,
        {"layer.0": kv_cache},
        layout_hints={},
        mamba_cache_mode="align",
        enable_prefix_caching=True,
    )

    edited_cache = edited["layer.0"]
    assert edited_cache.shape == (3, 2, 12, 1, 2)
    assert edited_cache.data_ptr() == kv_cache.data_ptr()
    assert torch.equal(edited_cache.flatten(), block_first.flatten())


def test_apply_kv_cache_group_edits_restrides_kv_plane_contiguous_layout(
    kv_cache_group_edits: types.ModuleType,
) -> None:
    """A non-contiguous K/V-first tensor with contiguous pages stays K/V-first."""
    base = torch.arange(2 * 9 * 4 * 1 * 4, dtype=torch.float32).reshape(
        2,
        9,
        4,
        1,
        4,
    )
    kv_cache = base[..., ::2]
    config = FakeKVCacheConfig(
        kv_cache_groups=[
            FakeKVCacheGroup(
                ["layer.0"],
                FakeKVCacheSpec(
                    kind=FakeKVCacheSpecKind.FULL_ATTENTION,
                    block_size=12,
                    page_size_bytes=2 * 12 * 1 * 2 * kv_cache.element_size(),
                ),
            )
        ],
        has_mamba_layers=True,
    )

    edited = kv_cache_group_edits.apply_kv_cache_group_edits(
        config,
        {"layer.0": kv_cache},
        layout_hints={},
        mamba_cache_mode="align",
        enable_prefix_caching=True,
    )

    edited_cache = edited["layer.0"]
    assert edited_cache.shape == (2, 3, 12, 1, 2)
    assert edited_cache.data_ptr() == kv_cache.data_ptr()
    assert edited_cache.stride() == (144, 48, 4, 4, 2)


def test_validate_kv_cache_groups_aggregates_uniform_spec_errors(
    kv_cache_group_edits: types.ModuleType,
) -> None:
    """Uniform groups report every unsupported leaf spec in one exception."""
    config = FakeKVCacheConfig(
        kv_cache_groups=[
            FakeKVCacheGroup(
                ["layer.0", "layer.1"],
                FakeUniformTypeKVCacheSpecs(
                    {
                        "layer.0": FakeKVCacheSpec(
                            kind=FakeKVCacheSpecKind.CROSS_ATTENTION
                        ),
                        "layer.1": FakeKVCacheSpec(kind=FakeKVCacheSpecKind.MAMBA),
                    }
                ),
            )
        ],
        has_mamba_layers=True,
    )

    with pytest.raises(ValueError) as exc_info:
        kv_cache_group_edits.validate_kv_cache_groups(config)

    message = str(exc_info.value)
    assert "group 0: CrossAttentionSpec" in message
    assert "group 0: MambaSpec with mamba_cache_mode='none'" in message
