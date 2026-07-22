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


class FakeKVCacheSpecKind(Enum):
    FULL_ATTENTION = "full"
    SLIDING_WINDOW = "sliding_window"
    CHUNKED_LOCAL_ATTENTION = "chunked_local"
    SINK_FULL_ATTENTION = "sink_full"
    CROSS_ATTENTION = "cross"
    MAMBA = "mamba"


@dataclass
class FakeKVCacheSpec:
    kind: FakeKVCacheSpecKind
    block_size: int = 16
    mamba_cache_mode: str = "none"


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
