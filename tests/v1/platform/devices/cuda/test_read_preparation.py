# SPDX-License-Identifier: Apache-2.0
"""Optional CUDA preparation uses existing workspace geometry and backend capability."""

# Standard
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock
import errno

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.memory_management import GDSMemoryObject, MemoryObj
from lmcache.v1.platform.devices.cuda import cache_context, read_preparation
from lmcache.v1.platform.devices.cuda.cache_context import GPUCacheContext


class GeometryContext(GPUCacheContext):
    """Minimal public cache-context geometry without CUDA allocation or IPC."""

    def __init__(self) -> None:
        """Supply two existing group buffers and a registered stream."""
        self.device_ = torch.device("cuda:1")
        self.cuda_stream_ = SimpleNamespace(cuda_stream=71)
        self.kv_layer_groups_manager_ = SimpleNamespace(num_object_groups=2)
        self.buffers = [
            torch.empty(32, dtype=torch.uint8),
            torch.empty(64, dtype=torch.uint8),
        ]

    @property
    def max_batch_size(self) -> int:
        """Expose four existing staging slots."""
        return 4

    def get_temp_object_group_buffer(
        self,
        batch_idx: int,
        object_group_idx: int,
    ) -> torch.Tensor:
        """Return the existing first-slot group buffer."""
        return self.buffers[object_group_idx]


@pytest.fixture
def cuda_context(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace CUDA context selectors with observable CPU context managers."""
    monkeypatch.setattr(
        read_preparation,
        "torch_dev",
        SimpleNamespace(
            device=Mock(side_effect=lambda device: nullcontext()),
            stream=Mock(side_effect=lambda stream: nullcontext()),
        ),
        raising=False,
    )


def slab_object() -> Mock:
    """Represent a locked slab allocation by its public offset and size."""
    obj = Mock(spec=GDSMemoryObject)
    obj.slab_offset = 8192
    obj.get_size.return_value = 4096
    return obj


def test_context_uses_largest_group_and_entire_staging_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    create = Mock(return_value=object())
    monkeypatch.setattr(
        cache_context, "create_read_preparation_pool", create, raising=False
    )
    context = GeometryContext()
    obj = slab_object()
    result = context.create_read_preparation_pool(obj)
    assert result is create.return_value
    assert context.read_preparation_stream == 71
    assert create.call_args.args == (obj, context.device, context.stream, 64, 384)


def test_object_adapter_submits_slab_offset_and_preserves_operation(
    cuda_context: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = SimpleNamespace(create_read_pool=Mock())
    native_pool = backend.create_read_pool.return_value
    monkeypatch.setattr(
        read_preparation,
        "get_l1_gds_context",
        Mock(return_value=SimpleNamespace(backend=backend)),
        raising=False,
    )
    obj = slab_object()
    pool = read_preparation.create_read_preparation_pool(
        obj, torch.device("cuda:1"), SimpleNamespace(cuda_stream=71), 8192, 32768
    )
    assert pool is not None
    backend.create_read_pool.assert_called_once_with(71, 8192, 32768)
    assert pool.prepare(obj) is native_pool.prepare.return_value
    native_pool.prepare.assert_called_once_with(4096, 8192)
    pool.close()
    native_pool.close.assert_called_once()


@pytest.mark.parametrize("code", [errno.EAGAIN, errno.EIO])
def test_optional_pool_pressure_declines_but_io_errors_propagate(
    cuda_context: None,
    monkeypatch: pytest.MonkeyPatch,
    code: int,
) -> None:
    """Resource pressure may use normal reads; an IO failure must remain visible."""
    backend = SimpleNamespace(
        create_read_pool=Mock(side_effect=OSError(code, "admission"))
    )
    monkeypatch.setattr(
        read_preparation,
        "get_l1_gds_context",
        Mock(return_value=SimpleNamespace(backend=backend)),
    )
    args = (
        slab_object(),
        torch.device("cuda:1"),
        SimpleNamespace(cuda_stream=71),
        8192,
        32768,
    )
    if code == errno.EAGAIN:
        assert read_preparation.create_read_preparation_pool(*args) is None
    else:
        with pytest.raises(OSError) as raised:
            read_preparation.create_read_preparation_pool(*args)
        assert raised.value.errno == code


@pytest.mark.parametrize("kind", ["host_object", "legacy_backend"])
def test_unsupported_objects_and_backends_decline_without_native_allocation(
    cuda_context: None,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
) -> None:
    backend = SimpleNamespace()
    resolve = Mock(return_value=SimpleNamespace(backend=backend))
    monkeypatch.setattr(read_preparation, "get_l1_gds_context", resolve, raising=False)
    obj = Mock(spec=MemoryObj) if kind == "host_object" else slab_object()
    assert (
        read_preparation.create_read_preparation_pool(
            obj, torch.device("cuda:1"), SimpleNamespace(cuda_stream=71), 8192, 32768
        )
        is None
    )
    read_preparation.torch_dev.device.assert_not_called()
    if kind == "host_object":
        resolve.assert_not_called()
