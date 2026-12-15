# SPDX-License-Identifier: Apache-2.0
"""CUDA write scopes select optional storage capabilities without GPU hardware."""

# Standard
from collections.abc import Iterator
from contextlib import contextmanager
from unittest.mock import Mock

# Third Party
import pytest

# First Party
from lmcache.v1.memory_management import GDSMemoryObject, MemoryObj
from lmcache.v1.platform.devices.cuda import write_group


def test_native_write_scope_preserves_producer_and_terminal_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The storage scope encloses producer submission and always closes it."""
    events: list[str] = []

    class Backend:
        @contextmanager
        def write_group(self, raw_stream: int) -> Iterator[None]:
            assert raw_stream == 7
            events.append("begin")
            try:
                yield
            finally:
                events.append("storage_fence")

    obj = Mock(spec=GDSMemoryObject)
    obj.get_l1_manager.return_value = 9
    context = Mock(backend=Backend())
    monkeypatch.setattr(write_group, "get_l1_gds_context", lambda owner: context)
    with pytest.raises(ValueError, match="producer"):
        with write_group.write_group_scope([None, obj], 7):
            events.append("producer")
            raise ValueError("producer")
    assert events == ["begin", "producer", "storage_fence"]


@pytest.mark.parametrize("slab", [False, True])
def test_unsupported_storage_uses_ordinary_transfer(
    monkeypatch: pytest.MonkeyPatch, slab: bool
) -> None:
    """RAM and other GDS backends do not acquire native write scopes."""
    obj = Mock(spec=GDSMemoryObject if slab else MemoryObj)
    monkeypatch.setattr(
        write_group, "get_l1_gds_context", lambda owner: Mock(backend=object())
    )
    with write_group.write_group_scope([None, obj], 7):
        pass


@pytest.mark.parametrize("write", [False, True])
def test_cuda_transfer_closes_scope_before_returning_receipts(
    monkeypatch: pytest.MonkeyPatch, write: bool
) -> None:
    """The CUDA entry point fences a store group before MP sees its receipts."""
    # First Party
    from lmcache.v1.platform.base.cache_context import BaseCacheContext
    from lmcache.v1.platform.devices.cuda.cache_context import GPUCacheContext
    import lmcache.lmcache_native as native

    events: list[str] = []

    class Backend:
        @contextmanager
        def write_group(self, raw_stream: int) -> Iterator[None]:
            assert raw_stream == 7
            events.append("begin")
            try:
                yield
            finally:
                events.append("end")

    obj = Mock(spec=GDSMemoryObject)
    monkeypatch.setattr(
        write_group, "get_l1_gds_context", lambda owner: Mock(backend=Backend())
    )
    receipt = Mock()

    def transfer(self: object, *args: object, **kwargs: object) -> list[object]:
        events.append("transfer")
        return [receipt]

    monkeypatch.setattr(BaseCacheContext, "transfer_object_group", transfer)
    context = GPUCacheContext.__new__(GPUCacheContext)
    context.cuda_stream_ = Mock(cuda_stream=7)
    result = context.transfer_object_group(
        [],
        [obj],
        object_group_id=0,
        batch_size=1,
        skip_first_n_tokens=0,
        direction=native.TransferDirection.D2H
        if write
        else native.TransferDirection.H2D,
        transfer_key="store-test",
    )
    assert result == [receipt]
    assert events == (["begin", "transfer", "end"] if write else ["transfer"])
