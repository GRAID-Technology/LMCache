# SPDX-License-Identifier: Apache-2.0
"""Lookup prefetch owns one GPU destination per rank through terminal scatter."""

# Standard
from contextlib import nullcontext
from dataclasses import replace
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.common.custom_types import IPCCacheServerKey
from lmcache.v1.distributed.api import L1BackendType, ObjectKey, ShardReplicationDesc
from lmcache.v1.gpu_connector.gds_backends.base import GDSUncertainCompletionError
from lmcache.v1.memory_management import GDSMemoryObject
from lmcache.v1.multiprocess.object_group_transfer import lookup_read_prefetch


@pytest.fixture
def prefetch_case(monkeypatch: pytest.MonkeyPatch) -> tuple:
    """Provide in-memory DMA destinations and separate rank object identities."""
    storage = Mock()
    storage.l1_managers.return_value = [
        Mock(
            backend_type=L1BackendType.GDS,
            l1_manager_id=1,
            config=SimpleNamespace(read_ttl_seconds=300),
        )
    ]
    gds = Mock()
    gds.supports_lookup_prefetch = True
    gds.allocate_lookup_prefetch_workspace.side_effect = lambda device: torch.empty(
        8192, dtype=torch.uint8
    )
    monkeypatch.setattr(lookup_read_prefetch, "get_l1_gds_context", lambda _: gds)
    monkeypatch.setattr(
        "lmcache.v1.platform.stream.create_background_stream", lambda device: None
    )
    monkeypatch.setattr(
        "lmcache.v1.platform.stream.stream_context",
        lambda device, stream: nullcontext(),
    )
    key = IPCCacheServerKey("model", 2, None, b"", 0, 0, "req")
    objects = {}
    for rank in range(2):
        obj = Mock(spec=GDSMemoryObject)
        obj.get_size.return_value = 4096
        obj.get_l1_manager.return_value = 1
        obj_key = ObjectKey(b"hash", "model", ObjectKey.ComputeKVRank(2, rank, 2, rank))
        objects[obj_key] = obj
    storage.unsafe_read.side_effect = lambda keys, l1_owners: (
        keys,
        [objects[k] for k in keys],
    )
    storage.acquire_io_pins.side_effect = lambda pinned, read_deadline: list(pinned)
    return storage, gds, key, objects


def test_starts_before_retrieve_and_reserves_each_rank_until_scatter(
    prefetch_case: tuple,
) -> None:
    """Both ranks start early, and a second request cannot reuse a claimed slot."""
    storage, gds, key, objects = prefetch_case
    dispatched = Event()

    def dma(pairs: list) -> list:
        [(obj, dst)] = pairs
        dst.fill_(7)
        dispatched.set()
        return [Mock()]

    gds.prefetch_reads.side_effect = dma
    prefetch = lookup_read_prefetch.LookupReadPrefetch(storage)
    for rank in range(2):
        assert prefetch.register(rank, "model", 2, rank, torch.device("cpu"))
    owners = dict.fromkeys(objects, 1)
    shards = ShardReplicationDesc()
    try:
        prefetch.start(key, owners, shards, None)
        assert dispatched.wait(timeout=2), "DMA must begin without RETRIEVE"
        a = prefetch.take(0, "req")
        b = prefetch.take(1, "req")
        assert a is not None and b is not None
        assert list(a.buffers) == [list(objects.values())[0]]
        assert list(b.buffers) == [list(objects.values())[1]]
        assert all(
            int(buf[0]) == 7 for result in (a, b) for buf in result.buffers.values()
        )
        again = replace(key, request_id="next")
        prefetch.start(again, owners, shards, None)
        assert prefetch.take(0, "next") is None
        assert prefetch.take(1, "next") is None
        prefetch.release(0, a.ticket)
        prefetch.release(1, b.ticket)
        prefetch.start(again, owners, shards, None)
        c = prefetch.take(0, "next")
        assert c is not None
        prefetch.release(0, a.ticket)
        prefetch.start(replace(key, request_id="third"), owners, shards, None)
        assert prefetch.take(0, "third") is None
        prefetch.release(0, c.ticket)
    finally:
        prefetch.close()


def test_uncertain_dma_retains_workspace_and_slab_pins(prefetch_case: tuple) -> None:
    """A request cannot recycle a workspace while DMA may still be active."""
    storage, gds, key, objects = prefetch_case
    gds.prefetch_reads.side_effect = GDSUncertainCompletionError("still active")
    prefetch = lookup_read_prefetch.LookupReadPrefetch(storage)
    assert prefetch.register(0, "model", 2, 0, torch.device("cpu"))
    owners = dict.fromkeys(objects, 1)
    prefetch.start(key, owners, ShardReplicationDesc(), None)
    try:
        with pytest.raises(GDSUncertainCompletionError, match="still active"):
            prefetch.take(0, "req")
        prefetch.discard("req")
        prefetch.start(
            replace(key, request_id="other"), owners, ShardReplicationDesc(), None
        )
        assert prefetch.take(0, "other") is None
        assert gds.prefetch_reads.call_count == 1
        storage.release_io_pins.assert_not_called()
        with pytest.raises(GDSUncertainCompletionError, match="still active"):
            prefetch.unregister(0)
        gds.release_direct_read_workspace.assert_not_called()
    finally:
        prefetch.close()


def test_cancelled_read_holds_pins_until_dma_drains(prefetch_case: tuple) -> None:
    """Cancellation prevents claiming the data and keeps the in-flight slot busy."""
    storage, gds, key, objects = prefetch_case
    submitted = Event()
    complete = Event()

    def dma(pairs: list) -> list:
        submitted.set()
        assert complete.wait(timeout=5)
        return [Mock()]

    gds.prefetch_reads.side_effect = dma
    prefetch = lookup_read_prefetch.LookupReadPrefetch(storage)
    assert prefetch.register(0, "model", 2, 0, torch.device("cpu"))
    owners = dict.fromkeys(objects, 1)
    shards = ShardReplicationDesc()
    try:
        prefetch.start(key, owners, shards, None)
        assert submitted.wait(timeout=2)
        prefetch.discard("req")
        assert prefetch.take(0, "req") is None
        prefetch.start(replace(key, request_id="next"), owners, shards, None)
        assert prefetch.take(0, "next") is None
        storage.release_io_pins.assert_not_called()

        complete.set()
        prefetch.unregister(0)
        storage.release_io_pins.assert_called_once()
        gds.release_direct_read_workspace.assert_called_once()
    finally:
        complete.set()
        prefetch.close()


def test_close_stops_admission_before_taking_io_pins(prefetch_case: tuple) -> None:
    """An incoming lookup during shutdown cannot retain slab I/O pins."""
    storage, gds, key, objects = prefetch_case
    prefetch = lookup_read_prefetch.LookupReadPrefetch(storage)
    assert prefetch.register(0, "model", 2, 0, torch.device("cpu"))
    prefetch.close()

    prefetch.start(key, dict.fromkeys(objects, 1), ShardReplicationDesc(), None)

    storage.acquire_io_pins.assert_not_called()
    gds.prefetch_reads.assert_not_called()
    assert prefetch.take(0, "req") is None
    prefetch.unregister(0)
