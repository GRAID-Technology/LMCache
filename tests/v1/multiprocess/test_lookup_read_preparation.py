# SPDX-License-Identifier: Apache-2.0
"""LOOKUP hands retained hits to read preparation before RETRIEVE."""

# Standard
from types import SimpleNamespace
from typing import cast
from unittest.mock import MagicMock
import time

# Third Party
import pytest
import torch

# First Party
from lmcache.lmcache_native import Bitmap
from lmcache.v1.common.custom_types import IPCCacheServerKey
from lmcache.v1.common.token_hasher import TokenHasher
from lmcache.v1.distributed.api import MemoryLayoutDesc, PrefetchHandle, PrefetchResult
from lmcache.v1.multiprocess.engine_context import (
    LayoutDescRegistry,
    MPCacheServerContext,
)
from lmcache.v1.multiprocess.modules.lookup import LookupModule
from lmcache.v1.multiprocess.session import SessionManager


@pytest.mark.parametrize(
    "release", ["free", "end", "retry", "cancel_pending", "free_before_poll", "expired"]
)
def test_lookup_starts_preparation_once_and_cancels_on_release(
    release: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A completed lookup prepares its retained keys and releases the lease."""
    chunk = 16
    hasher = TokenHasher(chunk)
    registry = LayoutDescRegistry()
    layout = MemoryLayoutDesc(shapes=[torch.Size([chunk, 8])], dtypes=[torch.uint8])
    registry.register(
        "model",
        1,
        layout,
        chunk_size=chunk,
        hash_algorithm="blake3",
        group_layout_descs={0: layout},
    )
    sessions = SessionManager(hasher, cleanup_interval=None)
    storage = MagicMock()
    storage.hierarchy_enabled = False
    preparation = MagicMock()
    bus = MagicMock()
    bus.has_subscribers.return_value = False
    deadline = time.monotonic() + 60
    retained = {}

    def submit(task, external_request_id):
        rows = task.key_groups
        hit_cells = []
        owners = {}
        for row in rows:
            bitmap = Bitmap(len(row.keys))
            for index, object_key in enumerate(row.keys):
                bitmap.set(index)
                owners[object_key] = 7
            hit_cells.append(bitmap)
        retained.update(owners)
        storage.query_prefetch_status.return_value = PrefetchResult(
            hit_cells=hit_cells,
            l1_hit_cells=[row.copy() for row in hit_cells],
            l2_hit_cells=[Bitmap(len(row)) for row in hit_cells],
            l1_owners=owners,
            read_deadline=deadline,
        )
        return PrefetchHandle(13, external_request_id, len(owners), time.monotonic())

    storage.submit_prefetch_task.side_effect = submit
    ctx = SimpleNamespace(
        storage_manager=storage,
        token_hasher=hasher,
        layout_desc_registry=registry,
        session_manager=sessions,
        event_bus=bus,
        chunk_size=chunk,
        get_read_owners=lambda request_id: retained,
        read_preparation=preparation,
    )
    module = LookupModule(cast(MPCacheServerContext, ctx))
    key = IPCCacheServerKey.from_token_ids(
        model_name="model",
        world_size=1,
        worker_id=None,
        token_ids=list(range(2 * chunk)),
        start=0,
        end=2 * chunk,
        request_id="request",
    )

    module.lookup(key, tp_size=1)
    if release == "free_before_poll":
        module.free_lookup_locks(key, tp_size=1)
        preparation.submit.assert_not_called()
        assert module.query_prefetch_status("request") == 0
        return
    if release in ("retry", "cancel_pending", "expired"):
        preparation.submit.side_effect = [None, object()]
        assert module.query_prefetch_status("request") is None
        if release == "expired":
            monkeypatch.setattr(time, "monotonic", lambda: deadline + 1)
            assert module.query_prefetch_status("request") == 0
            preparation.submit.assert_called_once()
            return
        if release == "cancel_pending":
            module.end_session("request")
            assert module.query_prefetch_status("request") == 0
            preparation.submit.assert_called_once()
            return
        assert module.wait_prefetch_status("request", 1.0) == 2 * chunk
        storage.query_prefetch_status.assert_called_once()
        storage.wait_prefetch_status.assert_not_called()
        assert preparation.submit.call_count == 2
        assert (
            preparation.submit.call_args_list[0] == preparation.submit.call_args_list[1]
        )
        assert module.query_prefetch_status("request") == 0
        return
    assert module.query_prefetch_status("request") == 2 * chunk
    preparation.submit.assert_called_once()
    spec = preparation.submit.call_args.args[0]
    assert spec.request_id == "request"
    assert spec.generation == 13
    assert spec.model_name == "model" and spec.world_size == 1
    assert set(spec.keys) == set(retained)
    assert dict(spec.owners) == retained
    assert spec.deadline == deadline
    assert module.query_prefetch_status("request") == 0
    preparation.submit.assert_called_once()

    if release == "free":
        module.free_lookup_locks(key, tp_size=1)
    else:
        module.end_session("request")
    preparation.cancel_request.assert_called_with("request")
