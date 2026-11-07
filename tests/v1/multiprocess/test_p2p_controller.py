# SPDX-License-Identifier: Apache-2.0
"""
Tests for P2PController lookup jobs, locks, discovery and adapter lifecycle.
"""

# Standard
from unittest.mock import MagicMock

# Third Party
import httpx
import pytest
import torch

# First Party
from lmcache.v1.common.transfer_channel.api import TransferChannelAddress
from lmcache.v1.distributed.api import (
    MemoryLayoutDesc,
    MemoryResidency,
    MemorySegment,
    MemoryTags,
    ObjectKey,
)
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.internal_api import L1IOPin
from lmcache.v1.distributed.l2_adapters.p2p_l2_adapter import P2PL2AdapterConfig
from lmcache.v1.mp_observability.event import EventType
from lmcache.v1.multiprocess.config import CoordinatorConfig, P2PConfig
from lmcache.v1.multiprocess.modules import p2p_controller
from lmcache.v1.multiprocess.modules.p2p_controller import (
    _MAX_MISSES,
    P2PController,
    _P2PState,
    _PeerInstance,
)

_INVALID = TransferChannelAddress(offset=-1, size=0)


def _make_key(i: int, object_group_id: int = 0) -> ObjectKey:
    return ObjectKey(
        chunk_hash=f"hash{i}".encode(),
        model_name="test_model",
        kv_rank=1,
        object_group_id=object_group_id,
    )


def _make_layout_desc() -> MemoryLayoutDesc:
    return MemoryLayoutDesc(
        shapes=[torch.Size([2, 3]), torch.Size([4])],
        dtypes=[torch.float16, torch.bfloat16],
    )


# ============================================================================
# TransferChannelAddress tests
# ============================================================================


def test_transfer_channel_address_validity():
    """A non-negative offset is valid; a negative one is not."""
    assert TransferChannelAddress(offset=128, size=64).is_valid()
    assert not TransferChannelAddress(offset=-1, size=0).is_valid()


# ============================================================================
# Server handler tests
# ============================================================================


def _make_controller() -> tuple[P2PController, MagicMock]:
    """Build a P2P-disabled controller (no thread / transfer channel)."""
    ctx = MagicMock()
    ctx.storage_manager.hierarchy_enabled = False
    manager = ctx.storage_manager.get_l1_manager_by_tags.return_value
    manager.reserve_read.side_effect = lambda keys: {
        key: (L1Error.KEY_NOT_EXIST, None) for key in keys
    }
    manager.get_capacity_bytes.return_value = 4096
    manager.get_l1_memory_desc.return_value.size = 4096
    controller = P2PController(
        ctx,
        P2PConfig(),
        CoordinatorConfig(),
        instance_id="self",
    )
    return controller, ctx


def _object(offset: int, layout: MemoryLayoutDesc) -> MagicMock:
    """Create a layout-compatible RAM allocation."""
    obj = MagicMock(shm_offset=offset, shm_byte_length=64)
    obj.get_shapes.return_value = layout.shapes
    obj.get_dtypes.return_value = layout.dtypes
    obj.get_physical_size.return_value = 64
    return obj


@pytest.mark.parametrize("pinned", [False, True])
def test_flat_lookup_serves_sparse_unequal_groups_in_request_order(
    pinned: bool,
) -> None:
    """Flat compact lookups serve only RAM, with no grouped or L2 prefetch."""
    controller, ctx = _make_controller()
    manager = ctx.storage_manager.get_l1_manager_by_tags.return_value
    keys = [_make_key(0, 1), _make_key(1, 0), _make_key(2, 1)]
    layout = _make_layout_desc()
    objects = {keys[0]: _object(100, layout), keys[2]: _object(300, layout)}
    manager.reserve_read.side_effect = lambda requested: {
        key: (L1Error.SUCCESS, objects[key])
        if key in objects
        else (L1Error.KEY_NOT_EXIST, None)
        for key in requested
    }
    manager.acquire_io_pin.side_effect = [L1IOPin(0, 1), L1IOPin(0, 2)]
    submit = controller.p2p_lookup_and_pin if pinned else controller.p2p_lookup_and_lock
    task_id = submit(keys, {0: layout, 1: layout})
    assert controller.p2p_query_lookup_results(task_id) == [
        TransferChannelAddress(100, 64),
        _INVALID,
        TransferChannelAddress(300, 64),
    ]
    ctx.storage_manager.submit_prefetch_task.assert_not_called()
    ctx.storage_manager.unsafe_read.assert_not_called()
    ctx.storage_manager.get_l1_manager_by_tags.assert_called_with(
        MemoryTags(MemorySegment.DRAM, MemoryResidency.LOCAL)
    )
    if pinned:
        controller.p2p_release_pins(task_id, keys)
    else:
        controller.p2p_unlock_objects([keys[0], keys[2]])
        manager.finish_read.assert_called_once_with([keys[0], keys[2]])


@pytest.mark.parametrize("pinned", [False, True])
def test_missing_layout_and_empty_lookup_return_misses(pinned: bool) -> None:
    controller, ctx = _make_controller()
    submit = controller.p2p_lookup_and_pin if pinned else controller.p2p_lookup_and_lock
    task = submit([_make_key(0, 3)], {0: _make_layout_desc()})
    assert controller.p2p_query_lookup_results(task) == [_INVALID]
    task = submit([], {})
    assert controller.p2p_query_lookup_results(task) == []
    assert controller.p2p_query_lookup_results(999) is None


@pytest.mark.parametrize("pinned", [False, True])
def test_incompatible_layout_releases_ram_reservation(pinned: bool) -> None:
    controller, ctx = _make_controller()
    manager = ctx.storage_manager.get_l1_manager_by_tags.return_value
    key = _make_key(0)
    obj = _object(100, MemoryLayoutDesc([], []))
    manager.reserve_read.side_effect = lambda keys: {key: (L1Error.SUCCESS, obj)}
    submit = controller.p2p_lookup_and_pin if pinned else controller.p2p_lookup_and_lock
    task = submit([key], {0: _make_layout_desc()})
    assert controller.p2p_query_lookup_results(task) == [_INVALID]
    manager.finish_read.assert_called_once_with([key])
    manager.acquire_io_pin.assert_not_called()


class _FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now


def test_queried_pin_lease_survives_timeout_and_idempotent_subset_release(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A lease retains physical pins past TTL, releasing only its own tokens."""
    clock = _FakeClock()
    monkeypatch.setattr(p2p_controller, "time", clock)
    controller, ctx = _make_controller()
    manager = ctx.storage_manager.get_l1_manager_by_tags.return_value
    keys = [_make_key(0), _make_key(1)]
    layout = _make_layout_desc()
    manager.reserve_read.side_effect = lambda requested: {
        key: (L1Error.SUCCESS, _object(100, layout)) for key in requested
    }
    manager.acquire_io_pin.side_effect = [L1IOPin(0, 1), L1IOPin(0, 2), L1IOPin(0, 3)]
    lease = controller.p2p_lookup_and_pin(keys, {0: layout})
    other = controller.p2p_lookup_and_pin([keys[0]], {0: layout})
    controller.p2p_query_lookup_results(lease)
    controller.p2p_query_lookup_results(other)
    clock.now += 3 * P2PConfig().lookup_timeout
    controller.p2p_lookup_and_pin([], {})
    manager.release_io_pin.assert_not_called()
    controller.p2p_release_pins(lease, [keys[0]])
    controller.p2p_release_pins(lease, [keys[0]])
    assert manager.release_io_pin.call_count == 1
    manager.release_io_pin.assert_called_with(L1IOPin(0, 1))
    controller.p2p_release_pins(lease, [keys[1]])
    assert controller.report_status()["p2p_outstanding_pin_leases"] == 1
    with pytest.raises(RuntimeError, match="outstanding source"):
        controller.close()
    controller.p2p_release_pins(other, [keys[0]])
    assert controller.report_status()["p2p_outstanding_pin_leases"] == 0
    controller.close()


def test_pin_budget_counts_duplicate_key_leases() -> None:
    controller, ctx = _make_controller()
    manager = ctx.storage_manager.get_l1_manager_by_tags.return_value
    key = _make_key(0)
    layout = _make_layout_desc()
    manager.reserve_read.side_effect = lambda requested: {
        item: (L1Error.SUCCESS, _object(100, layout)) for item in requested
    }
    manager.get_capacity_bytes.return_value = 64
    manager.acquire_io_pin.return_value = L1IOPin(0, 1)
    lease = controller.p2p_lookup_and_pin([key], {0: layout})
    controller.p2p_query_lookup_results(lease)
    duplicate = controller.p2p_lookup_and_pin([key], {0: layout})
    assert controller.p2p_query_lookup_results(duplicate) == [_INVALID]
    assert manager.acquire_io_pin.call_count == 1
    controller.p2p_release_pins(lease, [key])


def test_unqueried_pin_lease_can_be_reclaimed_after_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _FakeClock()
    monkeypatch.setattr(p2p_controller, "time", clock)
    controller, ctx = _make_controller()
    manager = ctx.storage_manager.get_l1_manager_by_tags.return_value
    key = _make_key(0)
    layout = _make_layout_desc()
    manager.reserve_read.side_effect = lambda requested: {
        item: (L1Error.SUCCESS, _object(100, layout)) for item in requested
    }
    manager.acquire_io_pin.return_value = L1IOPin(0, 1)
    task = controller.p2p_lookup_and_pin([key], {0: layout})
    clock.now += 2 * P2PConfig().lookup_timeout
    controller.p2p_lookup_and_pin([], {})
    manager.release_io_pin.assert_called_once_with(L1IOPin(0, 1))
    assert controller.p2p_query_lookup_results(task) is None


def test_pin_handshake_rejects_incompatible_version() -> None:
    controller, _ctx = _make_controller()
    assert controller.p2p_protocol_handshake(1) == (1, True)
    assert controller.p2p_protocol_handshake(0) == (1, False)


# ============================================================================
# Orchestration: adapter reconcile
# ============================================================================


def _peer(
    instance_id: str,
    url: str = "tc-host:9",
    ip: str = "10.0.0.2",
    mq_port: int = 5555,
) -> _PeerInstance:
    return _PeerInstance(
        instance_id=instance_id,
        ip=ip,
        p2p_advertised_url=url,
        mq_port=mq_port,
    )


def test_reconcile_adds_new_peer() -> None:
    """A newly discovered peer gets one P2P L2 adapter with the right urls."""
    controller, ctx = _make_controller()
    ctx.storage_manager.add_l2_adapter.return_value = 7

    controller._apply_state(_P2PState.REGISTERED, {"peerA": _peer("peerA")})

    ctx.storage_manager.add_l2_adapter.assert_called_once()
    config = ctx.storage_manager.add_l2_adapter.call_args.args[0]
    assert isinstance(config, P2PL2AdapterConfig)
    assert config.peer_mq_server_url == "grpc://10.0.0.2:5555"
    assert config.peer_transfer_channel_server_url == "tc-host:9"
    assert controller.report_status()["p2p_peers"] == ["peerA"]


def test_new_peer_adapter_follows_the_p2p_write_settings():
    """The adapter created for a peer carries this server's write settings."""
    ctx = MagicMock()
    controller = P2PController(
        ctx,
        P2PConfig(enable_write=True, store_timeout=12.0, write_l1_usage_threshold=0.5),
        CoordinatorConfig(),
        instance_id="self",
    )

    controller._apply_state(_P2PState.REGISTERED, {"peerA": _peer("peerA")})

    config = ctx.storage_manager.add_l2_adapter.call_args.args[0]
    assert config.write_enabled is True
    assert config.store_timeout_s == 12.0
    assert config.write_l1_usage_threshold == 0.5


def test_peer_adapter_does_not_write_by_default():
    controller, ctx = _make_controller()

    controller._apply_state(_P2PState.REGISTERED, {"peerA": _peer("peerA")})

    config = ctx.storage_manager.add_l2_adapter.call_args.args[0]
    assert config.write_enabled is False


@pytest.mark.parametrize(
    ("store_timeout", "threshold"),
    [
        pytest.param(0.0, 0.7, id="non-positive-timeout"),
        pytest.param(30.0, 0.0, id="zero-threshold"),
        pytest.param(30.0, 1.5, id="threshold-above-one"),
    ],
)
def test_p2p_config_rejects_invalid_write_settings(
    store_timeout: float, threshold: float
):
    with pytest.raises(ValueError):
        P2PConfig(store_timeout=store_timeout, write_l1_usage_threshold=threshold)


def test_reconcile_no_op_when_peer_unchanged():
    """A still-present, unchanged peer is not re-added on the next cycle."""
    controller, ctx = _make_controller()
    ctx.storage_manager.add_l2_adapter.return_value = 7

    controller._apply_state(_P2PState.REGISTERED, {"peerA": _peer("peerA")})
    controller._apply_state(_P2PState.REGISTERED, {"peerA": _peer("peerA")})

    ctx.storage_manager.add_l2_adapter.assert_called_once()
    ctx.storage_manager.delete_l2_adapter.assert_not_called()


def test_reconcile_keeps_peer_within_grace():
    """A peer absent for up to _MAX_MISSES cycles keeps its adapter."""
    controller, ctx = _make_controller()
    ctx.storage_manager.add_l2_adapter.return_value = 7

    controller._apply_state(_P2PState.REGISTERED, {"peerA": _peer("peerA")})
    for _ in range(_MAX_MISSES):
        controller._apply_state(_P2PState.REGISTERED, {})

    ctx.storage_manager.delete_l2_adapter.assert_not_called()
    assert controller.report_status()["p2p_peers"] == ["peerA"]


def test_reconcile_removes_peer_after_grace():
    """A peer absent beyond _MAX_MISSES cycles has its adapter removed."""
    controller, ctx = _make_controller()
    ctx.storage_manager.add_l2_adapter.return_value = 7

    controller._apply_state(_P2PState.REGISTERED, {"peerA": _peer("peerA")})
    for _ in range(_MAX_MISSES + 1):
        controller._apply_state(_P2PState.REGISTERED, {})

    ctx.storage_manager.delete_l2_adapter.assert_called_once_with(7)
    assert controller.report_status()["p2p_peers"] == []


def test_reconcile_readds_on_url_change():
    """A peer whose advertised url changes is removed and re-added."""
    controller, ctx = _make_controller()
    ctx.storage_manager.add_l2_adapter.side_effect = [7, 8]

    controller._apply_state(_P2PState.REGISTERED, {"peerA": _peer("peerA", url="a:1")})
    controller._apply_state(_P2PState.REGISTERED, {"peerA": _peer("peerA", url="b:2")})

    ctx.storage_manager.delete_l2_adapter.assert_called_once_with(7)
    assert ctx.storage_manager.add_l2_adapter.call_count == 2
    latest = ctx.storage_manager.add_l2_adapter.call_args.args[0]
    assert latest.peer_transfer_channel_server_url == "b:2"


def test_close_removes_all_adapters():
    """close drains every tracked peer adapter."""
    controller, ctx = _make_controller()
    ctx.storage_manager.add_l2_adapter.side_effect = [7, 8]
    controller._apply_state(
        _P2PState.REGISTERED,
        {"peerA": _peer("peerA"), "peerB": _peer("peerB", mq_port=5556)},
    )

    controller.close()

    removed = {c.args[0] for c in ctx.storage_manager.delete_l2_adapter.call_args_list}
    assert removed == {7, 8}


# ============================================================================
# Orchestration: poll-cycle state machine
# ============================================================================


def _enable_polling(
    controller: P2PController, advertise_url: str = "me:1"
) -> MagicMock:
    """Point a controller's poll loop at a mock coordinator client."""
    controller._p2p_config = P2PConfig(advertise_url=advertise_url)
    controller._instances_url = "http://coordinator/instances"
    client = MagicMock()
    controller._http_client = client
    return client


def _instances_response(instances: list[dict]) -> MagicMock:
    response = MagicMock()
    response.raise_for_status.return_value = None
    response.json.return_value = {"instances": instances}
    return response


def _entry(
    instance_id: str,
    url: str,
    ip: str = "10.0.0.9",
    mq_port: int = 5555,
) -> dict:
    return {
        "instance_id": instance_id,
        "ip": ip,
        "p2p_advertised_url": url,
        "mq_port": mq_port,
    }


def test_poll_cycle_timeout_is_disconnected():
    """A request timeout maps to the Disconnected state."""
    controller, _ = _make_controller()
    client = _enable_polling(controller)
    client.get.side_effect = httpx.TimeoutException("boom")

    controller._poll_cycle()
    assert controller.report_status()["p2p_state"] == _P2PState.DISCONNECTED.value


def test_poll_cycle_http_error_is_unregistered():
    """A non-timeout HTTP error maps to the Unregistered state."""
    controller, _ = _make_controller()
    client = _enable_polling(controller)
    client.get.side_effect = httpx.HTTPError("boom")

    controller._poll_cycle()
    assert controller.report_status()["p2p_state"] == _P2PState.UNREGISTERED.value


def test_poll_cycle_self_absent_is_unregistered():
    """Not finding our own instance in the listing is Unregistered."""
    controller, _ = _make_controller()
    client = _enable_polling(controller)
    client.get.return_value = _instances_response([_entry("other", "tc:1")])

    controller._poll_cycle()
    assert controller.report_status()["p2p_state"] == _P2PState.UNREGISTERED.value


def test_poll_cycle_registered_excludes_self_and_adds_peer():
    """When registered, peers (but not self) get adapters."""
    controller, ctx = _make_controller()
    ctx.storage_manager.add_l2_adapter.return_value = 7
    client = _enable_polling(controller, advertise_url="me:1")
    client.get.return_value = _instances_response(
        [_entry("self", "me:1"), _entry("peerA", "tc:1")]
    )

    controller._poll_cycle()

    status = controller.report_status()
    assert status["p2p_state"] == _P2PState.REGISTERED.value
    assert status["p2p_peers"] == ["peerA"]


def test_poll_cycle_unexpected_error_does_not_crash():
    """An unexpected parsing error is caught and maps to Unregistered."""
    controller, _ = _make_controller()
    client = _enable_polling(controller)
    # A non-dict entry makes parsing raise AttributeError (raw.get on a str).
    client.get.return_value = _instances_response(["not-a-dict"])

    summary = controller._poll_cycle()  # must not raise
    assert summary.success is True
    assert controller.report_status()["p2p_state"] == _P2PState.UNREGISTERED.value


def test_poll_cycle_skips_peer_without_p2p_url():
    """A peer that advertises no p2p url is not adapted."""
    controller, ctx = _make_controller()
    client = _enable_polling(controller, advertise_url="me:1")
    client.get.return_value = _instances_response(
        [_entry("self", "me:1"), _entry("peerA", "")]
    )

    controller._poll_cycle()

    ctx.storage_manager.add_l2_adapter.assert_not_called()
    assert controller.report_status()["p2p_peers"] == []


def test_partial_pin_release_reuses_physical_lease_budget() -> None:
    controller, ctx = _make_controller()
    manager = ctx.storage_manager.get_l1_manager_by_tags.return_value
    layout = _make_layout_desc()
    keys = [_make_key(0), _make_key(1)]
    manager.reserve_read.side_effect = lambda requested: {
        key: (L1Error.SUCCESS, _object(100, layout)) for key in requested
    }
    manager.get_capacity_bytes.return_value = 128
    manager.acquire_io_pin.side_effect = [L1IOPin(0, i) for i in range(3)]
    first = controller.p2p_lookup_and_pin(keys, {0: layout})
    controller.p2p_query_lookup_results(first)
    controller.p2p_release_pins(first, [keys[0]])
    second = controller.p2p_lookup_and_pin([keys[0]], {0: layout})
    assert controller.p2p_query_lookup_results(second) == [
        TransferChannelAddress(100, 64)
    ]
    assert controller.report_status()["p2p_outstanding_pin_bytes"] == 128
    controller.p2p_release_pins(first, [keys[1]])
    controller.p2p_release_pins(second, [keys[0]])


def test_nohit_lookup_records_are_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(p2p_controller, "_MAX_PINNED_LEASES", 2)
    nonces = iter([10, 11, 12])
    monkeypatch.setattr(p2p_controller.secrets, "randbits", lambda bits: next(nonces))
    controller, _ctx = _make_controller()
    assert controller.p2p_lookup_and_pin([], {}) == 10
    assert controller.p2p_lookup_and_pin([], {}) == 11
    assert controller.p2p_lookup_and_pin([], {}) == -1
    assert controller.report_status()["active_p2p_lookup_jobs"] == 2
    assert controller.p2p_query_lookup_results(10) == []
    assert controller.p2p_lookup_and_pin([], {}) == 12


def test_pin_lease_nonce_retries_zero_and_active_collisions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Random leases cannot collide with active random or legacy lookup IDs."""
    controller, _ctx = _make_controller()
    legacy = controller.p2p_lookup_and_lock([], {})
    nonces = iter([0, 1, 1, 2])
    widths: list[int] = []

    def nonce(bits: int) -> int:
        widths.append(bits)
        return next(nonces)

    monkeypatch.setattr(p2p_controller.secrets, "randbits", nonce)
    first = controller.p2p_lookup_and_pin([], {})
    second = controller.p2p_lookup_and_pin([], {})
    assert legacy == 0
    assert first == 1
    assert second == 2
    assert widths == [63, 63, 63, 63]
    next_legacy = controller.p2p_lookup_and_lock([], {})
    assert next_legacy == 3
    assert controller.p2p_query_lookup_results(next_legacy) == []
    assert controller.p2p_query_lookup_results(legacy) == []
    assert controller.p2p_query_lookup_results(first) == []
    assert controller.p2p_query_lookup_results(second) == []


def test_stale_pin_release_cannot_alias_restarted_controller_lease(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two server incarnations use distinct opaque lease IDs for the same key."""
    nonces = iter([101, 202])
    monkeypatch.setattr(p2p_controller.secrets, "randbits", lambda bits: next(nonces))
    old, old_ctx = _make_controller()
    restarted, restarted_ctx = _make_controller()
    key = _make_key(0)
    layout = _make_layout_desc()
    for ctx in [old_ctx, restarted_ctx]:
        manager = ctx.storage_manager.get_l1_manager_by_tags.return_value
        manager.reserve_read.side_effect = lambda requested: {
            key: (L1Error.SUCCESS, _object(100, layout)) for key in requested
        }
        manager.acquire_io_pin.return_value = L1IOPin(0, 1)
    previous = old.p2p_lookup_and_pin([key], {0: layout})
    current = restarted.p2p_lookup_and_pin([key], {0: layout})
    assert previous == 101
    assert current == 202
    old.p2p_query_lookup_results(previous)
    restarted.p2p_query_lookup_results(current)
    restarted.p2p_release_pins(previous, [key])
    manager = restarted_ctx.storage_manager.get_l1_manager_by_tags.return_value
    manager.release_io_pin.assert_not_called()
    assert restarted.report_status()["p2p_outstanding_pin_leases"] == 1
    restarted.p2p_release_pins(current, [key])
    manager.release_io_pin.assert_called_once_with(L1IOPin(0, 1))
    old.p2p_release_pins(previous, [key])


@pytest.mark.parametrize("operation", ["lookup", "unlock"])
def test_hierarchy_source_rejects_legacy_protocol_before_lock_mutation(
    operation: str,
) -> None:
    """A legacy requester cannot bypass scoped physical pins on a hierarchy."""
    controller, ctx = _make_controller()
    ctx.storage_manager.hierarchy_enabled = True
    manager = ctx.storage_manager.get_l1_manager_by_tags.return_value
    keys = [_make_key(0)]
    with pytest.raises(ValueError, match="reservation-scoped"):
        if operation == "lookup":
            controller.p2p_lookup_and_lock(keys, {0: _make_layout_desc()})
        else:
            controller.p2p_unlock_objects(keys)
    manager.reserve_read.assert_not_called()
    manager.finish_read.assert_not_called()
    manager.release_io_pin.assert_not_called()
    assert controller.report_status()["active_p2p_lookup_jobs"] == 0


def test_hierarchy_source_accepts_scoped_pin_protocol() -> None:
    """Compatible requesters retain address access until the scoped release."""
    controller, ctx = _make_controller()
    ctx.storage_manager.hierarchy_enabled = True
    manager = ctx.storage_manager.get_l1_manager_by_tags.return_value
    key, layout = _make_key(0), _make_layout_desc()
    manager.reserve_read.side_effect = lambda requested: {
        item: (L1Error.SUCCESS, _object(100, layout)) for item in requested
    }
    manager.acquire_io_pin.return_value = L1IOPin(0, 1)
    assert controller.p2p_protocol_handshake(1) == (1, True)
    lease = controller.p2p_lookup_and_pin([key], {0: layout})
    assert controller.p2p_query_lookup_results(lease) == [
        TransferChannelAddress(100, 64)
    ]
    manager.release_io_pin.assert_not_called()
    controller.p2p_release_pins(lease, [key])
    manager.release_io_pin.assert_called_once_with(L1IOPin(0, 1))


def _make_write_controller() -> tuple[P2PController, MagicMock, MagicMock]:
    """Build a controller whose storage manager exposes a mock L1 to write."""
    controller, ctx = _make_controller()
    l1_manager = MagicMock()
    ctx.storage_manager.get_l1_manager_by_tags.return_value = l1_manager
    return controller, ctx, l1_manager


def test_reserve_write_returns_one_address_per_key_in_request_order(
    monkeypatch: pytest.MonkeyPatch,
):
    """Reserved keys get their buffer's address; keys the L1 could not reserve
    get an invalid one, and only the out-of-memory ones are reported."""
    controller, ctx, l1_manager = _make_write_controller()
    event_bus = MagicMock()
    monkeypatch.setattr(p2p_controller, "get_event_bus", lambda: event_bus)
    keys = [_make_key(0), _make_key(1), _make_key(2)]
    layout = _make_layout_desc()
    l1_manager.reserve_write.return_value = {
        keys[0]: (L1Error.OUT_OF_MEMORY, None),
        keys[1]: (
            L1Error.SUCCESS,
            MagicMock(shm_offset=8192, shm_byte_length=4096),
        ),
        keys[2]: (L1Error.KEY_NOT_WRITABLE, None),
    }

    addresses = controller.p2p_reserve_write(keys, layout)

    assert addresses == [
        _INVALID,
        TransferChannelAddress(offset=8192, size=4096),
        _INVALID,
    ]
    # Peers write into the L1 registered with the transfer channel, and the
    # objects are ordinary (non-temporary) cache entries.
    ctx.storage_manager.get_l1_manager_by_tags.assert_called_once_with(
        MemoryTags(MemorySegment.DRAM, MemoryResidency.LOCAL)
    )
    reserve_call = l1_manager.reserve_write.call_args
    assert reserve_call.args[0] == keys
    assert reserve_call.kwargs["is_temporary"] == [False, False, False]
    assert reserve_call.kwargs["layout_desc"] == layout

    (event,) = [call.args[0] for call in event_bus.publish.call_args_list]
    assert event.event_type == EventType.L1_ALLOCATION_FAILED
    assert event.metadata == {"during": "p2p_store", "keys": [keys[0]]}


def test_finish_write_commits_written_keys_and_discards_the_rest():
    """Each key gets one flag: True only when it was written and committed."""
    controller, _ctx, l1_manager = _make_write_controller()
    keys = [_make_key(0), _make_key(1), _make_key(2)]
    l1_manager.reserve_write.return_value = {
        key: (L1Error.SUCCESS, MagicMock(shm_offset=0, shm_byte_length=4096))
        for key in keys
    }
    controller.p2p_reserve_write(keys, _make_layout_desc())
    writer_tag = l1_manager.reserve_write.call_args.kwargs["tag"]
    # keys[2] was written, but its reservation expired before the commit.
    l1_manager.finish_write.return_value = {
        keys[0]: L1Error.SUCCESS,
        keys[2]: L1Error.KEY_NOT_EXIST,
    }

    committed = controller.p2p_finish_write(keys, [True, False, True])

    assert committed == [True, False, False]
    # Commit and discard address the reservations made by the same writer.
    l1_manager.finish_write.assert_called_once_with([keys[0], keys[2]], tag=writer_tag)
    l1_manager.finish_write_and_delete.assert_called_once_with(
        [keys[1]], tag=writer_tag
    )


def test_finish_write_rejects_mismatched_lengths():
    controller, _ctx, _l1_manager = _make_write_controller()
    with pytest.raises(ValueError):
        controller.p2p_finish_write([_make_key(0), _make_key(1)], [True])


@pytest.mark.parametrize("operation", ["reserve", "finish"])
def test_hierarchy_rejects_inbound_peer_writes(operation: str) -> None:
    """An old writer cannot expose hierarchy buffers without a scoped lease."""
    controller, ctx = _make_controller()
    ctx.storage_manager.hierarchy_enabled = True
    key = _make_key(0)
    with pytest.raises(ValueError, match="peer writes"):
        if operation == "reserve":
            controller.p2p_reserve_write([key], _make_layout_desc())
        else:
            controller.p2p_finish_write([key], [True])
    ctx.storage_manager.get_l1_manager_by_tags.assert_not_called()
