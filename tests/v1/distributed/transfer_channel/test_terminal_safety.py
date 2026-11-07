# SPDX-License-Identifier: Apache-2.0
"""Public transfer lifecycle contracts with SDK doubles, without accelerator SDKs."""

# Standard
from types import ModuleType
from unittest.mock import MagicMock
import sys

# Third Party
import pytest

# First Party
from lmcache.v1.common.transfer_channel.api import (
    TransferChannelAddress,
    TransferChannelUncertainError,
)
from lmcache.v1.distributed.internal_api import L1MemoryDesc
from lmcache.v1.distributed.transfer_channel.abstract import (
    TransferChannelClient,
    TransferChannelContext,
)
from lmcache.v1.distributed.transfer_channel.impl import (
    mooncake_te_impl as mooncake_impl,
)
from lmcache.v1.distributed.transfer_channel.impl import (
    nixl_impl,
)


def _addresses() -> list[TransferChannelAddress]:
    """Return two independently transferred pages."""
    return [TransferChannelAddress(0, 4096), TransferChannelAddress(4096, 4096)]


def _mooncake_client() -> tuple[
    mooncake_impl.MooncakeTeTransferChannelClient, MagicMock
]:
    """Use the production client with an observable external SDK."""
    context = MagicMock(spec=mooncake_impl.MooncakeTeTransferChannelContext)
    context.l1_memory_desc = L1MemoryDesc(0x10000, 8192, 4096)
    engine = context.mooncake_te_engine
    return mooncake_impl.MooncakeTeTransferChannelClient(
        context, "peer:1234", 0x20000
    ), engine


def test_mooncake_batches_each_object_and_waits_for_every_success() -> None:
    """Task-zero success cannot stand in for another object's pending read."""
    client, engine = _mooncake_client()
    engine.batch_transfer_async_read.side_effect = [11, 12]
    addresses = _addresses()
    task = client.submit_read(addresses, addresses)
    assert [call.args for call in engine.batch_transfer_async_read.call_args_list] == [
        ("peer:1234", [0x10000], [0x20000], [4096]),
        ("peer:1234", [0x11000], [0x21000], [4096]),
    ]
    engine.transfer_check_status.side_effect = [1, 0, 1]
    assert not client.query_status(task).finished
    with pytest.raises(TransferChannelUncertainError, match="pending"):
        client.close()
    result = client.query_status(task)
    assert result.finished and result.succeeded_mask == [True, True]
    assert [call.args[0] for call in engine.transfer_check_status.call_args_list] == [
        11,
        12,
        12,
    ]
    client.close()


@pytest.mark.parametrize("outcome", [-1, -2, RuntimeError("SDK error")])
def test_mooncake_error_retains_task_and_refuses_close(
    outcome: int | RuntimeError,
) -> None:
    """Failed SDK status never means buffers are safe to release or re-query."""
    client, engine = _mooncake_client()
    engine.batch_transfer_async_read.return_value = 11
    task = client.submit_read(_addresses()[:1], _addresses()[:1])
    if isinstance(outcome, RuntimeError):
        engine.transfer_check_status.side_effect = outcome
    else:
        engine.transfer_check_status.return_value = outcome
    with pytest.raises(TransferChannelUncertainError):
        client.query_status(task)
    with pytest.raises(TransferChannelUncertainError):
        client.query_status(task)
    engine.transfer_check_status.assert_called_once_with(11)
    with pytest.raises(TransferChannelUncertainError, match="uncertain"):
        client.close()


def test_mooncake_partial_submission_is_retained() -> None:
    """An accepted first object survives a later submission's unknown outcome."""
    client, engine = _mooncake_client()
    engine.batch_transfer_async_read.side_effect = [
        11,
        RuntimeError("second submission failed"),
    ]
    with pytest.raises(TransferChannelUncertainError):
        client.submit_read(_addresses(), _addresses())
    with pytest.raises(TransferChannelUncertainError, match="uncertain"):
        client.close()


def _nixl_client() -> tuple[nixl_impl.NixlTransferChannelClient, MagicMock]:
    """Use the production client with only the external SDK replaced."""
    context = MagicMock(spec=nixl_impl.NixlTransferChannelContext)
    context.agent = MagicMock()
    context.default_region = 0
    context.local_handles = {0: object()}
    context.agent.transfer.return_value = "PROC"
    context.agent.make_prepped_xfer.return_value = object()
    return nixl_impl.NixlTransferChannelClient(context, "peer", object()), context.agent


@pytest.mark.parametrize("outcome", ["ERR", RuntimeError("SDK error")])
def test_nixl_error_retains_handle_and_refuses_release(
    outcome: str | RuntimeError,
) -> None:
    """ERR cannot justify releasing a possibly active request handle."""
    client, agent = _nixl_client()
    task = client.submit_read(_addresses(), _addresses())
    if isinstance(outcome, RuntimeError):
        agent.check_xfer_state.side_effect = outcome
    else:
        agent.check_xfer_state.return_value = outcome
    with pytest.raises(TransferChannelUncertainError):
        client.query_status(task)
    with pytest.raises(TransferChannelUncertainError):
        client.query_status(task)
    agent.check_xfer_state.assert_called_once()
    with pytest.raises(TransferChannelUncertainError, match="uncertain"):
        client.close()
    agent.release_xfer_handle.assert_not_called()
    agent.release_dlist_handle.assert_not_called()


def test_nixl_known_success_releases_handle_once() -> None:
    client, agent = _nixl_client()
    task = client.submit_read(_addresses(), _addresses())
    agent.check_xfer_state.side_effect = ["PROC", "DONE"]
    assert not client.query_status(task).finished
    result = client.query_status(task)
    assert result.finished and result.succeeded_mask == [True, True]
    agent.release_xfer_handle.assert_called_once()
    client.close()
    client.close()
    agent.release_dlist_handle.assert_called_once()


@pytest.mark.parametrize("backend", ["mooncake", "nixl"])
def test_context_failed_close_preserves_clients_and_registration(
    backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No context removes clients or deregisters RAM before pending reads drain."""
    engine = MagicMock()
    server = MagicMock()
    desc = L1MemoryDesc(0x10000, 8192, 4096)
    context: TransferChannelContext
    client: TransferChannelClient
    if backend == "mooncake":
        module = ModuleType("mooncake.engine")
        monkeypatch.setattr(
            module, "TransferEngine", MagicMock(return_value=engine), raising=False
        )
        monkeypatch.setitem(sys.modules, "mooncake", ModuleType("mooncake"))
        monkeypatch.setitem(sys.modules, "mooncake.engine", module)
        monkeypatch.setattr(
            mooncake_impl,
            "MooncakeTeTransferChannelServer",
            MagicMock(return_value=server),
        )
        engine.initialize.return_value = 0
        engine.unregister_memory.return_value = 0
        engine.batch_transfer_async_read.return_value = 11
        mooncake_context = mooncake_impl.MooncakeTeTransferChannelContext(
            desc, "self:1234", "self:1234"
        )
        mooncake_client = mooncake_impl.MooncakeTeTransferChannelClient(
            mooncake_context, "peer:1234", 0x20000
        )
        mooncake_context.register_client("peer:1234", mooncake_client)
        context, client = mooncake_context, mooncake_client
    else:
        monkeypatch.setattr(
            nixl_impl,
            "_load_nixl",
            lambda: (MagicMock(return_value=engine), MagicMock()),
        )
        monkeypatch.setattr(
            nixl_impl, "NixlTransferChannelServer", MagicMock(return_value=server)
        )
        engine.transfer.return_value = "PROC"
        nixl_context = nixl_impl.NixlTransferChannelContext(
            desc, "self:1234", "self:1234"
        )
        nixl_client = nixl_impl.NixlTransferChannelClient(
            nixl_context, "peer", object()
        )
        nixl_context.register_client("peer:1234", nixl_client)
        context, client = nixl_context, nixl_client
    task = client.submit_read(_addresses()[:1], _addresses()[:1])
    with pytest.raises(TransferChannelUncertainError):
        context.close()
    with pytest.raises(TransferChannelUncertainError):
        context.remove_transfer_channel_client("peer:1234")
    assert context.get_num_connected_clients() == 1
    server.close.assert_not_called()
    engine.deregister_memory.assert_not_called()
    engine.unregister_memory.assert_not_called()
    engine.transfer_check_status.return_value = 1
    engine.check_xfer_state.return_value = "DONE"
    assert client.query_status(task).finished
    context.remove_transfer_channel_client("peer:1234")
    assert context.get_num_connected_clients() == 0
    context.close()
    context.close()
    if backend == "mooncake":
        engine.unregister_memory.assert_called_once_with(desc.ptr)
    else:
        engine.deregister_memory.assert_called_once()


def test_mooncake_validates_entire_vector_before_first_submission() -> None:
    """An invalid later destination cannot leave an earlier read in flight."""
    client, engine = _mooncake_client()
    with pytest.raises(ValueError, match="registered memory"):
        client.submit_read(
            [_addresses()[0], TransferChannelAddress(8192, 4096)], _addresses()
        )
    engine.batch_transfer_async_read.assert_not_called()
    client.close()


def test_nixl_extra_region_stays_registered_until_transfer_drains(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Deregistering an extra destination cannot invalidate a pending transfer."""
    agent = MagicMock()
    monkeypatch.setattr(
        nixl_impl, "_load_nixl", lambda: (MagicMock(return_value=agent), MagicMock())
    )
    monkeypatch.setattr(nixl_impl, "NixlTransferChannelServer", MagicMock())
    context = nixl_impl.NixlTransferChannelContext(
        L1MemoryDesc(0x10000, 8192, 4096), "self:1234", "self:1234"
    )
    region = context.register_memory_region(0x30000, 8192)
    client = nixl_impl.NixlTransferChannelClient(context, "peer", object())
    context.register_client("peer:1234", client)
    agent.transfer.return_value = "PROC"
    task = client.submit_read(_addresses(), _addresses(), local_region=region)
    with pytest.raises(TransferChannelUncertainError, match="deregister"):
        context.deregister_memory_region(region)
    agent.deregister_memory.assert_not_called()
    assert context.get_transfer_channel_address([(0, 4096)], region=region)
    agent.check_xfer_state.return_value = "DONE"
    assert client.query_status(task).finished
    context.deregister_memory_region(region)
    agent.deregister_memory.assert_called_once()
    context.close()
