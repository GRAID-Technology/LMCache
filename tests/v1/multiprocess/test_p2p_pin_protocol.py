# SPDX-License-Identifier: Apache-2.0
"""Wire contracts for allocation-pinned peer reservations."""

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
from lmcache.v1.distributed.p2p import P2PClient
from lmcache.v1.transport.grpc.method_registry import (
    get_method_codec_registry,
)
from lmcache.v1.transport.zmq.wire import (
    LEGACY_OPERATION_IDS,
    decode_operation,
    encode_operation,
)


@pytest.mark.parametrize("accepted", [True, False])
def test_pin_handshake_preserves_version_and_acceptance(accepted: bool) -> None:
    """A rejection must remain distinguishable from a supported protocol."""
    codec = get_method_codec_registry(P2PClient).by_full_name[
        "lmcache.mp.P2PService.P2PProtocolHandshake"
    ]
    assert codec.request_decoder(codec.request_encoder((1,), {})) == (1,)
    assert codec.response_decoder(codec.response_encoder((1, accepted))) == (
        1,
        accepted,
    )


def test_pin_lookup_and_release_preserve_reservation_identity() -> None:
    """Release carries the original lease ID and complete salted object key."""
    key = ObjectKey(
        chunk_hash=b"pinned-key",
        model_name="org/model",
        kv_rank=7,
        object_group_id=3,
        cache_salt="tenant-1",
    )
    layout = MemoryLayoutDesc(shapes=[torch.Size([16])], dtypes=[torch.float16])
    registry = get_method_codec_registry(P2PClient).by_full_name
    lookup = registry["lmcache.mp.P2PService.P2PLookupAndPin"]
    keys, layouts = lookup.request_decoder(
        lookup.request_encoder(([key], {3: layout}), {})
    )
    assert keys == [key]
    assert layouts == {3: layout}
    task_id = (1 << 40) + 9
    assert lookup.response_decoder(lookup.response_encoder(task_id)) == task_id

    release = registry["lmcache.mp.P2PService.P2PReleasePins"]
    assert release.request_decoder(release.request_encoder((task_id, [key]), {})) == (
        task_id,
        [key],
    )
    assert release.response_decoder(release.response_encoder(None)) is None


@pytest.mark.parametrize(
    "operation",
    ["p2p_protocol_handshake", "p2p_lookup_and_pin", "p2p_release_pins"],
)
def test_pin_operations_preserve_legacy_zmq_ids(operation: str) -> None:
    """New operations use names without consuming or changing legacy IDs."""
    assert operation not in LEGACY_OPERATION_IDS
    assert decode_operation(encode_operation(operation)) == operation
    assert 29 not in LEGACY_OPERATION_IDS.values()
    assert 30 not in LEGACY_OPERATION_IDS.values()
    assert 31 not in LEGACY_OPERATION_IDS.values()
