# SPDX-License-Identifier: Apache-2.0
"""Opt-in two-process pinned P2P proof using real Mooncake TCP and gRPC control.

Run with LMCACHE_RUN_P2P_TCP_TEST=1 and mooncake-transfer-engine installed.
Setting UGDS_TEST_DEVICE additionally constructs the receiver's real uGDS
hierarchy. Only the receiver opens that device; this test exercises GDS lookup
misses, not GDS payload I/O. Separate GDS hardware tests must prove that path.
"""

# Standard
from collections.abc import Callable
from contextlib import ExitStack
from importlib.util import find_spec
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from typing import cast
import multiprocessing
import os
import threading
import time
import traceback

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.distributed.api import (
    GroupedObjectKeys,
    MemoryLayoutDesc,
    MemoryResidency,
    MemorySegment,
    MemoryTags,
    ObjectKey,
    PrefetchTaskSpec,
)
from lmcache.v1.distributed.config import (
    EvictionConfig,
    GdsL1Config,
    L1ManagerConfig,
    L1MemoryManagerConfig,
    LocalHierarchyConfig,
    StorageManagerConfig,
)
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.internal_api import L1ManagerInterface
from lmcache.v1.distributed.l2_adapters.p2p_l2_adapter import P2PL2AdapterConfig
from lmcache.v1.distributed.p2p import P2PClient
from lmcache.v1.distributed.storage_manager import StorageManager
from lmcache.v1.distributed.transfer_channel import (
    delete_transfer_channel_context,
    initialize_transfer_channel_context,
)
from lmcache.v1.multiprocess.config import (
    CoordinatorConfig,
    MPServerConfig,
    P2PConfig,
)
from lmcache.v1.multiprocess.engine_context import MPCacheServerContext
from lmcache.v1.multiprocess.modules.p2p_controller import P2PController
from lmcache.v1.multiprocess.request_handler import HandlerType, request_handler
from lmcache.v1.multiprocess.transport.grpc_impl.server_builder import (
    build_grpc_request_server,
)

pytestmark = [
    pytest.mark.no_shared_allocator,
    pytest.mark.skipif(
        os.getenv("LMCACHE_RUN_P2P_TCP_TEST") != "1" or find_spec("mooncake") is None,
        reason="Requires LMCACHE_RUN_P2P_TCP_TEST=1 and Mooncake Transfer Engine",
    ),
]

_PAGE = 4096
_RAM_BYTES = 16 * 1024 * 1024
_TIMEOUT_S = 60.0


def _key(index: int) -> ObjectKey:
    """Return a deterministic smoke-test object identity."""
    return ObjectKey(ObjectKey.IntHash2Bytes(index), "real-p2p-tcp-smoke", 0)


def _layout() -> MemoryLayoutDesc:
    """Return one page of byte data per key."""
    return MemoryLayoutDesc([torch.Size([_PAGE])], [torch.uint8])


def _storage_config(device: str = "") -> StorageManagerConfig:
    """Build RAM-only configuration, optionally adding receiver-only uGDS."""
    ram = L1ManagerConfig(
        L1MemoryManagerConfig(_RAM_BYTES, False, shm_name=""), tag="ram"
    )
    managers = [ram]
    hierarchy = None
    if device:
        managers.append(
            L1ManagerConfig(
                L1MemoryManagerConfig(0, False),
                tag="gds",
                gds_l1_config=GdsL1Config(
                    file_location=device,
                    size_in_bytes=64 * 1024 * 1024,
                    backend="ugds",
                ),
            )
        )
        hierarchy = LocalHierarchyConfig("ram", "gds", 4 / 1024, demotion=False)
    return StorageManagerConfig(
        ram,
        EvictionConfig("noop"),
        l1_manager_configs=managers,
        local_hierarchy=hierarchy,
    )


def _ram(storage: StorageManager) -> L1ManagerInterface:
    """Resolve the registered local RAM owner through the public API."""
    return storage.get_l1_manager_by_tags(
        MemoryTags(MemorySegment.DRAM, MemoryResidency.LOCAL)
    )


def _preload(manager: L1ManagerInterface, indices: list[int]) -> None:
    """Populate actual RAM allocations through reserve/finish-write."""
    keys = [_key(index) for index in indices]
    reserved = manager.reserve_write(keys, [False] * len(keys), _layout())
    for index, key in zip(indices, keys, strict=True):
        error, obj = reserved[key]
        if error != L1Error.SUCCESS or obj is None:
            raise RuntimeError(f"Cannot preload key {index}: {error}")
        obj.raw_data.fill_(17 + index)
    manager.finish_write(keys)


def _register_ram(storage: StorageManager, url: str) -> None:
    """Register production RAM with the actual Mooncake TCP engine."""
    desc = _ram(storage).get_l1_memory_desc()
    if desc is None:
        raise RuntimeError("RAM manager has no registerable buffer")
    os.environ["MC_TE_PROTOCOL"] = "tcp"
    os.environ["MC_TE_DEVICE"] = ""
    initialize_transfer_channel_context("mooncake_te", desc, url, url)


class _PeerContext:
    """Supply the real storage manager used by the production P2P handlers."""

    def __init__(self, storage: StorageManager) -> None:
        self.storage_manager = storage


class _ObservedP2PController(P2PController):
    """Observe wire lookup keys while production code handles every lease."""

    def __init__(self, storage: StorageManager) -> None:
        self._observed_lock = threading.Lock()
        self._observed_batches: list[list[str]] = []
        super().__init__(
            cast(MPCacheServerContext, _PeerContext(storage)),
            P2PConfig(),
            CoordinatorConfig(),
            instance_id="real-tcp-source",
        )

    @request_handler(HandlerType.BLOCKING)
    def p2p_lookup_and_pin(
        self,
        keys: list[ObjectKey],
        group_layout_descs: dict[int, MemoryLayoutDesc],
    ) -> int:
        """Record the received keys and execute the production pin handler."""
        with self._observed_lock:
            self._observed_batches.append([key.chunk_hash.hex() for key in keys])
        return super().p2p_lookup_and_pin(keys, group_layout_descs)

    def observed_batches(self) -> list[list[str]]:
        """Return an observation snapshot without accessing lease internals."""
        with self._observed_lock:
            return [batch.copy() for batch in self._observed_batches]


def _source_process(connection: Connection, control_port: int, data_port: int) -> None:
    """Serve production pinned leases and actual TCP payload reads in a child."""
    try:
        with ExitStack() as cleanup:
            storage = StorageManager(_storage_config())
            cleanup.callback(storage.close)
            _preload(_ram(storage), [0, 1, 2])
            _register_ram(storage, f"127.0.0.1:{data_port}")
            cleanup.callback(delete_transfer_channel_context)
            controller = _ObservedP2PController(storage)
            cleanup.callback(controller.close)
            server = build_grpc_request_server(
                [controller],
                MPServerConfig(
                    host="127.0.0.1",
                    port=control_port,
                    transport="grpc",
                    max_cpu_workers=2,
                ),
                rpc_client=P2PClient,
            )
            server.start()
            cleanup.callback(server.close)
            connection.send(("ready", None))
            while connection.poll(_TIMEOUT_S):
                command = connection.recv()
                if command == "stop":
                    break
                if command != "status":
                    raise ValueError(f"Unknown source command: {command}")
                connection.send(
                    (
                        "status",
                        {
                            "controller": controller.report_status(),
                            "ram": _ram(storage).report_status(),
                            "lookups": controller.observed_batches(),
                        },
                    )
                )
            else:
                raise TimeoutError("Source process received no command before deadline")
    except Exception:
        connection.send(("error", traceback.format_exc()))
        raise
    finally:
        connection.close()


def _receiver_process(
    connection: Connection,
    control_port: int,
    source_data_port: int,
    data_port: int,
    device: str,
) -> None:
    """Prefetch local RAM and peer misses through the real storage controller."""
    try:
        with ExitStack() as cleanup:
            storage = StorageManager(_storage_config(device))
            cleanup.callback(storage.close)
            _preload(_ram(storage), [0])
            _register_ram(storage, f"127.0.0.1:{data_port}")
            cleanup.callback(delete_transfer_channel_context)
            adapter_id = storage.add_l2_adapter(
                P2PL2AdapterConfig(
                    f"grpc://127.0.0.1:{control_port}",
                    f"127.0.0.1:{source_data_port}",
                    lookup_timeout_s=15,
                    load_timeout_s=15,
                    use_io_pins=True,
                )
            )
            cleanup.callback(storage.delete_l2_adapter, adapter_id)
            keys = [_key(index) for index in range(4)]
            handle = storage.submit_prefetch_task(
                PrefetchTaskSpec([GroupedObjectKeys(keys, 0, _layout())]),
                external_request_id="real-tcp-smoke",
            )
            assert storage.wait_prefetch_status(handle, 30)
            result = storage.query_prefetch_status(handle)
            assert result is not None
            assert result.hit_cells[0].get_indices_list() == [0, 1, 2]
            assert result.l1_hit_cells[0].get_indices_list() == [0]
            assert result.l2_hit_cells[0].get_indices_list() == [1, 2]
            with storage.read_prefetched_results(
                keys[:3], l1_owners=result.l1_owners, read_deadline=result.read_deadline
            ) as objects:
                assert objects is not None
                for index, obj in enumerate(objects):
                    assert obj.get_l1_manager() == _ram(storage).l1_manager_id
                    assert torch.equal(
                        obj.raw_data, torch.full_like(obj.raw_data, 17 + index)
                    )
            storage.finish_read_prefetched(
                keys[:3], l1_owners=result.l1_owners, read_deadline=result.read_deadline
            )
            deadline = time.monotonic() + 15
            while True:
                status = storage.report_status()
                adapter_status = status["l2_adapters"][0]
                ram_status = _ram(storage).report_status()
                if (
                    adapter_status["pending_pin_releases"] == 0
                    and adapter_status["pending_pin_release_rpcs"] == 0
                    and ram_status["io_pin_count"] == 0
                    and ram_status["read_locked_count"] == 0
                    and all(
                        controller["pending_keys_count"] == 0
                        and controller["in_flight_task_count"] == 0
                        for controller in status["store_controllers"].values()
                    )
                ):
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Peer release cleanup did not drain: {status}")
                time.sleep(0.02)
            assert status["prefetch_controller"]["quarantined_requests"] == 0
            ram_status = _ram(storage).report_status()
            assert ram_status["io_pin_count"] == 0
            assert ram_status["read_locked_count"] == 0
            assert ram_status["staging_object_count"] == 0
            report = {
                "payload_verified": True,
                "hierarchy_enabled": storage.hierarchy_enabled,
            }
        connection.send(("done", report))
    except Exception:
        connection.send(("error", traceback.format_exc()))
        raise
    finally:
        connection.close()


def _receive(connection: Connection, expected: str, process: BaseProcess) -> object:
    """Wait for one bounded child message, surfacing child tracebacks."""
    assert connection.poll(_TIMEOUT_S), (
        f"Timed out waiting for {expected}; exit={process.exitcode}"
    )
    kind, payload = connection.recv()
    assert kind == expected, f"Expected {expected}, received {kind}: {payload}"
    return payload


def _stop_process(process: BaseProcess) -> None:
    """Bound cleanup even when a native transfer or server teardown stalls."""
    process.join(timeout=10)
    if process.is_alive():
        process.terminate()
        process.join(timeout=5)
    if process.is_alive():
        process.kill()
        process.join(timeout=5)


def test_two_process_pinned_p2p_over_real_tcp(
    unused_tcp_port_factory: Callable[[], int],
) -> None:
    """Verify bytes, miss-only wire lookup, and fully acknowledged lease cleanup."""
    control_port, source_port, receiver_port = [
        unused_tcp_port_factory() for _ in range(3)
    ]
    context = multiprocessing.get_context("spawn")
    source_parent, source_child = context.Pipe()
    receiver_parent, receiver_child = context.Pipe()
    source = context.Process(
        target=_source_process, args=(source_child, control_port, source_port)
    )
    receiver = context.Process(
        target=_receiver_process,
        args=(
            receiver_child,
            control_port,
            source_port,
            receiver_port,
            os.getenv("UGDS_TEST_DEVICE", ""),
        ),
    )
    source.start()
    source_child.close()
    try:
        _receive(source_parent, "ready", source)
        receiver.start()
        receiver_child.close()
        report = _receive(receiver_parent, "done", receiver)
        assert isinstance(report, dict) and report["payload_verified"] is True
        assert report["hierarchy_enabled"] == bool(os.getenv("UGDS_TEST_DEVICE"))
        receiver.join(timeout=10)
        assert receiver.exitcode == 0
        source_parent.send("status")
        status = _receive(source_parent, "status", source)
        assert isinstance(status, dict)
        assert status["lookups"] == [
            [_key(index).chunk_hash.hex() for index in [1, 2, 3]]
        ]
        assert status["controller"]["p2p_outstanding_pin_leases"] == 0
        assert status["controller"]["p2p_outstanding_pin_bytes"] == 0
        assert status["ram"]["io_pin_count"] == 0
        assert status["ram"]["read_locked_count"] == 0
        source_parent.send("stop")
        source.join(timeout=10)
        assert source.exitcode == 0
    finally:
        if receiver.pid is not None:
            _stop_process(receiver)
        _stop_process(source)
        source_parent.close()
        receiver_parent.close()
        receiver_child.close()
