# SPDX-License-Identifier: Apache-2.0
"""Mooncake Transfer Engine implementation of the transfer channel abstraction."""

# Standard
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Union
import os
import threading

# Third Party
import msgspec
import zmq

# First Party
from lmcache.logging import init_logger
from lmcache.v1.common.errors import LMCacheTimeoutError
from lmcache.v1.common.transfer_channel.api import (
    TransferChannelAddress,
    TransferChannelTransferResult,
    TransferChannelUncertainError,
)
from lmcache.v1.distributed.internal_api import L1MemoryDesc
from lmcache.v1.distributed.transfer_channel.abstract import (
    TransferChannelClient,
    TransferChannelContext,
    TransferChannelServer,
)
from lmcache.v1.distributed.transfer_channel.factory import (
    register_transfer_channel_factory,
)

if TYPE_CHECKING:
    # Third Party
    from mooncake.engine import TransferEngine

logger = init_logger(__name__)

# Timeout for each blocking recv during the client handshake. Without it a
# misconfigured/unreachable server url would block the connecting thread
# forever. Hard-coded for now.
_HANDSHAKE_TIMEOUT_MS = 60_000

INVALID_BATCH_ID = (1 << 64) - 1


############################################################
# Helper functions
############################################################
def _parse_url(url: str) -> tuple[str, int]:
    """Parse a ``host:port`` (optionally ``tcp://host:port``) into (host, port)."""
    stripped = url.split("://", 1)[-1]
    host, _, port = stripped.rpartition(":")
    if not host or not port:
        raise ValueError(f"Invalid transfer channel url: {url!r} (expected host:port)")
    return host, int(port)


def collect_env_var() -> tuple[str, str]:
    """Collect Mooncake Transfer Engine environment variables.
        By default, the protocol is ``tcp`` and the device ID is empty (CPU).
    Returns:
        tuple[str, str]: A tuple containing the protocol and device ID.
    """
    mc_te_protocol = os.getenv("MC_TE_PROTOCOL", "tcp")
    mc_te_device_id = os.getenv("MC_TE_DEVICE", "")
    return mc_te_protocol, mc_te_device_id


############################################################
# Handshake messages (msgspec, tagged union)
############################################################
class HandshakeMsgBase(msgspec.Struct, tag=True):
    pass


class InitReq(HandshakeMsgBase):
    advertise_url: str
    session_id: str
    buffer_base_ptr: int


class InitResp(HandshakeMsgBase):
    advertise_url: str
    session_id: str
    buffer_base_ptr: int


HandshakeMsg = Union[InitReq, InitResp]


############################################################
# Client
############################################################
@dataclass
class _MooncakeReadTask:
    """One SDK batch per object, retained until every object's safe completion."""

    batch_ids: list[int] = field(default_factory=list)
    completed: list[bool] = field(default_factory=list)
    uncertainty: str = ""


class MooncakeTeTransferChannelClient(TransferChannelClient):
    def __init__(
        self,
        context: "MooncakeTeTransferChannelContext",
        remote_session_id: str,
        remote_buffer_ptr: int,
    ):
        self._ctx = context
        self._remote_session_id = remote_session_id
        self._remote_buffer_ptr = remote_buffer_ptr

        self._task_counter = 0
        self._tasks: dict[int, _MooncakeReadTask] = {}
        self._closing = False
        self._lock = threading.Lock()

    def submit_read(
        self,
        local_addresses: list[TransferChannelAddress],
        remote_addresses: list[TransferChannelAddress],
        local_region: int | None = None,
    ) -> int:
        """Submit a read transfer from the remote addresses to the local addresses.

        Args:
            local_addresses: The local addresses to read into.
            remote_addresses: The remote addresses to read from.
            local_region: Must be None (L1).

        Returns:
            A unique task ID for this transfer.
        """
        if local_region is not None:
            raise ValueError("mooncake_te only reads into the L1 buffer")
        return self._submit_transfer("READ", local_addresses, remote_addresses)

    def submit_write(
        self,
        local_addresses: list[TransferChannelAddress],
        remote_addresses: list[TransferChannelAddress],
    ) -> int:
        """Submit a write transfer from the local addresses to the remote addresses.

        Args:
            local_addresses: The local addresses to send from.
            remote_addresses: The remote addresses to write into.

        Returns:
            A unique task ID for this transfer.
        """
        return self._submit_transfer("WRITE", local_addresses, remote_addresses)

    def _submit_transfer(
        self,
        operation: str,
        local_addresses: list[TransferChannelAddress],
        remote_addresses: list[TransferChannelAddress],
    ) -> int:
        """Submit one batched transfer and return its task id.

        Args:
            operation: ``"READ"`` (remote to local) or ``"WRITE"`` (local to
                remote).
            local_addresses: The local addresses of the transfer.
            remote_addresses: The remote addresses of the transfer.

        Raises:
            ValueError: The two address lists differ in length, or an object
                has different sizes on the two sides.
            RuntimeError: The engine refused the batch.
        """
        if len(local_addresses) != len(remote_addresses):
            raise ValueError(
                "local_addresses and remote_addresses must have equal length "
                f"({len(local_addresses)} != {len(remote_addresses)})"
            )
        local_ptrs = []
        remote_ptrs = []
        data_lengths = []
        for a in zip(local_addresses, remote_addresses, strict=True):
            if (
                not a[0].is_valid()
                or not a[1].is_valid()
                or a[0].offset + a[0].size > self._ctx.l1_memory_desc.size
            ):
                raise ValueError(
                    "Read addresses must fit valid registered memory ranges"
                )
            local_ptrs.append(a[0].offset + self._ctx.l1_memory_desc.ptr)
            remote_ptrs.append(a[1].offset + self._remote_buffer_ptr)
            if a[0].size != a[1].size:
                raise ValueError("local and remote sizes must match")
            data_lengths.append(a[0].size)
        with self._lock:
            if self._closing:
                raise RuntimeError("Transfer client is closing")
            task_id = self._task_counter
            self._task_counter += 1
            task = _MooncakeReadTask()
            self._tasks[task_id] = task
            # Mooncake 0.3.14 transfer_check_status checks only task zero.
            # Separate SDK batches make each success apply to exactly one object.
            for local_ptr, remote_ptr, length in zip(
                local_ptrs, remote_ptrs, data_lengths, strict=True
            ):
                task.uncertainty = (
                    "Mooncake submission did not establish a valid transfer"
                )
                try:
                    engine = self._ctx.mooncake_te_engine
                    submit = (
                        engine.batch_transfer_async_write
                        if operation == "WRITE"
                        else engine.batch_transfer_async_read
                    )
                    batch_id = submit(
                        self._remote_session_id, [local_ptr], [remote_ptr], [length]
                    )
                except (RuntimeError, OSError, ValueError) as error:
                    raise TransferChannelUncertainError(task.uncertainty) from error
                if batch_id <= 0 or batch_id >= (1 << 63):
                    raise TransferChannelUncertainError(task.uncertainty)
                task.batch_ids.append(batch_id)
                task.completed.append(False)
                task.uncertainty = ""
        return task_id

    def query_status(self, task_id: int) -> TransferChannelTransferResult:
        """Report completion only after every object's SDK batch succeeds.

        Args:
            task_id: Identifier returned by submit_read.

        Returns:
            Unfinished while an object is pending, otherwise all-success flags.

        Raises:
            KeyError: The task is unknown or already consumed.
            TransferChannelUncertainError: SDK error/timeout cannot prove that
                the physical buffers are no longer referenced. State is retained.
        """
        with self._lock:
            task = self._tasks[task_id]
            if task.uncertainty:
                raise TransferChannelUncertainError(task.uncertainty)
            for index, batch_id in enumerate(task.batch_ids):
                if task.completed[index]:
                    continue
                task.uncertainty = (
                    f"Mooncake batch {batch_id} has unknown physical completion"
                )
                try:
                    status = self._ctx.mooncake_te_engine.transfer_check_status(
                        batch_id
                    )
                except (RuntimeError, OSError, ValueError) as error:
                    raise TransferChannelUncertainError(task.uncertainty) from error
                if status == 0:
                    task.uncertainty = ""
                    continue
                if status != 1:
                    task.uncertainty = (
                        f"Mooncake batch {batch_id} status {status} "
                        "does not prove physical quiescence"
                    )
                    raise TransferChannelUncertainError(task.uncertainty)
                task.completed[index] = True
                task.uncertainty = ""
            if not all(task.completed):
                return TransferChannelTransferResult(finished=False)
            self._tasks.pop(task_id)
            return TransferChannelTransferResult(True, [True] * len(task.batch_ids))

    def close(self) -> None:
        """Refuse teardown while pending or uncertain reads may access buffers.

        Raises:
            TransferChannelUncertainError: Reads remain physically unresolved.
        """
        with self._lock:
            self._closing = True
            if self._tasks:
                raise TransferChannelUncertainError(
                    "Cannot close Mooncake client with pending or uncertain reads"
                )


############################################################
# Server
############################################################
class MooncakeTeTransferChannelServer(TransferChannelServer):
    """
    Note:
        The server uses a ZMQ REP socket for the metadata handshake.
        It's not using LMCache MQ because we think that's an overkill
        and we don't want to register the transfer-channel specific
        functions into the global LMCache MQ.
    """

    def __init__(
        self,
        listen_url: str,
        advertise_url: str,
        l1_memory_desc: L1MemoryDesc,
        context: "MooncakeTeTransferChannelContext",
    ) -> None:
        self._ctx = context
        self._listen_url = listen_url
        self._advertise_url = advertise_url
        self._l1_memory_desc = l1_memory_desc

        self._running = True
        self._socket = self._ctx.zmq_context.socket(zmq.REP)
        self._socket.setsockopt(zmq.LINGER, 0)
        host, port = _parse_url(listen_url)
        self._socket.bind(f"tcp://{host}:{port}")

        self._thread = threading.Thread(
            target=self._serve_loop, name="tc-mooncake_te-server", daemon=True
        )
        self._thread.start()

    def _serve_loop(self) -> None:
        poller = zmq.Poller()
        poller.register(self._socket, zmq.POLLIN)
        while self._running:
            try:
                events = dict(poller.poll(timeout=1000))  # ms
                if self._socket not in events:
                    continue
                req_bytes = self._socket.recv()
                req = msgspec.msgpack.decode(req_bytes, type=HandshakeMsg)
                resp = self._handle_msg(req)
                self._socket.send(msgspec.msgpack.encode(resp))
            except Exception:  # noqa: BLE001
                if self._running:
                    logger.exception("Error in transfer channel server loop")

    def _handle_msg(self, req: HandshakeMsg) -> HandshakeMsg:
        if isinstance(req, InitReq):
            # Learn the connecting peer's agent (idempotent on repeat).
            logger.info(
                "initialized transfer channel server with mooncake transfer engine "
                "%s:%s",
                self._ctx.advertise_host,
                self._ctx.mooncake_te_port,
            )
            self._ctx.register_client(
                key=req.advertise_url,
                client=MooncakeTeTransferChannelClient(
                    context=self._ctx,
                    remote_session_id=req.session_id,
                    remote_buffer_ptr=req.buffer_base_ptr,
                ),
            )
            return InitResp(
                advertise_url=self._ctx.advertise_url,
                buffer_base_ptr=self._ctx.l1_memory_desc.ptr,
                session_id=f"{self._ctx.advertise_host}:{self._ctx.mooncake_te_port}",
            )
        else:
            raise ValueError(f"Unexpected handshake message: {type(req)}")

    def close(self) -> None:
        """
        Close the transfer channel server, stopping the serve loop and
        closing the socket.
        """
        self._running = False
        if self._thread.is_alive():
            self._thread.join(timeout=5)
        self._socket.close(linger=0)


############################################################
# Context
############################################################
class MooncakeTeTransferChannelContext(TransferChannelContext):
    """Owns the single mooncake_te agent, the registered L1 buffer, and support
    the address translation.
    """

    def __init__(
        self,
        l1_memory_desc: L1MemoryDesc,
        listen_url: str,
        advertise_url: str,
    ) -> None:
        """
        Creates the transfer channel context using mooncake_te.

        Import the optional SDK only when creating this context, so discovering
        transfer-channel factories does not load Mooncake's native libraries.

        Args:
            l1_memory_desc: The description of the local L1 memory buffer to register.
            listen_url: The URL to listen on for incoming connections.
            advertise_url: The URL to advertise to peers for them to connect to us.

        Raises:
            ImportError: If the Mooncake SDK or one of its dependencies cannot
                be imported.
        """
        # Third Party
        from mooncake.engine import TransferEngine

        self._l1_memory_desc = l1_memory_desc
        self.listen_url = listen_url
        self.advertise_url = advertise_url
        host, port = _parse_url(advertise_url)
        self._advertise_host = host
        host, port = _parse_url(listen_url)
        self._listen_host = host
        self._mooncake_te_engine = TransferEngine()
        self._protocol, self._device_id = collect_env_var()
        ret = self._mooncake_te_engine.initialize(
            self._listen_host,
            "P2PHANDSHAKE",
            self._protocol,
            self._device_id,
        )
        if ret != 0:
            raise RuntimeError(f"Failed to initialize mooncake_te engine, ret={ret}")
        logger.info(
            "mooncake_te engine created, mooncake transfer engine port "
            "%s, protocol: %s, device: %s",
            self._mooncake_te_engine.get_rpc_port(),
            self._protocol,
            self._device_id,
        )
        self._mooncake_te_port = self._mooncake_te_engine.get_rpc_port()
        # Register the whole L1 buffer once (CPU/DRAM, fixed mooncake_te dev_id=0).
        ptr, size = l1_memory_desc.ptr, l1_memory_desc.size
        self._mooncake_te_engine.register_memory(ptr, size)

        # Build + prep a page-granular local xfer dlist over the whole buffer.
        self.zmq_context = zmq.Context.instance()

        # Clients keyed by the peer's advertised url. Populated either actively
        # (we dialed the peer) or reactively (the peer connected to our server).
        self._clients: dict[str, MooncakeTeTransferChannelClient] = {}
        self._lock = threading.Lock()
        self._closing = False
        self._closed = False

        # Exactly one server per context, bound eagerly at construction.
        self._server = MooncakeTeTransferChannelServer(
            listen_url=listen_url,
            advertise_url=advertise_url,
            l1_memory_desc=l1_memory_desc,
            context=self,
        )

    @property
    def advertise_host(self) -> str:
        """Return the host advertised to transfer-channel peers."""
        return self._advertise_host

    @property
    def l1_memory_desc(self) -> L1MemoryDesc:
        """Return the registered L1 memory-region description."""
        return self._l1_memory_desc

    @property
    def mooncake_te_engine(self) -> "TransferEngine":
        """Return the Mooncake Transfer Engine owned by this context."""
        return self._mooncake_te_engine

    @property
    def mooncake_te_port(self) -> int:
        """Return the Mooncake Transfer Engine RPC port."""
        return self._mooncake_te_port

    ############################################################
    # Address translation
    ############################################################
    def get_transfer_channel_address(
        self,
        lmcache_addresses: list[tuple[int, int]],
        region: int | None = None,
    ) -> list[TransferChannelAddress]:
        """
        Validate the given LMCache addresses (offset, size) against the
        registered L1 memory region and convert it to TransferChannelAddress

        Args:
            lmcache_addresses: List of (offset, size) tuples representing the LMCache
                addresses.
            region: Must be None (L1).

        Returns:
            A list of TransferChannelAddress corresponding to the given LMCache
            addresses.
        """
        if region is not None:
            raise ValueError("mooncake_te only reads into the L1 buffer")
        size = self._l1_memory_desc.size
        out = []
        for offset, obj_size in lmcache_addresses:
            if offset < 0 or obj_size <= 0 or offset + obj_size > size:
                raise ValueError(
                    f"Object [{offset:#x}, {offset + obj_size:#x}) is outside the "
                    f"registered L1 region [0x0, {size:#x})"
                )
            out.append(TransferChannelAddress(offset=offset, size=obj_size))
        return out

    ############################################################
    # Server / client management
    ############################################################
    def get_transfer_channel_server(self) -> MooncakeTeTransferChannelServer:
        return self._server

    def get_transfer_channel_client(
        self,
        peer_advertise_url: str,
    ) -> MooncakeTeTransferChannelClient:
        with self._lock:
            if self._closing:
                raise RuntimeError("Transfer context is closing")
            client = self._clients.get(peer_advertise_url)
            if client is not None:
                logger.error("found client")
                return client

        # Not yet known: actively connect to the peer and perform the handshake.
        client = self._connect(peer_advertise_url)
        return self.register_client(peer_advertise_url, client)

    def get_num_connected_clients(self) -> int:
        with self._lock:
            return len(self._clients)

    def register_client(
        self, key: str, client: MooncakeTeTransferChannelClient
    ) -> MooncakeTeTransferChannelClient:
        """
        Register a client for the given key (peer advertise url).

        A client already registered for ``key`` is kept; ``client`` is then a
        redundant duplicate (the active connect and the peer's inbound
        connection can race) and is closed.

        Args:
            key: The peer advertise url to register the client under.
            client: A freshly created MooncakeTeTransferChannelClient for the peer.

        Returns:
            The canonical client for ``key``: the previously registered one if
            present, otherwise ``client``.
        """
        with self._lock:
            if self._closing:
                client.close()
                raise RuntimeError("Transfer context is closing")
            existing = self._clients.get(key)
            if existing is None:
                self._clients[key] = client
                return client
            if existing is client:
                return client

        logger.debug("Reusing existing transfer channel client for %s", key)
        client.close()
        return existing

    def remove_transfer_channel_client(self, peer_advertise_url: str) -> None:
        """Discard the client for ``peer_advertise_url`` and free its resources.

        Call this when reads from the peer are no longer needed (e.g. the
        owning L2 adapter is being removed). Any task ids previously returned by
        that client become invalid. A later ``get_transfer_channel_client`` for
        the same peer returns a fresh client. The peer is not notified.

        Calling this for a peer with no current client does nothing.

        Args:
            peer_advertise_url: The ``host:port`` of the peer, as passed to
                ``get_transfer_channel_client``.
        """
        with self._lock:
            client = self._clients.get(peer_advertise_url)
            if client is None:
                return
            client.close()
            self._clients.pop(peer_advertise_url)

    ############################################################
    # Cleanup
    ############################################################
    def close(self) -> None:
        """Close idle clients before deregistering the shared memory region.

        Failed client teardown leaves the client registry and buffer registration
        owned, allowing known-complete reads to drain and close to be retried.
        New peer registrations are refused after teardown starts.

        Raises:
            TransferChannelUncertainError: A client may still access the buffer.
            RuntimeError: Registered transport resources cannot be released.
        """
        with self._lock:
            if self._closed:
                return
            self._closing = True
            for client in self._clients.values():
                client.close()
            server = self._server

        server.close()
        ret = self._mooncake_te_engine.unregister_memory(self._l1_memory_desc.ptr)
        if ret != 0:
            raise RuntimeError("Failed to unregister the Mooncake memory buffer")
        with self._lock:
            self._clients.clear()
            self._closed = True

    ############################################################
    # Helper functions
    ############################################################
    def _recv_handshake(self, socket: "zmq.Socket", server_url: str) -> bytes:
        """Receive one handshake reply, mapping a timeout to a clear error.

        Args:
            socket: The REQ socket awaiting the server's reply.
            server_url: The peer url being dialed (for the error message).

        Returns:
            The raw reply bytes.

        Raises:
            TimeoutError: If no reply arrives within the handshake timeout
                (e.g. the url is wrong/unreachable or the port is blocked).
        """
        try:
            return socket.recv()
        except zmq.Again as err:
            raise LMCacheTimeoutError(
                f"Timed out after {_HANDSHAKE_TIMEOUT_MS / 1000:.0f}s waiting for "
                f"a transfer-channel handshake reply from {server_url!r}. Check "
                f"that the peer is running and that the url/port is correct and "
                f"reachable."
            ) from err

    def _connect(self, server_url: str) -> MooncakeTeTransferChannelClient:
        socket = self.zmq_context.socket(zmq.REQ)
        socket.setsockopt(zmq.LINGER, 0)
        socket.setsockopt(zmq.RCVTIMEO, _HANDSHAKE_TIMEOUT_MS)
        host, port = _parse_url(server_url)
        socket.connect(f"tcp://{host}:{port}")
        try:
            # Stage 1: exchange agent metadata.
            session_id = f"{self._advertise_host}:{self._mooncake_te_port}"
            logger.info(
                "initiate connection to server %s with local session id %s",
                server_url,
                session_id,
            )
            socket.send(
                msgspec.msgpack.encode(
                    InitReq(
                        advertise_url=self.advertise_url,
                        session_id=session_id,
                        buffer_base_ptr=self._l1_memory_desc.ptr,
                    )
                )
            )
            init_resp = msgspec.msgpack.decode(
                self._recv_handshake(socket, server_url), type=HandshakeMsg
            )
            assert isinstance(init_resp, InitResp)
            remote_session_id = init_resp.session_id
        finally:
            socket.close(linger=0)

        return MooncakeTeTransferChannelClient(
            context=self,
            remote_session_id=remote_session_id,
            remote_buffer_ptr=init_resp.buffer_base_ptr,
        )


############################################################
# Factory registration
############################################################
def create_mooncake_te_transfer_channel_context(
    l1_memory_desc: L1MemoryDesc,
    listen_url: str,
    advertise_url: str,
    **kwargs,
) -> MooncakeTeTransferChannelContext:
    """Create a ``MooncakeTeTransferChannelContext``.

    Args:
        l1_memory_desc: Describes the L1 memory region to register.
        listen_url: ``host:port`` this peer's server binds to.
        advertise_url: ``host:port`` this peer advertises as its identity.

    Returns:
        A new ``MooncakeTeTransferChannelContext`` instance.
    """
    # logger.info(l1_memory_desc, listen_url, advertise_url, kwargs.get("backends"))
    return MooncakeTeTransferChannelContext(
        l1_memory_desc=l1_memory_desc,
        listen_url=listen_url,
        advertise_url=advertise_url,
    )


register_transfer_channel_factory(
    "mooncake_te", create_mooncake_te_transfer_channel_context
)
