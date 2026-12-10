# SPDX-License-Identifier: Apache-2.0
"""Graid startup gating, descriptor validation, and native completion contract."""

# Standard
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock
import ctypes
import errno
import fcntl
import os
import stat
import struct
import sys
import weakref

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.gpu_connector._gds_backends import create_backend
from lmcache.v1.gpu_connector.gds_backends.base import GDSUncertainCompletionError
from lmcache.v1.gpu_connector.gds_backends.graid import Backend


@pytest.fixture
def native(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Supply the versioned public C ABI without requiring a Graid driver."""
    lib = Mock()
    lib.graid_gds_abi_version.return_value = 1
    lib.graid_gds_capabilities.return_value = 3 | 512
    for symbol in (
        "validate_fd",
        "driver_open",
        "driver_close",
        "register_buffer",
        "unregister_buffer",
        "register_stream",
        "unregister_stream",
        "read_async",
        "read_sync",
        "write_async",
        "write_producer_async",
        "write_producer_sync",
    ):
        getattr(lib, f"graid_gds_{symbol}").return_value = 0
    monkeypatch.setattr(ctypes, "CDLL", lambda path: lib)
    monkeypatch.setattr(torch.version, "cuda", "test")
    monkeypatch.setattr(torch.version, "hip", None)

    def query(fd: int, output: object) -> int:
        geometry = struct.pack(
            "=Q8I16s", 42, 0, 1, 5, 2, 1, 4096, 4096, 512, b"0000:1b:00.0"
        )
        ctypes.memmove(output, geometry, len(geometry))
        return 0

    def fiemap(fd: int, request: int, output: bytearray) -> int:
        assert request == 0xC020660B
        struct.pack_into("=I", output, 20, 1)
        struct.pack_into(
            "=5Q4I", output, 32, 0, 8192, os.fstat(fd).st_size, 0, 0, 0x801, 0, 0, 0
        )
        return 0

    lib.graid_gds_query_geometry.side_effect = query
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    cupy = Mock()
    cupy.cuda.Device.return_value.pci_bus_id = "0000:1b:00.0"
    monkeypatch.setitem(sys.modules, "cupy", cupy)
    monkeypatch.setattr(fcntl, "ioctl", fiemap)
    return lib


def test_explicit_cuda_backend(native: Mock, monkeypatch: pytest.MonkeyPatch) -> None:
    """Selection requires CUDA and is never an automatic default."""
    backend = create_backend("graid")
    assert backend.name == "graid"
    assert not backend.is_default()
    native.graid_gds_driver_open.assert_not_called()
    monkeypatch.setattr(torch.version, "cuda", None)
    with pytest.raises(ValueError, match="CUDA"):
        create_backend("graid")


@pytest.mark.parametrize("soname", ["libgraid_gds.so.1", "libgraid_gds.so"])
def test_abi1_library_can_load_without_a_loader_cache_entry(
    native: Mock, monkeypatch: pytest.MonkeyPatch, soname: str
) -> None:
    """Find a packaged SONAME or an existing unversioned development library."""

    def load(path: str) -> Mock:
        if path != soname:
            raise OSError(f"{path} missing")
        return native

    monkeypatch.setattr(ctypes.util, "find_library", lambda name: None)
    monkeypatch.setattr(ctypes, "CDLL", load)
    assert Backend().library() is native


@pytest.mark.parametrize(("version", "capabilities"), [(2, 3), (1, 1), (1, 2)])
def test_native_qualification_gate(
    native: Mock, tmp_path: Path, version: int, capabilities: int
) -> None:
    """Reject incompatible ABI or unqualified operations before touching storage."""
    native.graid_gds_abi_version.return_value = version
    native.graid_gds_capabilities.return_value = capabilities
    slab = tmp_path / "lmcache_gds_slab.bin"
    slab.write_bytes(b"existing-cache")
    with pytest.raises(RuntimeError, match="ABI|qualified"):
        Backend().open_slab(str(tmp_path), 4096, True)
    assert slab.read_bytes() == b"existing-cache"


@pytest.mark.parametrize("reject_directory", [True, False])
def test_invalid_backing_preserves_slab(
    native: Mock, tmp_path: Path, reject_directory: bool
) -> None:
    """Both descriptors are validated before a preexisting file is truncated."""
    slab = tmp_path / "lmcache_gds_slab.bin"
    slab.write_bytes(b"existing-cache")

    def validate(fd: int) -> int:
        is_directory = stat.S_ISDIR(os.fstat(fd).st_mode)
        return -errno.ENODEV if is_directory == reject_directory else 0

    native.graid_gds_validate_fd.side_effect = validate
    backend = Backend()
    try:
        with pytest.raises(OSError, match="validate"):
            backend.open_slab(str(tmp_path), 4096, True)
        assert slab.read_bytes() == b"existing-cache"
    finally:
        backend.close_driver()


def test_directory_alias_and_slab_symlink(native: Mock, tmp_path: Path) -> None:
    """Resolve directory aliases, while refusing a slab symlink outside that dir."""
    directory = tmp_path / "nested"
    directory.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(directory, target_is_directory=True)
    victim = tmp_path / "victim"
    victim.write_bytes(b"preserve")
    (directory / "lmcache_gds_slab.bin").symlink_to(victim)
    backend = Backend()
    try:
        with pytest.raises(OSError):
            backend.open_slab(str(alias), 4096, True)
        assert victim.read_bytes() == b"preserve"
    finally:
        backend.close_driver()


@pytest.mark.parametrize(("size", "direct"), [(4096, False), (4095, True), (0, True)])
def test_invalid_slab_parameters(
    native: Mock, tmp_path: Path, size: int, direct: bool
) -> None:
    """O_DIRECT and a positive aligned size are mandatory at the public boundary."""
    with pytest.raises(ValueError, match="O_DIRECT|align|positive"):
        Backend().open_slab(str(tmp_path), size, direct)
    assert not (tmp_path / "lmcache_gds_slab.bin").exists()


def test_cpu_buffer_rejected(native: Mock) -> None:
    """Host tensors cannot be registered as DMA destinations."""
    with pytest.raises(ValueError, match="CUDA"):
        Backend().register_buffer(torch.empty(4096, dtype=torch.uint8))


def test_submission_reports_native_byte_count_and_alignment(
    native: Mock, tmp_path: Path
) -> None:
    """Expose short/error completion and reject unaligned I/O before submission."""

    def complete(
        fd: int,
        base: ctypes.c_void_p,
        size: int,
        file_offset: int,
        buffer_offset: int,
        result: ctypes.c_void_p,
        stream: ctypes.c_void_p,
    ) -> int:
        ctypes.cast(result, ctypes.POINTER(ctypes.c_int64))[0] = 2048
        return 0

    native.graid_gds_read_sync.side_effect = complete
    backend = Backend()
    slab = backend.open_slab(str(tmp_path), 8192, True)
    fd = slab.fd
    try:
        submission = slab.read_async(4096, 4096, 0, 0, 123)
        assert submission.bytes_done == 2048
        with pytest.raises(ValueError, match="align"):
            slab.read_async(4096, 4095, 0, 0, 123)
    finally:
        slab.close()
        slab.close()
        backend.close_driver()
    with pytest.raises(OSError):
        os.fstat(fd)


@pytest.mark.parametrize("native_status", [4096, -errno.EIO, -(1 << 63)])
def test_window_read_reports_terminal_status(
    native: Mock, tmp_path: Path, native_status: int
) -> None:
    """Direct caller-thread reads report terminal bytes or the uncertain sentinel."""

    def complete(*args: object) -> int:
        ctypes.cast(args[-2], ctypes.POINTER(ctypes.c_int64))[0] = native_status
        return 0

    native.graid_gds_read_sync.side_effect = complete
    backend = Backend()
    try:
        with backend.open_slab(str(tmp_path), 8192, True) as slab:
            assert slab.concurrent_read_windows == 2
            receipt = slab.read_window(4096, 4096, 0, 0, 123)
            if native_status == -(1 << 63):
                with pytest.raises(GDSUncertainCompletionError, match="lease"):
                    _ = receipt.bytes_done
            else:
                assert receipt.bytes_done == native_status
                native.graid_gds_read_async.assert_not_called()
    finally:
        backend.close_driver()


@pytest.mark.parametrize("raid_level", [5, 6])
def test_peer_read_state_refreshes_geometry(
    native: Mock, tmp_path: Path, raid_level: int
) -> None:
    """Peer routing distinguishes degradation from lost direct eligibility."""
    backend = Backend()
    try:
        with backend.open_slab(str(tmp_path), 8192, True) as slab:
            generation = 42
            capabilities = 1024

            def query(fd: int, output: object) -> int:
                geometry = struct.pack(
                    "=Q8I16s",
                    generation,
                    0,
                    1,
                    raid_level,
                    2,
                    raid_level - 4,
                    4096,
                    4096,
                    capabilities,
                    b"0000:1b:00.0",
                )
                ctypes.memmove(output, geometry, len(geometry))
                return 0

            native.graid_gds_query_geometry.side_effect = query
            state = slab.peer_read_state()
            assert state is not None and state.generation == 42 and not state.degraded
            generation, capabilities = 43, 4096 | 4
            state = slab.peer_read_state()
            assert state is not None and state.generation == 43 and state.degraded
            capabilities = 4
            with pytest.raises(OSError) as caught:
                slab.peer_read_state()
            assert caught.value.errno == errno.EOPNOTSUPP
    finally:
        backend.close_driver()


def test_staging_vmm_and_failed_release_retains_owner(
    native: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A logical 24 MiB view survives failed native release and supports retry."""
    size = 24 << 20
    padded = torch.empty(size + (64 << 10), dtype=torch.uint8)
    offset = (-padded.data_ptr()) % (64 << 10)
    pointer = padded.data_ptr() + offset
    cupy = Mock()
    cupy.ndarray.side_effect = lambda *args, **kwargs: padded[offset : offset + size]
    cupy.cuda.Device.return_value = nullcontext()
    monkeypatch.setitem(sys.modules, "cupy", cupy)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: None)

    def allocate(usable: int, out: object) -> int:
        cupy.cuda.runtime.free.assert_called_once_with(0)
        assert usable == size
        ctypes.cast(out, ctypes.POINTER(ctypes.c_void_p))[0] = pointer
        return 0

    native.graid_gds_allocate_buffer.side_effect = allocate
    native.graid_gds_release_buffer.side_effect = [-errno.EBUSY, 0]
    backend = Backend()
    buffer = backend.allocate_staging_buffer(size, torch.device("cuda", 0))
    assert buffer.nbytes == size
    assert buffer.data_ptr() == pointer
    with pytest.raises(OSError):
        backend.release_staging_buffer(buffer)
    owner = weakref.ref(buffer)
    del buffer
    retained = owner()
    assert retained is not None
    backend.release_staging_buffer(retained)
    backend.close_driver()


def test_staging_oversized_window_rejected_before_cuda_allocation(native: Mock) -> None:
    """The fixed native pin limit fails explicitly before allocating CUDA memory."""
    with pytest.raises(ValueError, match="1 GiB"):
        Backend().allocate_staging_buffer(1024 << 20, torch.device("cuda", 0))
    native.graid_gds_allocate_buffer.assert_not_called()


def test_write_requires_producer_parity_sidecar(native: Mock, tmp_path: Path) -> None:
    """A GPU write without a producer parity sidecar must fail without I/O."""
    backend = Backend()
    try:
        with backend.open_slab(str(tmp_path), 8192, True) as slab:
            with pytest.raises(ValueError, match="producer.*parity"):
                slab.write_async(4096, 4096, 0, 0, 123)
        native.graid_gds_write_async.assert_not_called()
    finally:
        backend.close_driver()


@pytest.mark.parametrize(
    ("level", "data_columns", "parity_columns"), [(5, 4, 1), (6, 3, 2)]
)
def test_strict_slab_uses_live_geometry_and_fiemap(
    native: Mock,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    level: int,
    data_columns: int,
    parity_columns: int,
) -> None:
    """Use the device's RAID phase even when the file offset has a different phase."""
    stripe = data_columns * 4096
    size = 4 * stripe

    def query(fd: int, output: object) -> int:
        assert stat.S_ISREG(os.fstat(fd).st_mode)
        ctypes.memmove(
            output,
            struct.pack(
                "=Q8I16s",
                42,
                0,
                1,
                level,
                data_columns,
                parity_columns,
                4096,
                4096,
                512 | 16,
                b"0000:1b:00.0",
            ),
            56,
        )
        return 0

    def fiemap(fd: int, request: int, output: bytearray) -> int:
        assert request == 0xC020660B
        assert os.fstat(fd).st_size == size
        struct.pack_into("=I", output, 20, 1)
        struct.pack_into("=5Q4I", output, 32, 0, 4096, size, 0, 0, 0x801, 0, 0, 0)
        return 0

    native.graid_gds_query_geometry.side_effect = query
    native.graid_gds_capabilities.return_value = 3 | 512
    cupy = Mock()
    cupy.cuda.Device.side_effect = lambda index: Mock(
        pci_bus_id=("0000:84:00.0", "0000:1b:00.0")[index]
    )
    monkeypatch.setitem(sys.modules, "cupy", cupy)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(
        torch.cuda, "can_device_access_peer", lambda first, second: True
    )
    monkeypatch.setattr(fcntl, "ioctl", fiemap)
    backend = Backend()
    backend.configure(
        {"write_windows_per_rank": 1},
        use_direct_io=True,
    )
    handle = backend.open_slab(str(tmp_path), size, True)
    try:
        assert backend.uses_windowed_transfers
        assert backend.foreground_transfer_alignment == stripe
        assert backend.restore_device == torch.device("cuda", 1)
        assert backend.allocation_ranges == ((stripe - 4096, 3 * stripe),)
        backend.validate_foreground_device(torch.device("cuda", 0))
        monkeypatch.setattr(
            torch.cuda, "can_device_access_peer", lambda first, second: False
        )
        with pytest.raises(ValueError, match="peer"):
            backend.validate_foreground_device(torch.device("cuda", 0))

        capacity = (1 << 20) // stripe * stripe
        padded = torch.empty(2 * capacity + 4096, dtype=torch.uint8)
        start = -padded.data_ptr() % 4096
        memory = padded[start : start + 2 * capacity]
        cupy.cuda.Device.side_effect = None
        cupy.cuda.Device.return_value = nullcontext()
        cupy.ndarray.return_value = memory
        monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())

        def allocate(usable: int, result: object) -> int:
            ctypes.cast(result, ctypes.POINTER(ctypes.c_void_p))[0] = memory.data_ptr()
            return 0

        native.graid_gds_allocate_buffer.side_effect = allocate
        native.graid_gds_release_buffer.return_value = 0
        native.graid_gds_write_producer_async.return_value = 0
        allocation, windows = backend.allocate_foreground_staging_group(
            1 << 20, torch.device("cuda", 0), 2
        )
        try:
            assert len(windows) == 2 and all(w.nbytes == capacity for w in windows)
            native.graid_gds_allocate_buffer.assert_called_once()
            submissions = [
                handle.write_async(window.data_ptr(), capacity, 0, 0, 123)
                for window in windows
            ]
            pbytes = (capacity // stripe) * parity_columns * 4096
            calls = native.graid_gds_write_producer_async.call_args_list
            assert [call.args[5:8] for call in calls] == [
                (2 * capacity, pbytes, 42),
                (2 * capacity + pbytes, pbytes, 42),
            ]
            submissions[0].result.value = -errno.EIO
            assert submissions[0].bytes_done == -errno.EIO
            submissions[1].result.value = -(1 << 63)
            with pytest.raises(
                GDSUncertainCompletionError, match="lease did not drain"
            ):
                _ = submissions[1].bytes_done
            native.graid_gds_write_async.assert_not_called()
        finally:
            backend.release_staging_buffer(allocation)
    finally:
        handle.close()
        backend.close_driver()


def test_graid_default_configuration() -> None:
    """An empty Graid config uses producer writes and 160 MiB direct reads."""
    backend = Backend()
    backend.configure({"write_windows_per_rank": 128}, use_direct_io=True)
    assert backend.concurrent_write_windows == 128
    backend.configure({}, use_direct_io=True)
    assert backend.uses_windowed_transfers
    assert backend.requires_registered_read_workspace
    assert backend.concurrent_write_windows == 32
    assert backend.read_workspace_bytes == 160 << 20
    assert backend.read_max_bytes_in_flight == 160 << 20


@pytest.mark.parametrize(
    ("windows", "diagnostic"),
    [
        (1, "producer-only native geometry or write ABI missing"),
        (32, "concurrent producer writes require an updated libgraid_gds"),
    ],
)
def test_strict_unsupported_slab_is_not_truncated(
    native: Mock, tmp_path: Path, windows: int, diagnostic: str
) -> None:
    """An older native stack cannot accidentally activate strict writes."""
    slab = tmp_path / "lmcache_gds_slab.bin"
    slab.write_bytes(b"existing-cache")
    del native.graid_gds_write_producer_async
    del native.graid_gds_write_producer_sync
    backend = Backend()
    try:
        with pytest.raises(RuntimeError, match=diagnostic):
            backend.configure(
                {"write_windows_per_rank": windows},
                use_direct_io=True,
            )
            backend.open_slab(str(tmp_path), 8192, True)
        assert slab.read_bytes() == b"existing-cache"
    finally:
        backend.close_driver()


@pytest.mark.parametrize("short_write", [False, True])
def test_host_direct_demotion_checks_padding_and_completion(
    native: Mock,
    tmp_path: Path,
    short_write: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Aligned RAM data can fill a padded slab range without CUDA staging."""
    # Standard
    import mmap

    backend = Backend()
    handle = backend.open_slab(str(tmp_path), 3 * 4096, True)
    write = os.pwritev
    if short_write:
        monkeypatch.setattr(os, "pwritev", lambda fd, payloads, offset: 0)
    try:
        with mmap.mmap(-1, 8192) as source:
            source[:4100] = b"x" * 4100
            with memoryview(source)[:4100] as payload:
                if short_write:
                    with pytest.raises(OSError, match="short"):
                        handle.write_from_host(payload, 0, 3 * 4096)
                else:
                    handle.write_from_host(payload, 0, 3 * 4096)
        contents = (tmp_path / "lmcache_gds_slab.bin").read_bytes()
        assert contents == (
            bytes(3 * 4096) if short_write else b"x" * 4100 + bytes(3 * 4096 - 4100)
        )
        native.graid_gds_allocate_buffer.assert_not_called()
    finally:
        monkeypatch.setattr(os, "pwritev", write)
        handle.close()
        backend.close_driver()


def test_slab_without_sync_reads_is_not_truncated(native: Mock, tmp_path: Path) -> None:
    """A library without synchronous direct reads cannot serve Graid."""
    slab = tmp_path / "lmcache_gds_slab.bin"
    slab.write_bytes(b"existing-cache")
    del native.graid_gds_read_sync
    with pytest.raises(RuntimeError, match="graid_gds_read_sync"):
        Backend().open_slab(str(tmp_path), 8192, True)
    assert slab.read_bytes() == b"existing-cache"


def test_graid_shared_read_workspace_capacity() -> None:
    """Read workspace capacity controls direct-read depth."""
    backend = Backend()
    backend.configure(
        {"read_workspace_bytes": 32 << 20},
        use_direct_io=True,
    )
    assert backend.read_workspace_bytes == 32 << 20
    assert backend.read_max_bytes_in_flight == 32 << 20
    assert backend.direct_read_workspace_limit == 32 << 20
    with pytest.raises(ValueError, match="at most 1022 MiB"):
        Backend.validate_config(
            {"read_workspace_bytes": 1 << 30},
            use_direct_io=True,
        )


@pytest.mark.parametrize("size", [0, -4096, True, 4097])
def test_graid_requires_positive_aligned_workspace(size: int) -> None:
    """Every Graid rank needs a nonzero, page-aligned read workspace."""
    with pytest.raises(ValueError, match="read_workspace_bytes"):
        Backend.validate_config({"read_workspace_bytes": size}, use_direct_io=True)
