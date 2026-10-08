# SPDX-License-Identifier: Apache-2.0
"""Tests for eager ``fs_native`` startup recovery."""

# Standard
from pathlib import Path
from typing import cast
import os
import select

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.distributed.l2_adapters.fs_key_codec import object_key_to_filename
from lmcache.v1.distributed.l2_adapters.fs_native_l2_adapter import (
    FSNativeL2AdapterConfig,
    _create_fs_native_l2_adapter,
    _scan_existing_cache_files,
)
from lmcache.v1.memory_management import MemoryObj
from lmcache.v1.platform import consume_fd


class _BufferObject:
    def __init__(self, data: bytes | bytearray) -> None:
        self.data = bytearray(data)

    @property
    def byte_array(self) -> memoryview:
        return memoryview(self.data)

    def get_size(self) -> int:
        return len(self.data)


def _make_key(
    chunk_hash: bytes,
    *,
    model_name: str = "model",
    object_group_id: int = 0,
    cache_salt: str = "",
) -> ObjectKey:
    return ObjectKey(
        chunk_hash=chunk_hash,
        model_name=model_name,
        kv_rank=0x01020304,
        object_group_id=object_group_id,
        cache_salt=cache_salt,
    )


def _write_cache_file(
    directory: Path,
    key: ObjectKey,
    size: int,
    mtime_ns: int,
) -> Path:
    path = directory / object_key_to_filename(key)
    path.write_bytes(bytes(size))
    os.utime(path, ns=(mtime_ns, mtime_ns))
    return path


def _wait_for_event(event_fd: int, timeout_seconds: float = 5.0) -> None:
    readable, _, _ = select.select([event_fd], [], [], timeout_seconds)
    if not readable:
        raise TimeoutError(f"timed out waiting for event fd {event_fd}")
    consume_fd(event_fd)


def test_scan_recovers_logical_sizes_salts_and_newest_first(tmp_path: Path) -> None:
    oldest = _make_key(b"old", model_name="org/model", object_group_id=2)
    newest = _make_key(b"new", cache_salt="alice")
    _write_cache_file(tmp_path, oldest, 17, 1_000_000_000)
    _write_cache_file(tmp_path, newest, 31, 2_000_000_000)

    snapshot = _scan_existing_cache_files(str(tmp_path))

    assert list(snapshot.key_sizes.items()) == [(newest, 31), (oldest, 17)]
    assert snapshot.skipped_file_count == 0
    assert snapshot.duration_seconds >= 0


def test_scan_ignores_non_data_and_counts_invalid_data_entries(
    tmp_path: Path,
) -> None:
    valid = _make_key(b"valid")
    _write_cache_file(tmp_path, valid, 11, 1_000_000_000)
    (tmp_path / "write.tmp").write_bytes(b"temporary")
    (tmp_path / "notes.txt").write_text("unrelated")
    (tmp_path / "malformed.data").write_bytes(b"bad")
    (tmp_path / "model@0x00000000@deadbeef.data").write_bytes(b"legacy")
    (tmp_path / object_key_to_filename(_make_key(b"directory"))).mkdir()

    snapshot = _scan_existing_cache_files(str(tmp_path))

    assert snapshot.key_sizes == {valid: 11}
    assert snapshot.skipped_file_count == 3


def test_scan_failure_is_fatal(monkeypatch: pytest.MonkeyPatch) -> None:
    def _raise_permission_error(path: str) -> None:
        raise PermissionError(path)

    monkeypatch.setattr(os, "scandir", _raise_permission_error)

    with pytest.raises(RuntimeError, match="Failed to scan fs_native base_path"):
        _scan_existing_cache_files("/unreadable")


def test_native_adapter_restart_recovers_lookup_load_and_delete(
    tmp_path: Path,
) -> None:
    """A real native connector restart restores accounting before lookup."""
    key = _make_key(b"restart", cache_salt="alice")
    payload = b"persistent-native-fs-data"
    config = FSNativeL2AdapterConfig(
        base_path=str(tmp_path),
        max_capacity_gb=1,
    )

    try:
        first = _create_fs_native_l2_adapter(config)
    except RuntimeError as exc:
        pytest.skip(f"native FS extension is unavailable: {exc}")

    try:
        source = cast(MemoryObj, _BufferObject(payload))
        first.submit_store_task([key], [source])
        _wait_for_event(first.get_store_event_fd())
        result = first.pop_completed_store_tasks()
        assert len(result) == 1
        assert next(iter(result.values())).is_successful()
    finally:
        first.close()

    recovered = _create_fs_native_l2_adapter(config)
    try:
        usage = recovered.get_usage()
        assert usage.total_bytes_used == len(payload)
        assert dict(usage.bytes_by_cache_salt) == {"alice": len(payload)}

        lookup_id = recovered.submit_lookup_and_lock_task([key], {})
        _wait_for_event(recovered.get_lookup_and_lock_event_fd())
        lookup = recovered.query_lookup_and_lock_result(lookup_id)
        assert lookup is not None and lookup.test(0)

        destination_obj = _BufferObject(bytearray(len(payload)))
        destination = cast(MemoryObj, destination_obj)
        load_id = recovered.submit_load_task([key], [destination])
        _wait_for_event(recovered.get_load_event_fd())
        load = recovered.query_load_result(load_id)
        assert load is not None and load.test(0)
        assert bytes(destination_obj.data) == payload
        recovered.submit_unlock([key])

        recovered.delete([key])
        assert recovered.get_usage().total_bytes_used == 0
    finally:
        recovered.close()
