# SPDX-License-Identifier: Apache-2.0
"""
Filesystem native L2 adapter config and factory.

Backed by the native C++ filesystem connector wrapped with
``NativeConnectorL2Adapter``.
"""

# Future
from __future__ import annotations

# Standard
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional
import os
import time

if TYPE_CHECKING:
    from lmcache.v1.distributed.internal_api import (
        L1MemoryDesc,
    )

# First Party
from lmcache.logging import init_logger
from lmcache.v1.distributed.api import (
    MemoryResidency,
    MemorySegment,
    MemoryTags,
    ObjectKey,
)
from lmcache.v1.distributed.l2_adapters.base import (
    L2AdapterInterface,
)
from lmcache.v1.distributed.l2_adapters.config import (
    L2AdapterConfigBase,
    register_l2_adapter_type,
)
from lmcache.v1.distributed.l2_adapters.factory import (
    register_l2_adapter_factory,
)
from lmcache.v1.distributed.l2_adapters.fs_key_codec import (
    FILE_EXTENSION,
    filename_to_object_key,
)

logger = init_logger(__name__)

# Enough reader threads for the default 1536 MiB budget to bind at 6 MiB
# objects (chunk_size 256), and for small objects to reach an array's
# ceiling, which takes a few hundred reads in flight.  Idle readers hold no
# file descriptor.
DEFAULT_NUM_READ_WORKERS = 256


def _validate_non_negative_int(name: str, raw: object) -> int:
    """Return ``raw`` if it is a non-negative ``int``.

    ``bool`` is rejected although it subclasses ``int``: ``true`` in a
    config would otherwise mean one.

    Raises:
        ValueError: If ``raw`` is a bool, not an int, or negative.
    """
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {raw!r}")
    return raw


@dataclass(frozen=True)
class _FSRecoverySnapshot:
    """Result of an ``fs_native`` startup scan."""

    key_sizes: dict[ObjectKey, int]
    skipped_file_count: int
    duration_seconds: float


def _scan_existing_cache_files(base_path: str) -> _FSRecoverySnapshot:
    """Synchronously discover canonical LMCache data files.

    Entries are ordered newest-to-oldest by modification time. The LRU
    listener reverses each store batch, so replaying this snapshot seeds its
    eviction order oldest-first when exact pre-restart access history is not
    available.

    Args:
        base_path: Top-level directory used by the native FS connector.

    Returns:
        Recovered object sizes and scan diagnostics.

    Raises:
        RuntimeError: If the directory cannot be traversed or a canonical
            cache file cannot be inspected.
    """
    started_at = time.perf_counter()
    recovered: list[tuple[int, str, ObjectKey, int]] = []
    skipped_file_count = 0

    try:
        with os.scandir(base_path) as entries:
            for entry in entries:
                if not entry.name.endswith(FILE_EXTENSION):
                    continue

                key = filename_to_object_key(entry.name)
                if key is None:
                    skipped_file_count += 1
                    continue

                try:
                    if not entry.is_file(follow_symlinks=True):
                        skipped_file_count += 1
                        continue
                    file_stat = entry.stat(follow_symlinks=True)
                except OSError as e:
                    raise RuntimeError(
                        f"Failed to inspect fs_native cache file {entry.path!r}: {e}"
                    ) from e

                recovered.append(
                    (file_stat.st_mtime_ns, entry.name, key, file_stat.st_size)
                )
    except OSError as e:
        raise RuntimeError(
            f"Failed to scan fs_native base_path {base_path!r}: {e}"
        ) from e

    recovered.sort(key=lambda item: (-item[0], item[1]))
    return _FSRecoverySnapshot(
        key_sizes={key: size for _mtime, _name, key, size in recovered},
        skipped_file_count=skipped_file_count,
        duration_seconds=time.perf_counter() - started_at,
    )


class FSNativeL2AdapterConfig(L2AdapterConfigBase):
    """
    Config for an L2 adapter backed by the native C++
    filesystem connector.

    Fields:
    - base_path: directory for storing KV cache files.
    - num_workers: C++ worker threads for I/O (default 4).
    - relative_tmp_dir: relative sub-dir for temp files.
    - use_odirect: bypass page cache via O_DIRECT.
    - num_read_workers: threads that run lookups and reads, and so the
      maximum reads in flight (default 256).  0 keeps the legacy path,
      where both run on the worker threads and the read depth against the
      device therefore equals num_workers.
    - read_max_bytes_in_flight: bytes the connector may keep outstanding
      against the device.  0 selects 1536 MiB when num_read_workers is
      positive; ignored otherwise.
      See docs/source/mp/l2_storage/fs_native.rst for how to size both.
    - read_ahead_size: trigger filesystem readahead by
      reading this many bytes first (optional).
    - max_capacity_gb: declared L2 capacity in GB, used for usage
      accounting. ``0`` (default) disables it. A value ``> 0`` does
      **not** bound disk usage on its own -- eviction runs only when
      the adapter spec also carries an ``eviction`` block, e.g.
      ``{"eviction": {"eviction_policy": "LRU"}}``. Without one,
      files accumulate past the declared capacity.
    - recover_on_startup: synchronously recover existing files (default True).
    """

    def __init__(
        self,
        base_path: str,
        num_workers: int = 4,
        relative_tmp_dir: str = "",
        use_odirect: bool = False,
        read_ahead_size: Optional[int] = None,
        max_capacity_gb: float = 0,
        num_read_workers: int = DEFAULT_NUM_READ_WORKERS,
        read_max_bytes_in_flight: int = 0,
        recover_on_startup: bool = True,
    ) -> None:
        """Build the config; see the class docstring for each field.

        Raises:
            ValueError: If ``num_read_workers`` or
                ``read_max_bytes_in_flight`` is not a non-negative integer.
        """
        self.base_path = base_path
        self.num_workers = num_workers
        self.relative_tmp_dir = relative_tmp_dir
        self.use_odirect = use_odirect
        self.read_ahead_size = read_ahead_size
        self.max_capacity_gb = max_capacity_gb
        self.recover_on_startup = recover_on_startup
        self.num_read_workers = _validate_non_negative_int(
            "num_read_workers", num_read_workers
        )
        self.read_max_bytes_in_flight = _validate_non_negative_int(
            "read_max_bytes_in_flight", read_max_bytes_in_flight
        )
        if num_read_workers == 0 and read_max_bytes_in_flight > 0:
            logger.warning(
                "fs_native: read_max_bytes_in_flight=%d is ignored because "
                "num_read_workers=0 selects the legacy read path.",
                read_max_bytes_in_flight,
            )

    @classmethod
    def from_dict(cls, d: dict) -> "FSNativeL2AdapterConfig":
        """Build configuration from an L2 adapter JSON object.

        Args:
            d: Parsed adapter configuration dictionary.

        Returns:
            Validated native filesystem adapter configuration.

        Raises:
            ValueError: If a field is missing or has an invalid value.
        """
        base_path = d.get("base_path")
        if not isinstance(base_path, str) or not base_path:
            raise ValueError("base_path must be a non-empty string")

        num_workers = d.get("num_workers", 4)
        if not isinstance(num_workers, int) or num_workers <= 0:
            raise ValueError("num_workers must be a positive integer")

        relative_tmp_dir = d.get("relative_tmp_dir", "")
        if not isinstance(relative_tmp_dir, str):
            raise ValueError("relative_tmp_dir must be a string")

        use_odirect = d.get("use_odirect", False)
        if not isinstance(use_odirect, bool):
            raise ValueError("use_odirect must be a boolean")

        read_ahead_size = d.get("read_ahead_size", None)
        if read_ahead_size is not None:
            if not isinstance(read_ahead_size, int) or read_ahead_size <= 0:
                raise ValueError("read_ahead_size must be a positive integer")

        max_capacity_gb = d.get("max_capacity_gb", 0)
        if not isinstance(max_capacity_gb, (int, float)) or max_capacity_gb < 0:
            raise ValueError("max_capacity_gb must be a non-negative number")
        if max_capacity_gb > 0 and d.get("eviction") is None:
            logger.warning(
                "fs_native: max_capacity_gb=%s is declared for %s but no "
                "'eviction' block is configured, so it is used for usage "
                "accounting only and will NOT bound disk usage. Add an "
                "eviction block to enforce it, e.g. "
                '"eviction": {"eviction_policy": "LRU"}.',
                max_capacity_gb,
                base_path,
            )

        recover_on_startup = d.get("recover_on_startup", True)
        if not isinstance(recover_on_startup, bool):
            raise ValueError("recover_on_startup must be a boolean")

        return cls(
            base_path=base_path,
            num_workers=num_workers,
            relative_tmp_dir=str(relative_tmp_dir),
            use_odirect=use_odirect,
            read_ahead_size=read_ahead_size,
            max_capacity_gb=float(max_capacity_gb),
            num_read_workers=d.get("num_read_workers", DEFAULT_NUM_READ_WORKERS),
            read_max_bytes_in_flight=d.get("read_max_bytes_in_flight", 0),
            recover_on_startup=recover_on_startup,
        )

    @classmethod
    def help(cls) -> str:
        """Return human-readable configuration field documentation.

        Returns:
            Help text for the ``fs_native`` adapter.
        """
        return (
            "FS native L2 adapter config fields:\n"
            "- base_path (str): directory for KV "
            "cache files (required)\n"
            "- num_workers (int): C++ worker threads "
            "for I/O (default 4, >0)\n"
            "- relative_tmp_dir (str): relative "
            "sub-dir for temp files (default empty)\n"
            "- use_odirect (bool): bypass page cache "
            "via O_DIRECT (default false)\n"
            "- num_read_workers (int): threads dedicated to "
            "reads, decoupling device queue depth from "
            "num_workers (default 256, 0 = legacy path)\n"
            "- read_max_bytes_in_flight (int): bytes kept "
            "outstanding against the device (default 0 = "
            "1536 MiB when num_read_workers > 0)\n"
            "- read_ahead_size (int): trigger fs "
            "readahead by reading this many bytes "
            "first (optional)\n"
            "- max_capacity_gb (float): declared L2 capacity in GB "
            "for usage accounting (default 0 = disabled). Does not "
            "bound disk usage by itself; add an 'eviction' block "
            "to enforce it\n"
            "- recover_on_startup (bool): scan existing cache files "
            "before readiness (default true)"
        )


def _create_fs_native_l2_adapter(
    config: L2AdapterConfigBase,
    l1_memory_desc: "Optional[L1MemoryDesc]" = None,
) -> L2AdapterInterface:
    """Create a NativeConnectorL2Adapter backed by the
    C++ filesystem connector."""
    try:
        # First Party
        from lmcache.lmcache_fs import (
            LMCacheFSClient,
        )
    except ImportError as e:
        raise RuntimeError(
            "FS native L2 adapter requires the C++ FS "
            "extension. Build with: pip install -e ."
        ) from e

    # Lazy import to avoid circular dependency
    # First Party
    from lmcache.v1.distributed.l2_adapters.native_connector_l2_adapter import (  # noqa: E501
        NativeConnectorL2Adapter,
    )

    assert isinstance(config, FSNativeL2AdapterConfig)
    native_client = LMCacheFSClient(
        config.base_path,
        config.num_workers,
        config.relative_tmp_dir,
        config.use_odirect,
        config.read_ahead_size or 0,
        config.num_read_workers,
        config.read_max_bytes_in_flight,
    )
    effective_read_budget = native_client.read_budget_bytes()
    recovery = _FSRecoverySnapshot({}, 0, 0.0)
    try:
        if config.recover_on_startup:
            recovery = _scan_existing_cache_files(config.base_path)
    except Exception:
        native_client.close()
        raise

    if recovery.skipped_file_count:
        logger.warning(
            "fs_native startup recovery skipped %d malformed or non-file "
            ".data entries under %s",
            recovery.skipped_file_count,
            config.base_path,
        )
    if config.shared:
        logger.warning(
            "fs_native base_path=%s is configured as shared; usage accounting "
            "is process-local and will not reflect later writes or deletes "
            "from other servers",
            config.base_path,
        )
    logger.info(
        "Created FS native L2 adapter: %s (workers=%d, odirect=%s, "
        "read_ahead=%s, num_read_workers=%d, "
        "read_max_bytes_in_flight=%d, recovery_enabled=%s, "
        "recovered_objects=%d, recovered_bytes=%d, recovery_seconds=%.3f)",
        config.base_path,
        config.num_workers,
        config.use_odirect,
        config.read_ahead_size,
        config.num_read_workers,
        effective_read_budget,
        config.recover_on_startup,
        len(recovery.key_sizes),
        sum(recovery.key_sizes.values()),
        recovery.duration_seconds,
    )
    residency = MemoryResidency.REMOTE if config.shared else MemoryResidency.LOCAL
    memory_tags = MemoryTags(MemorySegment.STORAGE, residency)
    try:
        return NativeConnectorL2Adapter(
            native_client,
            memory_tags,
            max_capacity_gb=config.max_capacity_gb,
            type_name="FSNativeL2Adapter",
            pad_buffers_to_alignment=config.use_odirect,
            initial_key_sizes=recovery.key_sizes,
            extra_status={
                "base_path": config.base_path,
                "use_odirect": config.use_odirect,
                "num_workers": config.num_workers,
                "read_ahead_size": config.read_ahead_size,
                "num_read_workers": config.num_read_workers,
                "read_max_bytes_in_flight": effective_read_budget,
                "pad_buffers_to_alignment": config.use_odirect,
                "startup_recovery_enabled": config.recover_on_startup,
                "startup_recovered_object_count": len(recovery.key_sizes),
                "startup_recovered_bytes": sum(recovery.key_sizes.values()),
                "startup_recovery_skipped_files": recovery.skipped_file_count,
                "startup_recovery_duration_seconds": recovery.duration_seconds,
            },
        )
    except Exception:
        native_client.close()
        raise


register_l2_adapter_type("fs_native", FSNativeL2AdapterConfig)
register_l2_adapter_factory("fs_native", _create_fs_native_l2_adapter)
