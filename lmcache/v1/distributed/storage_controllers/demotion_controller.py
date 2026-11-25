# SPDX-License-Identifier: Apache-2.0
"""Bounded RAM-to-GDS pressure demotion with exact allocation lifetimes."""

# Standard
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import threading
import time

# First Party
from lmcache.logging import init_logger
from lmcache.v1.distributed.api import L1AllocationPurpose, MemoryLayoutDesc, ObjectKey
from lmcache.v1.distributed.config import EvictionConfig
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.eviction import L1EvictionPolicy
from lmcache.v1.distributed.eviction_policy import CreateEvictionPolicy
from lmcache.v1.distributed.internal_api import (
    L1IOPin,
    L1ManagerInterface,
    MigrationCopyProvider,
)
from lmcache.v1.distributed.l1_manager.placement import L1PlacementCoordinator
from lmcache.v1.distributed.storage_controllers.eviction_controller import (
    L1EvictionController,
)
from lmcache.v1.memory_management import MemoryObj

logger = init_logger(__name__)
_MIGRATION_TAG = "ram_to_gds_demotion"
_RETRY_SECONDS = 1.0
_COMMIT_WAIT_SECONDS = 5.0
_STOP_WAIT_SECONDS = 36.0
_POLL_SECONDS = 0.1
_MAX_CANDIDATES = 32


@dataclass
class _Migration:
    """The one unpublished destination and the physical allocations it pins."""

    key: ObjectKey
    source: MemoryObj
    destination: MemoryObj
    source_pin: L1IOPin
    destination_pin: L1IOPin
    source_bytes: int


class RamToGdsDemotionController:
    """Move idle RAM victims instead of discarding them under ordinary pressure.

    One operation owns the provider at a time. A failed victim moves to the
    policy's recent end so unsupported layouts cannot starve other candidates.
    No manager, placement or policy lock is held during provider I/O or waits.
    """

    def __init__(
        self,
        ram: L1ManagerInterface,
        gds: L1ManagerInterface,
        coordinator: L1PlacementCoordinator,
        eviction_config: EvictionConfig,
        provider: MigrationCopyProvider,
        gds_eviction_controller: L1EvictionController | None = None,
    ) -> None:
        """Bind existing managers, policy and a single-flight copy provider.

        Args:
            ram: Permanent source tier, with the receive reserve inside its pool.
            gds: Destination slab owner.
            coordinator: Shared placement/invalidation exclusion.
            eviction_config: RAM pressure watermark and victim selection policy.
            provider: Validates physical completion before returning.
            gds_eviction_controller: Existing slab policy used for capacity retry.

        Raises:
            ValueError: RAM uses noop eviction or a nonpositive eviction ratio.
        """
        if (
            eviction_config.eviction_policy.lower() == "noop"
            or eviction_config.eviction_ratio <= 0
        ):
            raise ValueError(
                "Demotion requires a RAM eviction policy and positive ratio"
            )
        self._ram = ram
        self._gds = gds
        self._coordinator = coordinator
        self._eviction_config = eviction_config
        self._provider = provider
        self._policy = CreateEvictionPolicy(eviction_config)
        ram.register_listener(L1EvictionPolicy(self._policy))
        self._gds_eviction = gds_eviction_controller or L1EvictionController(
            gds,
            gds.config.eviction or eviction_config,
        )
        self._operation_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._run, name="RAM-GDS-demotion", daemon=True
        )
        self._started = False
        self._closed = False
        self._quarantined = False
        self._work: _Migration | None = None
        self._successes = 0
        self._failures = 0
        self._backoffs = 0
        self._retired_bytes = 0
        self._next_retry = 0.0
        self._last_error = ""

    def start(self) -> None:
        """Start automatic pressure checks; constructor alone starts no thread."""
        with self._state_lock:
            if self._closed or self._quarantined:
                raise RuntimeError("Demotion controller is closed or quarantined")
            if self._started:
                return
            self._started = True
            self._thread.start()

    def stop(self) -> None:
        """Stop admission and close only after physical migration work drains.

        Raises:
            RuntimeError: A copy remains active after the 36-second drain wait,
                completion is uncertain, or provider teardown fails. Preserve
                provider, staging and manager pins and retry or restart.
        """
        self._stop.set()
        if not self._operation_lock.acquire(timeout=_STOP_WAIT_SECONDS):
            raise RuntimeError("Demotion operation must drain before close")
        try:
            with self._state_lock:
                if self._quarantined:
                    raise RuntimeError("Uncertain demotion I/O requires restart")
                if self._closed:
                    return
            self._provider.close()
            with self._state_lock:
                self._closed = True
        finally:
            self._operation_lock.release()
        if self._started:
            self._thread.join(timeout=1.0)
            if self._thread.is_alive():
                raise RuntimeError("Demotion worker must drain before close")

    def demote_once(self) -> bool:
        """Try one pressure victim, serializing manual calls with the worker.

        Returns:
            True only after validated destination publication and RAM retirement.
            Busy, backoff, no idle victim and safe failures return False. Unknown
            completion quarantines the single operation and retains both pins.
        """
        if not self._operation_lock.acquire(blocking=False):
            return False
        try:
            with self._state_lock:
                if self._closed or self._quarantined or self._stop.is_set():
                    return False
                if time.monotonic() < self._next_retry:
                    return False
            used, _ = self._ram.get_memory_usage()
            ordinary_capacity = (
                self._ram.get_capacity_bytes()
                - self._ram.config.peer_receive_reserve_bytes
            )
            if used < ordinary_capacity * self._eviction_config.trigger_watermark:
                return False
            work = self._reserve_candidate()
            if work is None:
                with self._state_lock:
                    if self._next_retry <= time.monotonic():
                        self._backoffs += 1
                        self._next_retry = time.monotonic() + _RETRY_SECONDS
                return False
            with self._state_lock:
                self._work = work
            try:
                self._provider.copy(work.source, work.destination)
            except (OSError, ValueError) as exc:
                logger.exception("RAM-to-GDS copy failed with quiescent buffers")
                self._rollback(work)
                self._failed(work.key, str(exc))
                return False
            except Exception as exc:
                logger.exception("RAM-to-GDS copy completion is uncertain")
                self._quarantine(str(exc))
                return False
            deadline = time.monotonic() + _COMMIT_WAIT_SECONDS
            while True:
                committed = self._try_commit(work)
                if committed is not None:
                    break
                if self._stop.wait(_POLL_SECONDS) or time.monotonic() >= deadline:
                    committed = False
                    break
            if committed:
                self._gds.release_io_pin(work.destination_pin)
                self._ram.release_io_pin(work.source_pin)
                with self._state_lock:
                    self._successes += 1
                    self._retired_bytes += work.source_bytes
                    self._work = None
                    self._last_error = ""
                return True
            self._rollback(work)
            self._failed(
                work.key,
                "source invalidated, destination conflicted, or readers remained",
            )
            return False
        except Exception as exc:
            logger.exception("Demotion transaction failed unexpectedly")
            self._quarantine(str(exc))
            return False
        finally:
            self._operation_lock.release()

    def report_status(self) -> dict[str, object]:
        """Return bounded operation, pressure and failure state for diagnostics."""
        with self._state_lock:
            status: dict[str, object] = {
                "enabled": True,
                "provider_ready": True,
                "is_healthy": not self._quarantined and not self._closed,
                "eviction_policy": self._eviction_config.eviction_policy,
                "trigger_watermark": self._eviction_config.trigger_watermark,
                "eviction_ratio": self._eviction_config.eviction_ratio,
                "thread_alive": self._thread.is_alive(),
                "in_flight_bytes": self._work.source_bytes if self._work else 0,
                "successes": self._successes,
                "failures": self._failures,
                "backoffs": self._backoffs,
                "quarantined": self._quarantined,
                "retired_ram_bytes_total": self._retired_bytes,
                "next_retry_at": self._next_retry,
                "last_error": self._last_error,
                "max_in_flight": 1,
                "retry_seconds": _RETRY_SECONDS,
                "commit_wait_seconds": _COMMIT_WAIT_SECONDS,
            }
        status["copy_provider"] = self._provider.report_status()
        return status

    @contextmanager
    def _transaction(self) -> Iterator[None]:
        """Acquire placement then manager scopes by owner id, never across I/O."""
        with self._coordinator.reservation_scope(), ExitStack() as stack:
            for manager in sorted(
                (self._ram, self._gds), key=lambda item: item.l1_manager_id
            ):
                stack.enter_context(manager.migration_scope())
            yield

    def _reserve_candidate(self) -> _Migration | None:
        """Select via the lockless policy filter, then revalidate and pin idle data."""
        actions = self._policy.get_eviction_actions(
            self._eviction_config.eviction_ratio,
            key_eligible_filter=self._ram.is_key_evictable,
        )
        examined = 0
        for action in actions:
            for key in action.keys:
                examined += 1
                if examined > _MAX_CANDIDATES:
                    return None
                with self._transaction():
                    source_reservation = self._ram.reserve_migration_source(key)
                    if source_reservation is None:
                        if self._ram.contains_keys([key]):
                            self._policy.on_keys_touched([key])
                        continue
                    source, source_pin = source_reservation
                    with ExitStack() as reservations:
                        reservations.callback(self._ram.release_io_pin, source_pin)
                        layout = MemoryLayoutDesc(
                            source.get_shapes(), source.get_dtypes()
                        )
                        error, destination = self._gds.reserve_write(
                            [key],
                            [False],
                            layout,
                            tag=_MIGRATION_TAG,
                            purpose=L1AllocationPurpose.MIGRATION,
                        )[key]
                        if error == L1Error.OUT_OF_MEMORY:
                            self._gds_eviction.evict_once()
                            error, destination = self._gds.reserve_write(
                                [key],
                                [False],
                                layout,
                                tag=_MIGRATION_TAG,
                                purpose=L1AllocationPurpose.MIGRATION,
                            )[key]
                        if error != L1Error.SUCCESS or destination is None:
                            self._failed(key, "GDS capacity or admission unavailable")
                            return None
                        reservations.callback(
                            self._gds.finish_write_and_delete,
                            [key],
                            tag=_MIGRATION_TAG,
                        )
                        destination.metadata.fmt = source.get_memory_format()
                        destination_pin = self._gds.acquire_io_pin(
                            key,
                            tag=_MIGRATION_TAG,
                            memory_obj=destination,
                        )
                        if destination_pin is None:
                            raise RuntimeError(
                                "Migration destination could not be pinned"
                            )
                        reservations.callback(self._gds.release_io_pin, destination_pin)
                        work = _Migration(
                            key,
                            source,
                            destination,
                            source_pin,
                            destination_pin,
                            source.get_physical_size(),
                        )
                        reservations.pop_all()
                        return work
        return None

    def _try_commit(self, work: _Migration) -> bool | None:
        """Publish only while exact source residency has no remaining read leases."""
        with self._transaction():
            if self._ram.get_migration_source(work.source_pin) is not work.source:
                return False
            if not self._ram.can_retire_migration(work.source_pin):
                return None
            if (
                self._gds.get_migration_staging(work.destination_pin, _MIGRATION_TAG)
                is not work.destination
            ):
                return False
            outcome = self._gds.finish_write([work.key], tag=_MIGRATION_TAG)[work.key]
            if (
                outcome != L1Error.SUCCESS
                or self._gds.get_migration_source(work.destination_pin)
                is not work.destination
            ):
                return False
            deleted = self._ram.delete([work.key])[work.key]
            if deleted != L1Error.SUCCESS:
                raise RuntimeError("Idle migration source could not be retired")
            return True

    def _rollback(self, work: _Migration) -> None:
        """Discard only unpublished, quiescent destination staging and release pins."""
        with self._transaction():
            self._gds.finish_write_and_delete([work.key], tag=_MIGRATION_TAG)
            self._gds.release_io_pin(work.destination_pin)
            self._ram.release_io_pin(work.source_pin)
        with self._state_lock:
            self._work = None

    def _failed(self, key: ObjectKey, reason: str) -> None:
        """Rotate one failed victim and apply fixed backoff without a failed-key map."""
        self._policy.on_keys_touched([key])
        with self._state_lock:
            self._failures += 1
            self._backoffs += 1
            self._last_error = reason
            self._next_retry = time.monotonic() + _RETRY_SECONDS

    def _quarantine(self, reason: str) -> None:
        """Keep the one operation's physical allocations after unknown completion."""
        with self._state_lock:
            self._quarantined = True
            self._failures += 1
            self._last_error = reason
        self._stop.set()

    def _run(self) -> None:
        """Check pressure at a bounded cadence; copy execution stays single-flight."""
        while not self._stop.wait(_POLL_SECONDS):
            self.demote_once()
