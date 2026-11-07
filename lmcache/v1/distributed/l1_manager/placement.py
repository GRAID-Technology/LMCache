# SPDX-License-Identifier: Apache-2.0
"""Short cross-tier placement transactions, independent of physical I/O."""

# Standard
from collections.abc import Iterator
from contextlib import contextmanager
import threading

# First Party
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.distributed.internal_api import L1ManagerInterface


class L1PlacementCoordinator:
    """Serialize hierarchy admission decisions without maintaining a key index."""

    def __init__(self, managers: list[L1ManagerInterface]) -> None:
        """Bind the managers inspected during a placement transaction.

        Args:
            managers: Participating tiers in placement order.
        """
        self._managers = tuple(managers)
        self._lock = threading.Lock()

    @contextmanager
    def reservation_scope(self) -> Iterator[None]:
        """Hold placement exclusion through checks and reservations or commits.

        Acquire this scope before manager locks. Never perform I/O or wait for
        transfers while holding it. The scope is not reentrant.

        Yields:
            None while the placement decision is exclusively owned.
        """
        with self._lock:
            yield

    def contains_keys(
        self,
        keys: list[ObjectKey],
        exclude_owner: int | None = None,
    ) -> set[ObjectKey]:
        """Inspect resident, staging and retired allocations across tiers.

        Args:
            keys: Keys to check while holding reservation_scope.
            exclude_owner: Optional manager omitted, e.g. the committing tier.

        Returns:
            Keys allocated in at least one participating tier.
        """
        found: set[ObjectKey] = set()
        for manager in self._managers:
            if manager.l1_manager_id != exclude_owner:
                found.update(manager.contains_keys(keys))
        return found
