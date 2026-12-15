# SPDX-License-Identifier: Apache-2.0
"""Select optional storage write scopes at the CUDA transfer boundary."""

# Standard
from collections.abc import Sequence
from contextlib import AbstractContextManager, nullcontext
from typing import Protocol, runtime_checkable

# First Party
from lmcache.v1.gpu_connector.gds_context import get_l1_gds_context
from lmcache.v1.memory_management import GDSMemoryObject, MemoryObj


@runtime_checkable
class WriteGroupBackend(Protocol):
    """Optional concrete capability; the common L1 GDS interface is unchanged."""

    def write_group(self, raw_stream: int) -> AbstractContextManager[None]:
        """Fence source reuse per write and storage completion at scope exit."""
        ...


def write_group_scope(
    memory_objs: Sequence[MemoryObj | None], raw_stream: int
) -> AbstractContextManager[None]:
    """Select a native scope for slab objects, or the ordinary transfer path.

    Args:
        memory_objs: Objects selecting the active L1 storage backend.
        raw_stream: Already registered CUDA transfer stream.

    Returns:
        Optional backend scope, or a no-op scope for unsupported storage.

    Raises:
        RuntimeError: The selected backend lacks its required native ABI.

    Notes:
        The supported topology has at most one GDS L1 per process. Every
        registered source-copy fence must precede reuse of its staging range;
        exit must install terminal fences before callers record completion.
    """
    for memory_obj in memory_objs:
        if isinstance(memory_obj, GDSMemoryObject):
            backend = get_l1_gds_context(memory_obj.get_l1_manager()).backend
            if isinstance(backend, WriteGroupBackend):
                return backend.write_group(raw_stream)
            break
    return nullcontext()
