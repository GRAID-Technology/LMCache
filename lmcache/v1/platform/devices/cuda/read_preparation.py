# SPDX-License-Identifier: Apache-2.0
"""CUDA adaptation of optional native storage workspace preparation."""

# Standard
import errno

# Third Party
import torch

# First Party
from lmcache import torch_dev
from lmcache.v1.gpu_connector.gds_context import get_l1_gds_context
from lmcache.v1.memory_management import GDSMemoryObject, MemoryObj
from lmcache.v1.multiprocess.read_preparation import (
    NativePreparationPool,
    PreparedOperation,
    ReadPreparationBackend,
    ReadPreparationPool,
)
from lmcache.v1.platform import stream as platform_stream


def create_read_preparation_pool(
    memory_obj: MemoryObj,
    device: torch.device,
    stream: object,
    workspace_bytes: int,
    budget_bytes: int,
) -> ReadPreparationPool | None:
    """Select an optional backend and create its pool in the target CUDA context.

    Args:
        memory_obj: Object selecting the registered L1 backend.
        device: CUDA device holding the prepared workspace.
        stream: Registered cache-context stream selecting the GPU.
        workspace_bytes: Largest object-group workspace size in bytes.
        budget_bytes: Existing entire temporary allocation size in bytes.

    Returns:
        Generic object-based preparation pool, or None for unsupported objects,
        backends, or temporarily unavailable native resources. Creating a pool
        does not submit a storage read.

    Raises:
        OSError: Native setup fails for a reason other than EAGAIN pressure.
        RuntimeError: Required native ABI is unavailable.
    """
    if not isinstance(memory_obj, GDSMemoryObject):
        return None
    backend = get_l1_gds_context(memory_obj.get_l1_manager()).backend
    if not isinstance(backend, ReadPreparationBackend):
        return None
    with torch_dev.device(device), torch_dev.stream(stream):
        try:
            native_pool = backend.create_read_pool(
                platform_stream.stream_handle(device, stream),
                workspace_bytes,
                budget_bytes,
            )
        except OSError as error:
            if error.errno == errno.EAGAIN:
                # Optional LOOKUP preparation may use the registered RETRIEVE
                # workspace when native mapping resources are unavailable.
                return None
            raise
    return CudaReadPreparationPool(native_pool)


class CudaReadPreparationPool:
    """Translate object metadata at the CUDA/storage boundary before native IO."""

    def __init__(self, native_pool: NativePreparationPool) -> None:
        """Retain the native workspace pool.

        Args:
            native_pool: Native byte-range preparation pool.
        """
        self._native_pool = native_pool

    def prepare(self, memory_obj: MemoryObj) -> PreparedOperation | None:
        """Submit a slab-backed object without exposing slab offsets to MP.

        Args:
            memory_obj: Slab-backed object whose allocation is protected by IO pins.

        Returns:
            Native operation, or None when workspace resources are exhausted.

        Raises:
            ValueError: The object is not slab-backed.
            OSError: Native submission fails.
        """
        if not isinstance(memory_obj, GDSMemoryObject):
            raise ValueError("CUDA read preparation requires a slab-backed object")
        return self._native_pool.prepare(memory_obj.get_size(), memory_obj.slab_offset)

    def close(self) -> None:
        """Close the native pool after its physical consumers and leases retire.

        Raises:
            OSError: Native cleanup fails; the native owner remains retained.
        """
        self._native_pool.close()
