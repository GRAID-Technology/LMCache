# SPDX-License-Identifier: Apache-2.0
"""Submission-local DMA ownership for MP-managed GDS destinations."""

# Standard
from collections.abc import Iterator
from contextlib import contextmanager
from threading import local

_state = local()


@contextmanager
def exclusive_read(address: int, size: int, stream: int) -> Iterator[None]:
    """Mark a leased byte range for synchronous submission on one host thread.

    Args:
        address: Start of an exclusive allocation with all prior consumers retired.
        size: Length in bytes. MP retains the allocation through final scatter.
        stream: Raw stream on which the GDS context submits its segments.
    """
    prior = getattr(_state, "lease", None)
    _state.lease = (address, address + size, stream)
    try:
        yield
    finally:
        _state.lease = prior


def covers(address: int, size: int, stream: int) -> bool:
    """Return whether this thread's lease covers the address, byte count and stream."""
    lease = getattr(_state, "lease", None)
    if lease is None:
        return False
    start, end, owner = lease
    return owner == stream and start <= address and address + size <= end
