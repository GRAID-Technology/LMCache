# SPDX-License-Identifier: Apache-2.0
"""Shared ObjectKey-to-filename codec for filesystem L2 adapters."""

# Future
from __future__ import annotations

# Standard
from typing import Optional

# First Party
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.distributed.key_codec import decode_fs_filename, encode_fs_filename

FILE_EXTENSION = ".data"


def object_key_to_filename(key: ObjectKey) -> str:
    """Build the canonical filesystem filename for an object key.

    Args:
        key: Object key to encode.

    Returns:
        A reversible filename ending in ``.data``.
    """
    return encode_fs_filename(key)


def filename_to_object_key(filename: str) -> Optional[ObjectKey]:
    """Decode a canonical filesystem filename into an object key.

    The accepted shapes are the four-field unsalted format and five-field
    salted format produced by :func:`object_key_to_filename`. Legacy
    three-field filenames do not carry an object-group id and are rejected.

    Args:
        filename: Basename to decode.

    Returns:
        The decoded object key, or ``None`` when the filename is invalid.
    """
    try:
        key = decode_fs_filename(filename)
    except ValueError:
        return None

    # Reject alternate spellings that decode to the same key. The native
    # connector only opens the canonical path, so counting a non-canonical
    # alias would overstate usable cache data.
    if object_key_to_filename(key) != filename:
        return None
    return key
