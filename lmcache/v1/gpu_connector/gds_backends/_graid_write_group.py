# SPDX-License-Identifier: Apache-2.0
"""Thin binding for Graid's private source-copy and storage-fence scope."""

# Standard
from collections.abc import Callable
from types import TracebackType
import ctypes


class NativeWriteGroup:
    """Retain the native owner while one CUDA transfer submits producer writes."""

    def __init__(
        self,
        library: ctypes.CDLL,
        session: ctypes.c_void_p,
        raw_stream: int,
        check: Callable[[int, str], None],
    ) -> None:
        """Bind the private ABI without changing the common GDS interfaces.

        Args:
            library: Already loaded matching Graid library.
            session: Live native session, borrowed from the backend.
            raw_stream: Registered caller CUDA stream.
            check: Backend's shared native-status translator.

        Raises:
            RuntimeError: The library lacks the private write-group ABI.
        """
        self._library = library
        self._session = session
        self._stream = ctypes.c_void_p(raw_stream)
        self._check = check
        try:
            self._begin = library.graid_l1_write_group_begin
            self._end = library.graid_l1_write_group_end
        except AttributeError as error:
            raise RuntimeError("Graid library lacks native write-group ABI") from error
        for function in (self._begin, self._end):
            function.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            function.restype = ctypes.c_int

    def __enter__(self) -> None:
        """Open the native scope; a rejected begin does not acquire ownership.

        Raises:
            OSError: Native scope admission fails.
        """
        self._check(
            self._begin(self._session, self._stream), "graid_l1_write_group_begin"
        )

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Fence all accepted members, including an exceptional body prefix.

        Args:
            exc_type: Body exception type, if any.
            exc_value: Body exception, if any.
            traceback: Body traceback, if any.

        Raises:
            OSError: Final native fencing fails; native owners remain retained.
        """
        self._check(self._end(self._session, self._stream), "graid_l1_write_group_end")
