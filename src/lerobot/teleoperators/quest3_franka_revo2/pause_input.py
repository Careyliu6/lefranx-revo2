import os
import select
import sys
import termios
import tty
from typing import Any, Protocol


class PauseKeySource(Protocol):
    def open(self) -> None: ...

    def poll_quit(self) -> bool: ...

    def close(self) -> None: ...


class TerminalPauseKeySource:
    def __init__(self, fd: int | None = None) -> None:
        self._fd = sys.stdin.fileno() if fd is None else fd
        self._original_attributes: list[Any] | None = None

    def open(self) -> None:
        if not os.isatty(self._fd):
            raise RuntimeError("paused Quest reconnect requires interactive TTY stdin")
        if self._original_attributes is not None:
            raise RuntimeError("pause key source is already open")
        self._original_attributes = termios.tcgetattr(self._fd)
        tty.setcbreak(self._fd)

    def poll_quit(self) -> bool:
        if self._original_attributes is None:
            raise RuntimeError("pause key source is not open")
        readable, _, _ = select.select([self._fd], [], [], 0.0)
        return bool(readable and os.read(self._fd, 1) == b"q")

    def close(self) -> None:
        if self._original_attributes is None:
            return
        original, self._original_attributes = self._original_attributes, None
        termios.tcsetattr(self._fd, termios.TCSADRAIN, original)
