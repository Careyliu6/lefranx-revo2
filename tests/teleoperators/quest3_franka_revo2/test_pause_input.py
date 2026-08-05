import os
import pty
import termios

import pytest

from lerobot.teleoperators.quest3_franka_revo2.pause_input import TerminalPauseKeySource
from tests.teleoperators.quest3_franka_revo2.conftest import FakePauseKeySource


def test_terminal_pause_key_source_reads_only_lowercase_q_without_enter_and_restores_tty():
    master_fd, slave_fd = pty.openpty()
    original = termios.tcgetattr(slave_fd)
    source = TerminalPauseKeySource(fd=slave_fd)
    try:
        source.open()
        os.write(master_fd, b"xq")
        assert source.poll_quit() is False
        assert source.poll_quit() is True
        source.close()
        assert termios.tcgetattr(slave_fd) == original
    finally:
        source.close()
        os.close(master_fd)
        os.close(slave_fd)


def test_terminal_pause_key_source_ignores_uppercase_q():
    master_fd, slave_fd = pty.openpty()
    source = TerminalPauseKeySource(fd=slave_fd)
    try:
        source.open()
        os.write(master_fd, b"Q")
        assert source.poll_quit() is False
    finally:
        source.close()
        os.close(master_fd)
        os.close(slave_fd)


def test_terminal_pause_key_source_close_is_idempotent_and_restores_tty():
    master_fd, slave_fd = pty.openpty()
    original = termios.tcgetattr(slave_fd)
    source = TerminalPauseKeySource(fd=slave_fd)
    try:
        source.open()
        source.close()
        source.close()
        assert termios.tcgetattr(slave_fd) == original
    finally:
        source.close()
        os.close(master_fd)
        os.close(slave_fd)


def test_terminal_pause_key_source_rejects_non_tty():
    read_fd, write_fd = os.pipe()
    try:
        with pytest.raises(RuntimeError, match="interactive TTY"):
            TerminalPauseKeySource(fd=read_fd).open()
    finally:
        os.close(read_fd)
        os.close(write_fd)


def test_fake_pause_key_source_consumes_only_lowercase_q_and_closes_once():
    source = FakePauseKeySource()

    source.open()
    source.keys.extend((b"x", b"q", b"Q"))

    assert source.poll_quit() is False
    assert source.poll_quit() is True
    assert source.poll_quit() is False
    source.close()
    source.close()

    assert source.open_calls == 1
    assert source.close_calls == 1
    assert source.is_open is False
