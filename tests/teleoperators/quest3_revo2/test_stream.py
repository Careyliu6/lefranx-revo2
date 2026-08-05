import socket
import time

import pytest
from hand_tracking_sdk import (
    HandFilter,
    HandSide,
    ParseError,
    TCPServerConfig,
    TransportDisconnectedError,
    TransportTimeoutError,
)

from .conftest import explicit_cause_chain, landmarks_line, make_open_frame, wrist_line


def _unused_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _wait_until(check, timeout_s: float = 0.5) -> None:
    deadline = time.monotonic() + timeout_s
    while not check():
        if time.monotonic() >= deadline:
            raise AssertionError("Condition did not become true before timeout")
        time.sleep(0.002)


def _stream_is_bound(stream, port: int) -> bool:
    receiver = stream.receiver
    if receiver is None:
        return False
    try:
        return receiver.local_address == ("127.0.0.1", port)
    except Exception:
        return False


def test_read_timeout_policy_has_only_terminal_and_continue_members() -> None:
    from lerobot.teleoperators.quest3_revo2 import _stream as stream_module

    assert tuple(stream_module._ReadTimeoutPolicy.__members__) == (
        "TERMINAL",
        "CONTINUE",
    )


def test_strict_receiver_requires_enum_policy_before_base_initialization(monkeypatch) -> None:
    from lerobot.teleoperators.quest3_revo2 import _stream as stream_module

    config = TCPServerConfig(host="127.0.0.1", port=_unused_local_port())
    with pytest.raises(TypeError):
        stream_module._StrictTCPServerLineReceiver(config)

    base_initializations = []

    def record_base_initialization(*args, **kwargs) -> None:
        base_initializations.append((args, kwargs))

    monkeypatch.setattr(
        stream_module.TCPServerLineReceiver,
        "__init__",
        record_base_initialization,
    )
    with pytest.raises(TypeError, match="_ReadTimeoutPolicy"):
        stream_module._StrictTCPServerLineReceiver(
            config,
            read_timeout_policy="CONTINUE",
        )

    assert base_initializations == []


def test_frame_stream_requires_enum_policy_before_lifecycle_initialization(monkeypatch) -> None:
    from lerobot.teleoperators.quest3_revo2 import _stream as stream_module

    constructor_args = {
        "host": "127.0.0.1",
        "port": _unused_local_port(),
        "connect_timeout_s": 1.0,
        "read_timeout_s": 0.5,
        "hand_filter": HandFilter.RIGHT,
        "on_frame": lambda _: None,
        "thread_name": "quest-frame-stream-policy-test",
    }
    with pytest.raises(TypeError):
        stream_module._QuestFrameStream(**constructor_args)

    condition_initializations = []

    def record_condition_initialization(*args, **kwargs):
        condition_initializations.append((args, kwargs))
        raise AssertionError("policy validation happened after lifecycle initialization")

    monkeypatch.setattr(stream_module.threading, "Condition", record_condition_initialization)
    with pytest.raises(TypeError, match="_ReadTimeoutPolicy"):
        stream_module._QuestFrameStream(
            **constructor_args,
            read_timeout_policy="CONTINUE",
        )

    assert condition_initializations == []


def test_both_stream_uses_one_python_client_owner_and_routes_each_hand(monkeypatch) -> None:
    from lerobot.teleoperators.quest3_revo2 import _stream as stream_module

    client_instances = []
    receiver_instances = []
    real_client = stream_module.HTSClient
    real_receiver = stream_module._StrictTCPServerLineReceiver

    def counting_client(*args, **kwargs):
        client = real_client(*args, **kwargs)
        client_instances.append(client)
        return client

    class CountingReceiver(real_receiver):
        def __init__(self, config, *, read_timeout_policy):
            super().__init__(config, read_timeout_policy=read_timeout_policy)
            receiver_instances.append(self)

    monkeypatch.setattr(stream_module, "HTSClient", counting_client)
    monkeypatch.setattr(stream_module, "_StrictTCPServerLineReceiver", CountingReceiver)

    received = []
    port = _unused_local_port()
    stream = stream_module._QuestFrameStream(
        host="127.0.0.1",
        port=port,
        connect_timeout_s=1.0,
        read_timeout_s=0.5,
        hand_filter=HandFilter.BOTH,
        on_frame=received.append,
        thread_name="quest-frame-stream-test",
        read_timeout_policy=stream_module._ReadTimeoutPolicy.CONTINUE,
    )
    generation = stream.start()

    def receiver_is_bound() -> bool:
        receiver = stream.receiver
        if receiver is None:
            return False
        try:
            return receiver.local_address == ("127.0.0.1", port)
        except Exception:
            return False

    _wait_until(receiver_is_bound)
    right_socket = socket.create_connection(("127.0.0.1", port))
    left_socket = socket.create_connection(("127.0.0.1", port))
    right = make_open_frame(side=HandSide.RIGHT)
    left = make_open_frame(side=HandSide.LEFT)
    try:
        right_socket.sendall(
            (f"Head pose:, 0, 0, 0, 0, 0, 0, 1\n{wrist_line(right)}\n{landmarks_line(right)}\n").encode()
        )
        left_socket.sendall(f"{wrist_line(left)}\n{landmarks_line(left)}\n".encode())

        _wait_until(lambda: len(received) == 2)

        assert len(client_instances) == 1
        assert len(receiver_instances) == 1
        assert stream.client is client_instances[0]
        assert stream.receiver is receiver_instances[0]
        assert {frame.side for frame in received} == {HandSide.LEFT, HandSide.RIGHT}
    finally:
        stream.stop(generation)
        right_socket.close()
        left_socket.close()

    assert stream.client is None
    assert stream.receiver is None
    assert stream.thread is None


def test_continue_policy_survives_repeated_read_timeouts_without_replacing_owner(monkeypatch) -> None:
    from lerobot.teleoperators.quest3_revo2 import _stream as stream_module

    real_receiver = stream_module._StrictTCPServerLineReceiver

    class CountingTimeoutReceiver(real_receiver):
        def __init__(self, config, *, read_timeout_policy):
            super().__init__(config, read_timeout_policy=read_timeout_policy)
            self.timeout_count = 0

        def recv_line(self) -> str:
            try:
                return super().recv_line()
            except TransportTimeoutError:
                self.timeout_count += 1
                raise

    monkeypatch.setattr(stream_module, "_StrictTCPServerLineReceiver", CountingTimeoutReceiver)
    received = []
    port = _unused_local_port()
    stream = stream_module._QuestFrameStream(
        host="127.0.0.1",
        port=port,
        connect_timeout_s=1.0,
        read_timeout_s=0.02,
        hand_filter=HandFilter.RIGHT,
        on_frame=received.append,
        thread_name="quest-frame-stream-timeout-test",
        read_timeout_policy=stream_module._ReadTimeoutPolicy.CONTINUE,
    )
    generation = stream.start()

    _wait_until(lambda: _stream_is_bound(stream, port))
    peer = socket.create_connection(("127.0.0.1", port))
    try:
        frame = make_open_frame(source_frame_seq=1, source_ts_ns=1)
        peer.sendall(f"{wrist_line(frame)}\n{landmarks_line(frame)}\n".encode())
        _wait_until(lambda: len(received) == 1)

        receiver = stream.receiver
        client = stream.client
        thread = stream.thread
        assert isinstance(receiver, CountingTimeoutReceiver)
        _wait_until(lambda: receiver.timeout_count >= 3)

        assert stream.generation == generation
        assert stream.receiver is receiver
        assert stream.client is client
        assert stream.thread is thread
        assert thread is not None and thread.is_alive()
        assert stream.background_error is None

        next_frame = make_open_frame(source_frame_seq=2, source_ts_ns=2)
        peer.sendall(f"{wrist_line(next_frame)}\n{landmarks_line(next_frame)}\n".encode())
        _wait_until(lambda: len(received) >= 2)
    finally:
        stream.stop(generation)
        peer.close()


def test_continue_policy_keeps_post_telemetry_disconnect_terminal() -> None:
    from lerobot.teleoperators.quest3_revo2 import _stream as stream_module

    received = []
    port = _unused_local_port()
    stream = stream_module._QuestFrameStream(
        host="127.0.0.1",
        port=port,
        connect_timeout_s=1.0,
        read_timeout_s=0.02,
        hand_filter=HandFilter.RIGHT,
        on_frame=received.append,
        thread_name="quest-frame-stream-disconnect-test",
        read_timeout_policy=stream_module._ReadTimeoutPolicy.CONTINUE,
    )
    generation = stream.start()

    _wait_until(lambda: _stream_is_bound(stream, port))
    peer = socket.create_connection(("127.0.0.1", port))
    frame = make_open_frame()
    peer.sendall(f"{wrist_line(frame)}\n{landmarks_line(frame)}\n".encode())
    _wait_until(lambda: len(received) == 1)
    peer.close()
    try:
        _wait_until(lambda: stream.background_error is not None)
        assert isinstance(stream.background_error, TransportDisconnectedError)
        assert stream.generation == generation
    finally:
        stream.stop(generation)


def test_continue_policy_keeps_malformed_input_terminal() -> None:
    from lerobot.teleoperators.quest3_revo2 import _stream as stream_module

    port = _unused_local_port()
    stream = stream_module._QuestFrameStream(
        host="127.0.0.1",
        port=port,
        connect_timeout_s=1.0,
        read_timeout_s=0.02,
        hand_filter=HandFilter.RIGHT,
        on_frame=lambda _: None,
        thread_name="quest-frame-stream-malformed-test",
        read_timeout_policy=stream_module._ReadTimeoutPolicy.CONTINUE,
    )
    generation = stream.start()

    _wait_until(lambda: _stream_is_bound(stream, port))
    peer = socket.create_connection(("127.0.0.1", port))
    try:
        peer.sendall(b"malformed\n")
        _wait_until(lambda: stream.background_error is not None)
        assert isinstance(stream.background_error, ParseError)
    finally:
        stream.stop(generation)
        peer.close()


def test_continue_policy_keeps_callback_failure_terminal() -> None:
    from lerobot.teleoperators.quest3_revo2 import _stream as stream_module

    callback_error = RuntimeError("callback failure")

    def fail_callback(_frame) -> None:
        raise callback_error

    port = _unused_local_port()
    stream = stream_module._QuestFrameStream(
        host="127.0.0.1",
        port=port,
        connect_timeout_s=1.0,
        read_timeout_s=0.02,
        hand_filter=HandFilter.RIGHT,
        on_frame=fail_callback,
        thread_name="quest-frame-stream-callback-test",
        read_timeout_policy=stream_module._ReadTimeoutPolicy.CONTINUE,
    )
    generation = stream.start()

    _wait_until(lambda: _stream_is_bound(stream, port))
    peer = socket.create_connection(("127.0.0.1", port))
    frame = make_open_frame()
    try:
        peer.sendall(f"{wrist_line(frame)}\n{landmarks_line(frame)}\n".encode())
        _wait_until(lambda: stream.background_error is not None)
        assert stream.background_error is callback_error
    finally:
        stream.stop(generation)
        peer.close()


def test_continue_policy_keeps_unexpected_iterator_end_terminal(monkeypatch) -> None:
    from lerobot.teleoperators.quest3_revo2 import _stream as stream_module

    class EndingClient:
        def iter_events(self):
            return iter(())

    monkeypatch.setattr(stream_module, "HTSClient", lambda *args, **kwargs: EndingClient())
    stream = stream_module._QuestFrameStream(
        host="127.0.0.1",
        port=_unused_local_port(),
        connect_timeout_s=1.0,
        read_timeout_s=0.02,
        hand_filter=HandFilter.RIGHT,
        on_frame=lambda _: None,
        thread_name="quest-frame-stream-unexpected-end-test",
        read_timeout_policy=stream_module._ReadTimeoutPolicy.CONTINUE,
    )
    generation = stream.start()
    try:
        _wait_until(lambda: stream.background_error is not None)
        assert isinstance(stream.background_error, RuntimeError)
        assert "ended unexpectedly" in str(stream.background_error)
    finally:
        stream.stop(generation)


def test_failed_thread_start_rolls_back_owner_and_allows_next_generation(monkeypatch) -> None:
    from lerobot.teleoperators.quest3_revo2 import _stream as stream_module

    receivers = []
    real_receiver = stream_module._StrictTCPServerLineReceiver

    class RecordingReceiver(real_receiver):
        def __init__(self, config, *, read_timeout_policy):
            super().__init__(config, read_timeout_policy=read_timeout_policy)
            self.close_calls = 0
            receivers.append(self)

        def close(self) -> None:
            self.close_calls += 1
            super().close()

    real_thread_start = stream_module.threading.Thread.start
    start_failure = RuntimeError("thread start failure")
    start_attempts = 0

    def fail_first_thread_start(thread) -> None:
        nonlocal start_attempts
        start_attempts += 1
        if start_attempts == 1:
            raise start_failure
        real_thread_start(thread)

    monkeypatch.setattr(stream_module, "_StrictTCPServerLineReceiver", RecordingReceiver)
    monkeypatch.setattr(stream_module.threading.Thread, "start", fail_first_thread_start)

    stream = stream_module._QuestFrameStream(
        host="127.0.0.1",
        port=_unused_local_port(),
        connect_timeout_s=1.0,
        read_timeout_s=0.5,
        hand_filter=HandFilter.RIGHT,
        on_frame=lambda _: None,
        thread_name="quest-frame-stream-start-failure-test",
        read_timeout_policy=stream_module._ReadTimeoutPolicy.TERMINAL,
    )
    try:
        with pytest.raises(RuntimeError) as exc_info:
            stream.start()

        assert exc_info.value is start_failure
        assert stream.generation == 1
        assert receivers[0].close_calls == 1
        assert stream.receiver is None
        assert stream.client is None
        assert stream.thread is None

        replacement_generation = stream.start()

        assert replacement_generation == 2
        assert stream.receiver is receivers[1]
        assert stream.client is not None
        assert stream.thread is not None
    finally:
        thread = stream.thread
        if thread is not None and thread.ident is not None:
            stream.stop(stream.generation)
        for receiver in receivers:
            receiver.close()


@pytest.mark.parametrize("cycle_side", ["primary", "secondary"])
def test_append_exception_cause_rejects_preexisting_cycles_without_mutation(cycle_side: str) -> None:
    from lerobot.teleoperators.quest3_revo2 import _stream as stream_module

    primary = RuntimeError("primary")
    primary_root = ValueError("primary root")
    secondary = OSError("secondary")
    secondary_root = LookupError("secondary root")
    primary.__cause__ = primary_root
    secondary.__cause__ = secondary_root
    if cycle_side == "primary":
        primary_root.__cause__ = primary
    else:
        secondary_root.__cause__ = secondary
    original_causes = {
        id(error): error.__cause__ for error in (primary, primary_root, secondary, secondary_root)
    }

    with pytest.raises(ValueError, match="cycle"):
        stream_module._append_exception_cause(primary, secondary)

    for error in (primary, primary_root, secondary, secondary_root):
        assert error.__cause__ is original_causes[id(error)]


def test_start_and_close_failures_preserve_both_existing_cause_chains(monkeypatch) -> None:
    from lerobot.teleoperators.quest3_revo2 import _stream as stream_module

    receivers = []
    real_receiver = stream_module._StrictTCPServerLineReceiver
    close_root = LookupError("close root")
    close_error = OSError("close failure")
    close_error.__cause__ = close_root

    class FirstCloseFailsReceiver(real_receiver):
        def __init__(self, config, *, read_timeout_policy):
            super().__init__(config, read_timeout_policy=read_timeout_policy)
            self.close_calls = 0
            receivers.append(self)

        def close(self) -> None:
            self.close_calls += 1
            if self is receivers[0] and self.close_calls == 1:
                raise close_error
            super().close()

    real_thread_start = stream_module.threading.Thread.start
    start_root = ValueError("start root")
    start_error = RuntimeError("thread start failure")
    start_error.__cause__ = start_root
    start_attempts = 0

    def fail_first_thread_start(thread) -> None:
        nonlocal start_attempts
        start_attempts += 1
        if start_attempts == 1:
            raise start_error
        real_thread_start(thread)

    monkeypatch.setattr(stream_module, "_StrictTCPServerLineReceiver", FirstCloseFailsReceiver)
    monkeypatch.setattr(stream_module.threading.Thread, "start", fail_first_thread_start)

    stream = stream_module._QuestFrameStream(
        host="127.0.0.1",
        port=_unused_local_port(),
        connect_timeout_s=1.0,
        read_timeout_s=0.5,
        hand_filter=HandFilter.RIGHT,
        on_frame=lambda _: None,
        thread_name="quest-frame-stream-cause-chain-test",
        read_timeout_policy=stream_module._ReadTimeoutPolicy.TERMINAL,
    )
    try:
        with pytest.raises(RuntimeError) as exc_info:
            stream.start()

        assert exc_info.value is start_error
        actual_chain = explicit_cause_chain(exc_info.value)
        expected_chain = [start_error, start_root, close_error, close_root]
        assert len(actual_chain) == len(expected_chain)
        assert all(actual is expected for actual, expected in zip(actual_chain, expected_chain, strict=True))
        assert stream.generation == 1
        assert stream.receiver is None
        assert stream.client is None
        assert stream.thread is None

        replacement_generation = stream.start()

        assert replacement_generation == 2
        assert stream.receiver is receivers[1]
        assert stream.client is not None
        assert stream.thread is not None
    finally:
        thread = stream.thread
        if thread is not None and thread.ident is not None:
            stream.stop(stream.generation)
        for receiver in receivers:
            receiver.close()
