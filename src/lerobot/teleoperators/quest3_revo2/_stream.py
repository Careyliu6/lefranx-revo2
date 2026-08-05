"""Single-owner strict Quest TCP frame stream lifecycle."""

import socket
import threading
from collections.abc import Callable, Iterator
from enum import Enum, auto

from hand_tracking_sdk import (
    ErrorPolicy,
    HandFilter,
    HandFrame,
    HTSClient,
    HTSClientConfig,
    StreamOutput,
    TCPServerConfig,
    TCPServerLineReceiver,
    TransportClosedError,
    TransportDisconnectedError,
    TransportMode,
    TransportTimeoutError,
)


class _ReadTimeoutPolicy(Enum):
    TERMINAL = auto()
    CONTINUE = auto()


def _append_exception_cause(primary: BaseException, secondary: BaseException) -> None:
    """Append a distinct explicit cause chain without overwriting either chain."""

    def validated_chain(error: BaseException) -> list[BaseException]:
        chain: list[BaseException] = []
        seen_ids: set[int] = set()
        current: BaseException | None = error
        while current is not None:
            if id(current) in seen_ids:
                raise ValueError("Explicit exception cause chain contains a cycle")
            seen_ids.add(id(current))
            chain.append(current)
            current = current.__cause__
        return chain

    primary_chain = validated_chain(primary)
    secondary_chain = validated_chain(secondary)
    primary_ids = {id(error) for error in primary_chain}
    if any(id(error) in primary_ids for error in secondary_chain):
        raise ValueError("Explicit exception cause chains overlap")
    primary_chain[-1].__cause__ = secondary


class _StrictTCPServerLineReceiver(TCPServerLineReceiver):
    """Apply explicit timeout policy while keeping empty preflight disconnects transient."""

    def __init__(
        self,
        config: TCPServerConfig,
        *,
        read_timeout_policy: _ReadTimeoutPolicy,
    ) -> None:
        if not isinstance(read_timeout_policy, _ReadTimeoutPolicy):
            raise TypeError("read_timeout_policy must be a _ReadTimeoutPolicy")
        super().__init__(config)
        self._read_timeout_policy = read_timeout_policy
        self._cancel_requested = threading.Event()
        self._lifecycle_lock = threading.Lock()

    def iter_lines(self) -> Iterator[str]:
        telemetry_started = False
        while not self._cancel_requested.is_set():
            try:
                line = self.recv_line()
            except TransportTimeoutError:
                if self._read_timeout_policy is _ReadTimeoutPolicy.TERMINAL:
                    raise
                continue
            except TransportDisconnectedError:
                if telemetry_started:
                    raise
                continue
            if self._cancel_requested.is_set():
                return
            telemetry_started = True
            yield line

    def cancel_wait(self) -> None:
        """Wake a blocked SDK receive without waiting for its accept timeout."""
        self._cancel_requested.set()
        with self._lifecycle_lock:
            try:
                address = self.local_address
            except TransportClosedError:
                return
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as wake_socket:
                wake_socket.connect(address)
                wake_socket.sendall(b"\n")

    def close(self) -> None:
        with self._lifecycle_lock:
            super().close()


class _QuestFrameStream:
    """Own one strict receiver/client/thread generation and route only hand frames."""

    def __init__(
        self,
        *,
        host: str,
        port: int,
        connect_timeout_s: float,
        read_timeout_s: float,
        hand_filter: HandFilter,
        on_frame: Callable[[HandFrame], None],
        thread_name: str,
        read_timeout_policy: _ReadTimeoutPolicy,
    ) -> None:
        if not isinstance(read_timeout_policy, _ReadTimeoutPolicy):
            raise TypeError("read_timeout_policy must be a _ReadTimeoutPolicy")
        self._host = host
        self._port = port
        self._connect_timeout_s = connect_timeout_s
        self._read_timeout_s = read_timeout_s
        self._hand_filter = hand_filter
        self._on_frame = on_frame
        self._thread_name = thread_name
        self._read_timeout_policy = read_timeout_policy
        self.condition = threading.Condition()
        self._generation = 0
        self._stop_event = threading.Event()
        self._receiver: _StrictTCPServerLineReceiver | None = None
        self._client: HTSClient | None = None
        self._thread: threading.Thread | None = None
        self._background_error: Exception | None = None
        self._cancelled = False

    @property
    def generation(self) -> int:
        with self.condition:
            return self._generation

    @property
    def receiver(self) -> _StrictTCPServerLineReceiver | None:
        with self.condition:
            return self._receiver

    @property
    def client(self) -> HTSClient | None:
        with self.condition:
            return self._client

    @property
    def thread(self) -> threading.Thread | None:
        with self.condition:
            return self._thread

    @property
    def background_error(self) -> Exception | None:
        with self.condition:
            return self._background_error

    @property
    def cancelled(self) -> bool:
        with self.condition:
            return self._cancelled

    def start(self) -> int:
        """Start one fresh stream generation and return its generation number."""
        with self.condition:
            if self._thread is not None:
                raise RuntimeError("Quest frame stream is already running")

            client_config = HTSClientConfig(
                transport_mode=TransportMode.TCP_SERVER,
                host=self._host,
                port=self._port,
                timeout_s=self._read_timeout_s,
                output=StreamOutput.FRAMES,
                hand_filter=self._hand_filter,
                error_policy=ErrorPolicy.STRICT,
                include_wall_time=False,
            )
            receiver = _StrictTCPServerLineReceiver(
                TCPServerConfig(
                    host=self._host,
                    port=self._port,
                    accept_timeout_s=self._connect_timeout_s,
                    read_timeout_s=self._read_timeout_s,
                ),
                read_timeout_policy=self._read_timeout_policy,
            )
            try:
                client = HTSClient(client_config, receiver_factory=lambda _: receiver)
            except Exception:
                receiver.close()
                raise

            self._generation += 1
            generation = self._generation
            stop_event = threading.Event()
            thread = threading.Thread(
                target=self._run,
                args=(client, stop_event, generation),
                name=self._thread_name,
                daemon=True,
            )
            self._stop_event = stop_event
            self._receiver = receiver
            self._client = client
            self._thread = thread
            self._background_error = None
            self._cancelled = False
            try:
                thread.start()
            except Exception as start_error:
                close_error: Exception | None = None
                try:
                    receiver.close()
                except Exception as exc:
                    close_error = exc
                if generation == self._generation:
                    if self._receiver is receiver:
                        self._receiver = None
                    if self._client is client:
                        self._client = None
                    if self._thread is thread:
                        self._thread = None
                if close_error is not None:
                    _append_exception_cause(start_error, close_error)
                raise
            return generation

    def _run(
        self,
        client: HTSClient,
        stop_event: threading.Event,
        generation: int,
    ) -> None:
        try:
            for event in client.iter_events():
                if stop_event.is_set():
                    return
                if isinstance(event, HandFrame):
                    self._on_frame(event)
            if not stop_event.is_set():
                raise RuntimeError("Quest 3 input stream ended unexpectedly")
        except Exception as exc:
            if not stop_event.is_set():
                with self.condition:
                    if generation == self._generation and self._background_error is None:
                        self._background_error = exc
                    self.condition.notify_all()
        finally:
            with self.condition:
                self.condition.notify_all()

    def request_cancel(self, expected_generation: int) -> None:
        """Mark an in-progress owner generation as cancelled and wake waiters."""
        with self.condition:
            if expected_generation != self._generation:
                return
            self._cancelled = True
            self.condition.notify_all()

    def stop(self, expected_generation: int) -> None:
        """Promptly stop and release one matching generation."""
        with self.condition:
            if expected_generation != self._generation:
                return
            self._stop_event.set()
            receiver = self._receiver
            thread = self._thread
        if receiver is not None:
            receiver.cancel_wait()
        if thread is not None and thread is not threading.current_thread():
            thread.join()
        if receiver is not None:
            receiver.close()
        with self.condition:
            if expected_generation != self._generation:
                return
            if self._receiver is receiver:
                self._receiver = None
            if self._client is not None and self._thread is thread:
                self._client = None
            if self._thread is thread:
                self._thread = None

    def clear(self, expected_generation: int) -> None:
        """Clear terminal/cancel state only for the still-current generation."""
        with self.condition:
            if expected_generation != self._generation:
                return
            self._background_error = None
            self._cancelled = False
