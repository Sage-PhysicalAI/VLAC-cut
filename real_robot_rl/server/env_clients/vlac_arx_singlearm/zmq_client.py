from __future__ import annotations

import io
import pickle
import time
from typing import Any

import zmq
from zmq.utils.monitor import recv_monitor_message


class _NumpyCompatUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith("numpy._core"):
            module = "numpy.core" + module[len("numpy._core") :]
        return super().find_class(module, name)


def _pickle_loads_compat(data: bytes) -> Any:
    return _NumpyCompatUnpickler(io.BytesIO(data)).load()


class VlacArxSingleArmZmqClient:
    def __init__(
        self,
        host: str,
        port: int,
        request_timeout_ms: int = 10_000,
        reset_request_timeout_ms: int | None = None,
        max_retries: int = 1,
        retry_sleep_sec: float = 0.5,
        name: str | None = None,
        connection_mode: str = "connect",
    ):
        self._host = str(host)
        self._port = int(port)
        self._request_timeout_ms = int(request_timeout_ms)
        reset_timeout_ms = int(
            reset_request_timeout_ms
            if reset_request_timeout_ms is not None
            else request_timeout_ms
        )
        self._reset_request_timeout_ms = reset_timeout_ms
        self.set_reset_request_timeout_ms(reset_timeout_ms)
        self._max_retries = max(1, int(max_retries))
        self._retry_sleep_sec = max(0.0, float(retry_sleep_sec))
        self._name = name or f"{self._host}:{self._port}"
        self._connection_mode = str(connection_mode)
        if self._connection_mode not in ("connect", "bind"):
            raise ValueError(
                "connection_mode must be 'connect' or 'bind', "
                f"got {self._connection_mode!r}."
            )
        self._ctx = zmq.Context()
        self._socket: zmq.Socket | None = None
        self._monitor_socket: zmq.Socket | None = None
        self._runtime_config: dict[str, Any] = {}
        self._needs_reconfigure = False
        self._connect()

    def _connect(self) -> None:
        if self._monitor_socket is not None:
            self._monitor_socket.setsockopt(zmq.LINGER, 0)
            self._monitor_socket.close()
            self._monitor_socket = None
        if self._socket is not None:
            self._socket.disable_monitor()
            self._socket.setsockopt(zmq.LINGER, 0)
            self._socket.close()
        self._socket = self._ctx.socket(zmq.REQ)
        self._socket.setsockopt(zmq.LINGER, 0)
        self._socket.setsockopt(zmq.RCVTIMEO, self._request_timeout_ms)
        self._socket.setsockopt(zmq.SNDTIMEO, self._request_timeout_ms)
        if hasattr(zmq, "TCP_KEEPALIVE"):
            self._socket.setsockopt(zmq.TCP_KEEPALIVE, 1)
        if hasattr(zmq, "TCP_KEEPALIVE_IDLE"):
            self._socket.setsockopt(zmq.TCP_KEEPALIVE_IDLE, 10)
        if hasattr(zmq, "TCP_KEEPALIVE_INTVL"):
            self._socket.setsockopt(zmq.TCP_KEEPALIVE_INTVL, 5)
        if hasattr(zmq, "TCP_KEEPALIVE_CNT"):
            self._socket.setsockopt(zmq.TCP_KEEPALIVE_CNT, 3)
        if hasattr(zmq, "HEARTBEAT_IVL"):
            self._socket.setsockopt(zmq.HEARTBEAT_IVL, 5000)
        if hasattr(zmq, "HEARTBEAT_TIMEOUT"):
            self._socket.setsockopt(zmq.HEARTBEAT_TIMEOUT, 15000)
        if hasattr(zmq, "HEARTBEAT_TTL"):
            self._socket.setsockopt(zmq.HEARTBEAT_TTL, 30000)
        if hasattr(zmq, "REQ_RELAXED"):
            self._socket.setsockopt(zmq.REQ_RELAXED, 1)
        if hasattr(zmq, "REQ_CORRELATE"):
            self._socket.setsockopt(zmq.REQ_CORRELATE, 1)
        monitor_events = zmq.EVENT_CONNECTED | zmq.EVENT_ACCEPTED | zmq.EVENT_DISCONNECTED
        self._monitor_socket = self._socket.get_monitor_socket(events=monitor_events)
        self._needs_reconfigure = bool(getattr(self, "_runtime_config", {}))
        endpoint = f"tcp://{self._host}:{self._port}"
        if self._connection_mode == "bind":
            self._socket.bind(endpoint)
        else:
            self._socket.connect(endpoint)

    def _timeout_ms_for_method(self, method: str) -> int:
        if method in {"reset", "finalize_episode"}:
            return self._reset_request_timeout_ms
        return self._request_timeout_ms

    def set_reset_request_timeout_ms(self, timeout_ms: int) -> None:
        timeout_ms = int(timeout_ms)
        if timeout_ms != -1 and timeout_ms <= 0:
            raise ValueError("reset_request_timeout_ms must be -1 or > 0")
        self._reset_request_timeout_ms = timeout_ms

    def _set_request_timeout(self, timeout_ms: int) -> None:
        assert self._socket is not None
        self._socket.setsockopt(zmq.RCVTIMEO, int(timeout_ms))
        # A reset may legitimately take minutes, but establishing transport
        # should still fail quickly enough to reconnect to a restarted service.
        self._socket.setsockopt(zmq.SNDTIMEO, self._request_timeout_ms)

    def _drain_monitor_events(self) -> bool:
        monitor_socket = getattr(self, "_monitor_socket", None)
        if monitor_socket is None:
            return False

        disconnected = False
        while True:
            try:
                event = recv_monitor_message(monitor_socket, flags=zmq.NOBLOCK)
            except zmq.Again:
                return disconnected
            disconnected |= event["event"] == zmq.EVENT_DISCONNECTED

    def _recv_response(self, timeout_ms: int) -> bytes:
        assert self._socket is not None
        monitor_socket = getattr(self, "_monitor_socket", None)
        if monitor_socket is None:
            return self._socket.recv()

        poller = zmq.Poller()
        poller.register(self._socket, zmq.POLLIN)
        poller.register(monitor_socket, zmq.POLLIN)
        deadline = None if timeout_ms == -1 else time.monotonic() + timeout_ms / 1000.0

        while True:
            if deadline is None:
                wait_ms = -1
            else:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    raise zmq.Again()
                wait_ms = max(1, int(remaining * 1000))

            events = dict(poller.poll(wait_ms))
            if self._socket in events:
                return self._socket.recv()
            if monitor_socket in events:
                if self._drain_monitor_events():
                    raise ConnectionError(
                        f"ZMQ peer disconnected from {self._host}:{self._port}"
                    )

    def _retry_request(
        self,
        method: str,
        attempt: int,
        timeout_ms: int,
        exc: Exception,
    ) -> None:
        self._connect()
        if attempt < self._max_retries:
            if self._retry_sleep_sec > 0.0:
                time.sleep(self._retry_sleep_sec)
            return
        raise TimeoutError(
            f"VLAC ARX single-arm service '{self._name}' method "
            f"'{method}' failed after {self._max_retries} attempts "
            f"({timeout_ms / 1000:.1f}s timeout each): {exc}"
        ) from exc

    def _request(self, method: str, **kwargs) -> Any:
        msg = {"method": method, "kwargs": kwargs}
        payload = pickle.dumps(msg, protocol=pickle.HIGHEST_PROTOCOL)
        timeout_ms = self._timeout_ms_for_method(method)

        for attempt in range(1, self._max_retries + 1):
            if self._drain_monitor_events():
                self._connect()
            if method != "configure" and getattr(self, "_needs_reconfigure", False):
                self._request(
                    "configure",
                    **getattr(self, "_runtime_config", {}),
                )
            try:
                assert self._socket is not None
                self._set_request_timeout(timeout_ms)
                self._socket.send(payload)
                response = _pickle_loads_compat(self._recv_response(timeout_ms))
            except (ConnectionError, zmq.Again, zmq.ZMQError) as exc:
                self._retry_request(method, attempt, timeout_ms, exc)
                continue

            if not isinstance(response, dict):
                raise RuntimeError(
                    f"VLAC ARX single-arm service '{self._name}' returned "
                    f"non-dict response: {type(response).__name__}."
                )
            if response.get("ok") is False:
                raise RuntimeError(
                    f"VLAC ARX single-arm service '{self._name}' error in "
                    f"'{method}': {response.get('error', 'unknown error')}"
                )
            if "error" in response:
                raise RuntimeError(
                    f"VLAC ARX single-arm service '{self._name}' error in "
                    f"'{method}': {response['error']}"
                )
            if "result" not in response:
                raise RuntimeError(
                    f"VLAC ARX single-arm service '{self._name}' response for "
                    f"'{method}' is missing 'result'."
                )
            result = response["result"]
            if method == "configure":
                self._runtime_config = {
                    **getattr(self, "_runtime_config", {}),
                    **kwargs,
                }
                self._needs_reconfigure = False
            return result

        raise RuntimeError("unreachable")

    def health(self) -> Any:
        return self._request("health")

    def reset(self, seed: int | None = None, options: dict[str, Any] | None = None) -> Any:
        return self._request("reset", seed=seed, options=options or {})

    def observe(self) -> Any:
        return self._request("observe")

    def finalize_episode(self, reason: str = "training_complete") -> Any:
        return self._request("finalize_episode", reason=str(reason))

    def configure(self, **kwargs) -> Any:
        return self._request("configure", **kwargs)

    def step(self, action) -> Any:
        return self._request("step", action=action)

    def chunk_step(self, action_chunk) -> Any:
        return self._request("chunk_step", action_chunk=action_chunk)

    def close(self) -> None:
        if self._monitor_socket is not None:
            self._monitor_socket.setsockopt(zmq.LINGER, 0)
            self._monitor_socket.close()
            self._monitor_socket = None
        if self._socket is not None:
            self._socket.disable_monitor()
            self._socket.setsockopt(zmq.LINGER, 0)
            self._socket.close()
            self._socket = None
        self._ctx.term()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
