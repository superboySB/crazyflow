"""Loopback-only Crazyflow bridge for separate simulation and PyTorch environments.

Run one server per simultaneous rollout worker. Each connection begins with a reset.
All arrays are little-endian float32. Only fixed-shape numeric payloads are accepted.
"""

from __future__ import annotations

import argparse
import socket
from struct import Struct

import numpy as np

from aer.physics import PHYSICS_HZ, Flight, _batch

_HOST = "127.0.0.1"
_PORT = 28104
_HEADER = Struct("<4scHH")  # protocol version, operation, worlds, policy Hz
_MAGIC = b"AER1"
_TIMEOUT = 300


def _check(n: int, hz: int) -> int:
    if not 1 <= n <= 16384 or not isinstance(hz, (int, np.integer)) or hz <= 0 or PHYSICS_HZ % hz:
        raise ValueError("Expected 1..16384 worlds and a positive integer divisor of 500 Hz")
    ticks = PHYSICS_HZ // int(hz)
    if n * (ticks + 1) > 4_194_304:
        raise ValueError("Trace exceeds bridge capacity")
    return ticks


def _read(conn: socket.socket, size: int) -> bytearray:
    data = bytearray(size)
    view = memoryview(data)
    while view:
        n = conn.recv_into(view)
        if not n:
            raise EOFError("Flight bridge disconnected")
        view = view[n:]
    return data


def _payload(array: np.ndarray) -> memoryview:
    return memoryview(np.ascontiguousarray(array, dtype="<f4")).cast("B")


def _configure(conn: socket.socket) -> None:
    conn.settimeout(_TIMEOUT)
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)


class RemoteFlight:
    """Use the Flight API over a persistent connection to a local CPU simulator."""

    def __init__(self, initial: np.ndarray, port: int = _PORT, hz: int = 20) -> None:
        """Start a new independent rollout on a local worker."""
        self.n = len(initial)
        self.ticks = _check(self.n, hz)
        self.hz = int(hz)
        self._conn = socket.create_connection((_HOST, port), timeout=_TIMEOUT)
        try:
            _configure(self._conn)
            self.reset(initial)
        except BaseException:
            self.close()
            raise

    def _exchange(self, op: bytes, request: np.ndarray) -> np.ndarray:
        rows = 1 if op == b"R" else self.ticks + 1
        header = _HEADER.pack(_MAGIC, op, self.n, self.hz)
        try:
            self._conn.sendall(header)
            self._conn.sendall(_payload(request))
            if _read(self._conn, _HEADER.size) != header:
                raise RuntimeError("Flight bridge rejected request or sent an invalid header")
            raw = _read(self._conn, (12 + 3 * rows) * self.n * 4)
        except BaseException:
            self.close()
            raise
        result = np.frombuffer(raw, dtype="<f4")
        self.state = result[: self.n * 12].reshape(self.n, 12)
        self.trace = result[self.n * 12 :].reshape(rows, self.n, 3)
        return self.state

    def reset(self, initial: np.ndarray) -> np.ndarray:
        """Replace every initial state, clearing the simulator clock."""
        return self._exchange(b"R", _batch(initial, (self.n, 12), "initial state"))

    def step(self, command: np.ndarray) -> np.ndarray:
        """Execute a batch of [roll, pitch, yaw, thrust] commands and update trace."""
        return self._exchange(b"S", _batch(command, (self.n, 4), "attitude command"))

    def close(self) -> None:
        """Release the worker for another connection."""
        self._conn.close()


def serve(port: int = _PORT) -> None:
    """Serve sequential clients, reusing the last compiled Flight on matching resets."""
    flight = None
    try:
        with socket.create_server((_HOST, port), backlog=4) as listener:
            print(f"Crazyflow bridge ready on {_HOST}:{port}", flush=True)
            while True:
                conn, _ = listener.accept()
                with conn:
                    ready = False
                    try:
                        _configure(conn)
                        while True:
                            header = _read(conn, _HEADER.size)
                            magic, op, n, hz = _HEADER.unpack(header)
                            if magic != _MAGIC or op not in (b"R", b"S"):
                                raise ValueError("Invalid protocol header")
                            _check(n, hz)
                            same = flight is not None and (flight.n, flight.hz) == (n, hz)
                            if op == b"S" and not (ready and same):
                                raise ValueError("Step before matching reset")
                            width = 12 if op == b"R" else 4
                            arr = np.frombuffer(_read(conn, 4 * width * n), dtype="<f4")
                            batch = _batch(arr.reshape(n, width), (n, width), "payload")
                            if op == b"R":
                                if same:
                                    flight.reset(batch)
                                else:
                                    if flight is not None:
                                        flight.close()
                                    flight = Flight(batch, hz=hz, device="cpu")
                                    print(f"Initialized {n} worlds at {hz} Hz", flush=True)
                                ready = True
                            else:
                                flight.step(batch)
                            conn.sendall(header)
                            conn.sendall(_payload(flight.state))
                            conn.sendall(_payload(flight.trace))
                    except EOFError:
                        pass
                    except (OSError, ValueError, FloatingPointError) as exc:
                        print(f"Flight session ended: {exc}", flush=True)
    finally:
        if flight is not None:
            flight.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=_PORT)
    serve(parser.parse_args().port)
