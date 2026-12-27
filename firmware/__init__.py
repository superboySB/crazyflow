"""Synchronous, simulator-local client for PX4 v1.18.0 SITL."""

from __future__ import annotations

import os
import secrets
import signal
import socket
import struct
import subprocess
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, Self

import numpy as np

if TYPE_CHECKING:
    from types import TracebackType

_REQUEST = struct.Struct("<II22f")
_REPLY = struct.Struct("<QII12f")
_ZERO = np.zeros(22, np.float32)
_INVERSE = [0, 3, 1, 2]
_START = Path(__file__).resolve().with_name("rc.sitl")


class Sample(NamedTuple):
    """One uORB sample with action in actor order and motors in PX4 order."""

    timestamp_sample: int
    action: np.ndarray
    motors: np.ndarray
    previous: np.ndarray


class Sitl:
    """Start one isolated PX4 daemon. No UDP ports, drivers or vehicle connection."""

    def __init__(
        self, binary: str | Path = "outputs/px4/official/px4", *, timeout: float = 10, hz: int = 100
    ) -> None:
        """Select the binary, per-request timeout and native IMU rate."""
        if timeout <= 0 or not np.isfinite(timeout):
            raise ValueError("Timeout must be finite and positive")
        if hz not in (100, 200, 400, 500):
            raise ValueError("Expected a supported multiple of 100 Hz")
        self.hz = hz
        self.binary = Path(binary).resolve(strict=True)
        self.timeout = timeout
        self.sequence = 0
        self.last: Sample | None = None
        self.log = ""
        self._process = None
        self._mode = None

    def __enter__(self) -> Self:
        """Launch a fresh daemon and reset its policy before the first request."""
        if self._process is not None:
            raise RuntimeError("SITL is already running")
        self._dir = tempfile.TemporaryDirectory()
        self._output = tempfile.TemporaryFile()
        self._sock, peer = socket.socketpair(type=socket.SOCK_SEQPACKET)
        self._sock.settimeout(self.timeout)
        try:
            with peer:
                self._process = subprocess.Popen(
                    [
                        self.binary,
                        "-d",
                        "-s",
                        _START,
                        "-i",
                        str(1 + secrets.randbelow(1000000)),
                        "-w",
                        self._dir.name,
                    ],
                    env=dict(os.environ, CF_SITL_FD=str(peer.fileno()), CF_SITL_HZ=str(self.hz)),
                    pass_fds=(peer.fileno(),),
                    cwd=self._dir.name,
                    stdin=subprocess.DEVNULL,
                    stdout=self._output,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            self.reset()
        except BaseException as exc:
            self._finish()
            exc.add_note(self.log)
            raise
        return self

    def _exchange(self, opcode: int, observation: np.ndarray = _ZERO) -> Sample:
        if self._process is None:
            raise RuntimeError("Use 'with Sitl(...) as px4' to start the firmware")
        obs = np.asarray(observation, dtype="<f4")
        if obs.shape != (22,) or not np.isfinite(obs).all():
            raise ValueError("expected 22 finite observations")
        self.sequence += 1
        self._sock.sendall(_REQUEST.pack(self.sequence, opcode, *obs))
        packet = self._sock.recv(_REPLY.size)
        if len(packet) != _REPLY.size:
            raise RuntimeError("PX4 SITL bridge disconnected")
        stamp, seq, backend, *values = _REPLY.unpack(packet)
        if seq != self.sequence or not np.isfinite(values).all():
            raise RuntimeError("invalid SITL reply or sequence number")
        self.backend = ("rl_tools", "policy.hpp")[backend]
        return Sample(stamp, *np.asarray(values, np.float32).reshape(3, 4))

    def reset(self) -> None:
        """Reset both the test policy and the native controller's next activation."""
        self._exchange(0)
        self.last = None
        self._mode = None

    def _step(self, opcode: int, obs: np.ndarray) -> Sample:
        if self._mode not in (None, opcode):
            raise RuntimeError("reset before switching between native and direct control")
        self.last = self._exchange(opcode, obs)
        self._mode = opcode
        return self.last

    def step(self, obs: np.ndarray) -> np.ndarray:
        """Evaluate all 22 entries, including supplied history. Return the raw head."""
        return self._step(1, obs).action

    def motor_action(self, obs: np.ndarray) -> np.ndarray:
        """Direct path with the actual uORB actuator_motors readback in policy order."""
        return 2 * self._step(1, obs).motors[_INVERSE] - 1

    def native(self, obs: np.ndarray) -> np.ndarray:
        """Drive unmodified mc_raptor with relative errors. It maintains its own action history."""
        return self._step(2, obs).action

    def native_state(
        self,
        pos: np.ndarray,
        quat: np.ndarray,
        vel: np.ndarray,
        omega: np.ndarray,
        ref: np.ndarray,
        yaw: float = 0.0,
    ) -> np.ndarray:
        """Send ENU/FLU state and target. Quaternion xyzw, heading in radians."""
        if tuple(np.shape(x) for x in (pos, quat, vel, omega, ref)) != (
            (3,),
            (4,),
            (3,),
            (3,),
            (6,),
        ):
            raise ValueError(
                "Expected position, unit xyzw quaternion, velocity, body rates and 6D reference"
            )
        if abs(float(np.linalg.norm(quat)) - 1) > 1e-3:
            raise ValueError("Invalid attitude quaternion")
        state = np.concatenate((pos, quat, vel, omega, ref, (yaw, 0.0, 0.0)), dtype=np.float32)
        return self._step(4, state).action

    def _finish(self) -> None:
        self._sock.close()
        if self._process is not None:
            try:
                self._process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                os.killpg(self._process.pid, signal.SIGKILL)
                self._process.wait()
            self.returncode = self._process.returncode
            self._process = None
        self._output.seek(0)
        self.log = self._output.read().decode(errors="replace")
        self._output.close()
        self._dir.cleanup()

    def __exit__(
        self,
        kind: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Reap the entire child process group, including interrupted runs."""
        try:
            if exc is None:
                self._exchange(3)
        finally:
            self._finish()
            if exc is not None:
                exc.add_note(self.log)
        if exc is None and self.returncode:
            raise RuntimeError(self.log)
