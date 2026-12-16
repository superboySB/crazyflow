"""Loopback client for a stateless short-range navigation policy."""

from __future__ import annotations

import base64
import json
import struct
from http.client import HTTPConnection
from urllib.parse import urlsplit

import numpy as np

from .teacher import Decision

DEFAULT_URL = "http://127.0.0.1:8630"
RGB_SHAPE = (288, 512, 3)
# Three physical float32 commands, UTF-8 byte count, instruction, then raw HWC RGB.
BINARY_HEADER = struct.Struct("<3fH")
MAX_TEXT_BYTES = 65535


class StudentClient:
    """Only a confirmed series of STOP predictions ends the current episode."""

    def __init__(self, url=DEFAULT_URL, stop_threshold=0.5, stop_confirmations=2, timeout=30):
        endpoint = urlsplit(url)
        if (
            endpoint.scheme != "http"
            or endpoint.hostname not in ("127.0.0.1", "localhost")
            or not endpoint.port
            or endpoint.path not in ("", "/")
            or endpoint.username is not None
            or endpoint.query
            or endpoint.fragment
        ):
            raise ValueError("Expected http://127.0.0.1:<port>")
        if not 0 <= stop_threshold <= 1 or stop_confirmations < 1:
            raise ValueError("Invalid STOP threshold or confirmation count")
        self.port = endpoint.port
        self.timeout = timeout
        self.binary = False
        self.threshold = stop_threshold
        self.confirmations = stop_confirmations
        self.instruction = None
        self.stop_probabilities = []

    def reset(self, instruction, seed=None):
        self.instruction = None
        self.stop_probabilities = []
        self.consecutive = 0
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("Empty instruction")
        self.instruction = instruction

    def _post(self, payload):
        # Use a direct connection without environment proxies, DNS or redirects.
        conn = HTTPConnection("127.0.0.1", self.port, timeout=self.timeout)
        try:
            if isinstance(payload, bytes):
                conn.request(
                    "POST", "/act-binary", payload, {"Content-Type": "application/octet-stream"}
                )
            else:
                conn.request(
                    "POST", "/act", json.dumps(payload), {"Content-Type": "application/json"}
                )
            response = conn.getresponse()
            if response.status != 200:
                raise RuntimeError(f"Student HTTP {response.status}: {response.read(512).decode()}")
            return json.load(response)
        finally:
            conn.close()

    def act(self, rgb, previous) -> Decision:
        if self.instruction is None:
            raise RuntimeError("Call reset() before an episode")
        previous = np.asarray(previous, dtype=float)
        if rgb.shape != RGB_SHAPE or rgb.dtype != np.uint8:
            raise ValueError("Expected uint8 RGB [288,512,3]")
        if previous.shape != (3,) or not np.isfinite(previous).all():
            raise ValueError("Expected a finite physical command")
        if not self.stop_probabilities and np.any(previous):
            raise ValueError("The initial command must be physical zero")
        if self.binary:
            text = self.instruction.encode("utf-8")
            if len(text) > MAX_TEXT_BYTES:
                raise ValueError("Instruction exceeds binary protocol size")
            header = BINARY_HEADER.pack(*previous, len(text))
            payload = b"".join((header, text, np.ascontiguousarray(rgb)))
        else:
            payload = {
                "instruction": self.instruction,
                "previous": previous.tolist(),
                "rgb_b64": base64.b64encode(rgb.tobytes()).decode("ascii"),
            }
        result = self._post(payload)
        delta = np.asarray(result["delta"], dtype=float)
        probability = float(result["stop_probability"])
        if delta.shape != (3,) or not np.isfinite(delta).all() or not 0 <= probability <= 1:
            raise ValueError("Invalid student prediction")
        self.stop_probabilities.append(probability)
        self.consecutive = self.consecutive + 1 if probability >= self.threshold else 0
        if self.consecutive >= self.confirmations:
            self.instruction = None
            return Decision(None, True, False)
        return Decision(delta, False, False)
