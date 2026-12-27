"""Pack full-rate telemetry and score-window statistics in a self-contained HTML file."""

import base64
import json
from pathlib import Path

import numpy as np

from . import Trace


def encode(values: np.ndarray) -> str:
    """Preserve full fp32 precision. The browser reads the resulting bytes as a Float32Array."""
    return base64.b64encode(values.astype("<f4").tobytes()).decode("ascii")


def payload(h: Trace) -> dict:
    """Pack time-major rows [position, quaternion, RPM, command] for each method."""
    rows = np.concatenate((h.pos, h.quat, h.rpm, h.cmd), axis=-1)
    rows[~h.valid] = np.nan
    summary = h.metrics()[:, h.end]
    return {
        "name": h.name,
        "title": h.title,
        "methods": h.methods,
        "dt": h.dt,
        "start": h.start,
        "end": h.end,
        "stops": h.stops.tolist(),
        "max": h.rpm_max,
        "time": encode(h.time),
        "reference": encode(h.target),
        "traces": [encode(data) for data in rows],
        "tv": [encode(row) for row in h.tv],
        "scores": [[float(x) if np.isfinite(x) else None for x in row] for row in summary],
    }


def viewer(cases: list[Trace], path: Path) -> None:
    """Embed only local telemetry in the replay page. Never interpolate HTML from titles."""
    text = Path(__file__).with_name("replay.html").read_text(encoding="utf-8")
    pack = json.dumps([payload(h) for h in cases], separators=(",", ":"), allow_nan=False)
    path.write_text(text.replace("/*TELEMETRY*/", pack.replace("<", r"\u003c")), encoding="utf-8")
