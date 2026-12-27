"""Embed exact held-out decisions and sampled poses for synchronized offline analysis."""

import base64
import json
from pathlib import Path

import numpy as np

from . import video

LABELS = {
    "full": "MAPPO · 相对障碍",
    "mabptt": "MA-BPTT",
    "stencil": "MAPPO · 九点测距",
    "potential": "固定评分",
    "straight": "沿编队直行",
}
SUITES = {
    "mixed": "十柱双球",
    "dense": "加密柱阵与高速球",
    "wind": "风与机体扰动",
    "failure": "碰撞案例",
}


def explorer(args, tables):
    """Embed paired physical trajectories into a self-contained viewer."""
    records = []
    for name, title in SUITES.items():
        suite, index, _ = video.CASES[name]
        row = dict(name=title, index=index, methods=[])
        for method, label in LABELS.items():
            data, info = video.trajectory(args.root, tables, suite, index, name=method)
            n = len(data["pos"])
            row["columns"] = data["columns"].tolist()
            # One signed 16-bit row for each 20 ms event. Match release losslessly at thresholds
            # with explicit flags, avoiding any recomputation from the rounded display coordinates.
            grid = np.concatenate(
                (
                    500 * data["pos"].reshape(n, -1),
                    500 * data["ball"].reshape(n, -1),
                    data["air"],
                    1000 * data["gaps"],
                    data["flags"],
                    1000 * data["slot"].mean(-1, keepdims=True),
                ),
                axis=-1,
            )
            values = np.clip(np.rint(grid), -32767, 32767).astype("<i2")
            assert values.shape == (900, 25)
            row["methods"].append(
                dict(
                    label=label,
                    step=info["step"],
                    closest=int(data["gaps"].min(1).argmin()),
                    success=bool(info["success"]),
                    data=base64.b64encode(values.tobytes()).decode(),
                )
            )
            print(name, method, info["success"], flush=True)
        records.append(row)
    template = Path(__file__).with_name("explorer.html").read_text()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "explorer.html").write_text(template.replace("/*FLIGHT*/", json.dumps(records)))
