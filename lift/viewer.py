"""Create a standalone, network-free viewer for paired payload trajectories."""

import argparse
import base64
import json
from pathlib import Path

import numpy as np


def encode(data):
    v = np.rint(data * 1000.0)
    if not np.isfinite(v).all() or np.max(np.abs(v)) > 32767:
        raise ValueError("A trajectory exceeds the signed millimeter range")
    return base64.b64encode(v.astype("<i2").tobytes()).decode("ascii")


def trace(rows, i, n):
    end = rows["failure"][:, i]
    length = int(np.flatnonzero(end)[0] + 1) if end.any() else len(end)
    ix = np.unique(np.r_[np.arange(0, length, 10), length - 1])
    poses = rows["qpos"][ix, i].reshape(len(ix), n + 1, 7)[..., :3]
    controls = (1.0 + rows["act"][ix, i].mean(-1)) * 0.5
    values = np.concatenate((poses.reshape(len(ix), -1), rows["goal"][ix, i], controls), axis=1)
    return dict(length=length, code=int(end[length - 1]), data=encode(values))


def build(root, out, limit=4, left=None):
    meta = json.loads((root / "scores.json").read_text())
    if meta["quads"] != 2 or limit < 1 or meta.get("keep") == 0:
        raise ValueError("Use two aircraft and retain at least one trace")
    view = dict(n=meta["quads"], count=meta["count"], scenes={}, version=meta["source"][:10])
    tags = list(meta["selected"])
    if left is not None and left not in tags:
        raise ValueError(f"Choose --left from {tags}")
    view["left"] = left
    with np.load(root / "outcomes.npz") as records:
        for name, cfg in meta["scenarios"].items():
            scene = dict(
                steps=cfg["episode_length"],
                mass=round(cfg["payload_mass"] * 1000, 2),
                cable=round(cfg["cable_length"] * 100),
                methods={},
            )
            for tag in tags:
                success = records[f"{name}__{tag}__success"]
                m = meta["results"][name][tag]
                with np.load(root / name / (tag + ".npz")) as raw:
                    fields = {k: raw[k] for k in ("failure", "qpos", "goal", "act")}
                count = min(limit, fields["qpos"].shape[1])
                runs = [trace(fields, i, meta["quads"]) for i in range(count)]
                scene["methods"][tag] = dict(
                    success="".join(map(str, success.astype(int))),
                    code="".join(map(str, records[f"{name}__{tag}__code"])),
                    first=records[f"{name}__{tag}__first_failure"].tolist(),
                    survive=m["survived"],
                    error=m["penalized"],
                    runs=runs,
                )
            view["scenes"][name] = scene
    template = Path(__file__).with_suffix(".html").read_text()
    data = json.dumps(view, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(template.replace("__DATA__", data))
    print(out, out.stat().st_size)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scores", type=Path, default=Path("outputs/test"))
    p.add_argument("--out", type=Path, default=Path("outputs/replay.html"))
    p.add_argument("--limit", type=int, default=4)
    p.add_argument("--left", help="Controller to display initially")
    a = p.parse_args()
    build(a.scores, a.out, a.limit, a.left)


if __name__ == "__main__":
    main()
