"""Generate one offline HTML report with paired flights and per-case test rates."""

import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from . import maps

LABELS = {
    "fixed3": "定速 3 m/s",
    "fixed5": "定速 5 m/s",
    "bend": "曲率限速",
    "fast": "B 样条 + 反馈",
    "mpc": "B 样条 + MPC",
    "route": "路线 PPO",
    "robust": "鲁棒 PPO",
    "vision_rl": "深度残差 PPO",
    "imu_rl": "状态残差 PPO",
    "depth": "路线 + 深度 PPO",
    "small": "路线 PPO · 2k",
    "transfer": "半数航线 PPO",
    "guard": "迁移 + 限速",
    "center": "迁移 + 居中",
    "center_guard": "居中 + 限速",
    "bc_vision": "深度 BC",
    "vision": "深度 DAgger",
    "bc_imu": "状态 BC",
    "imu": "状态 DAgger",
}


def encode(data):
    return base64.b64encode(data).decode("ascii")


def overlay(points, bounds):
    ids = np.rint((points[points[:, 2] > 0.20, :2] - bounds[0, :2]) * 20).astype(int)
    shape = np.rint((bounds[1, :2] - bounds[0, :2]) * 20).astype(int) + 1
    img = np.zeros(shape, dtype=np.uint8)
    img[tuple(ids.T)] = 1
    texture = Image.fromarray(img.T[::-1])
    texture.putpalette([10, 26, 42, 87, 123, 146])
    stream = io.BytesIO()
    texture.save(stream, format="PNG", optimize=True)
    return dict(image=encode(stream.getvalue()), bounds=bounds[:, :2].tolist())


def compact(trace, tree):
    """25 Hz plus the last recorded state. mm, mm/s and distance to the raw surface."""
    ix = np.unique(np.r_[np.arange(0, len(trace), 4), len(trace) - 1])
    p = trace[ix, :3]
    speed = np.linalg.norm(trace[ix, 7:10], axis=-1)
    packed = np.column_stack([p, speed, tree.query(p)[0]])
    mm = np.rint(packed * 1000)
    if np.max(np.abs(mm)) > 32767:
        raise ValueError("Trace does not fit the millimetre encoding")
    return encode(np.column_stack([ix, mm]).astype("<i2").tobytes())


def build(src, path):
    scores = json.loads((src / "scores.json").read_text())
    first = scores["seeds"][0]
    info = dict(
        domains=scores["counts"], seed=first, seeds=scores["seeds"], cases=[], maps=[], runs={}
    )
    with np.load(path, allow_pickle=False) as b:
        trees = []
        for i, bounds in enumerate(b["bounds"]):
            cloud = maps.cloud(b, i)
            info["maps"].append(overlay(cloud, bounds))
            trees.append(cKDTree(cloud))
        for i, name in enumerate(maps.NAMES):
            gates = b["gates"][i, : b["n_gates"][i]]
            info["cases"].append(
                dict(name=name, map=maps.MAP_ID[i], gates=np.round(gates.astype(float), 3).tolist())
            )
    with np.load(src / "outcomes.npz", allow_pickle=False) as a:
        for tag, meta in scores["policy"].items():
            if meta["seed"] not in (None, first):
                continue
            key = tag.removesuffix(f"_{first}") if meta["seed"] is not None else tag
            tags = [tag] if meta["seed"] is None else [f"{key}_{s}" for s in info["seeds"]]
            success = np.stack([a[f"{r}__success"] for r in tags])
            name = LABELS.get(key, key)
            data = dict(label=name, trained=meta["seed"] is not None, domains={})
            info["runs"][key] = data
            row = 0
            with np.load(src / (tag + ".npz"), allow_pickle=False) as poses:
                for domain, n in info["domains"].items():
                    flights = []
                    data["domains"][domain] = flights
                    for i, sid in enumerate(maps.MAP_ID):
                        trace = poses[f"{domain}_{i}"]
                        passed = [int(a[f"{tag}__gate{x}"][row, i]) for x in range(1, 5)]
                        status = next(
                            (
                                s
                                for k, s in (
                                    ("success", "逐门完成"),
                                    ("hit", "触碰点云"),
                                    ("bounds", "越界"),
                                )
                                if a[f"{tag}__{k}"][row, i]
                            ),
                            "超时",
                        )
                        flights.append(
                            dict(
                                frames=compact(trace, trees[sid]),
                                status=status,
                                ticks=[v for v in passed if v > 0],
                                time=int(a[f"{tag}__stop"][row, i]) + 1,
                                wins=success[:, row : row + n, i].sum(1).tolist(),
                            )
                        )
                    row += n
    return info


def main(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--maps", default=maps.DEFAULT)
    p.add_argument("--scores", type=Path, default=Path("outputs/test"))
    p.add_argument("--out", type=Path, default=Path("outputs/explorer.html"))
    args = p.parse_args(argv)
    data = build(args.scores, args.maps)
    template = Path(__file__).with_name("explore.html").read_text()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    args.out.write_text(template.replace("__PAYLOAD__", payload))
    print(args.out, args.out.stat().st_size, "bytes")
