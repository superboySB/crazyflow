"""Run the deployed decoder on withheld camera offsets, stratified by endpoint range."""

import argparse
import json
from functools import cache
from pathlib import Path

import torch
from torch.nn import functional as F

from scale_nav.data import load_episodes
from scale_nav.full_dataset import load_dict
from scale_nav.metric_transition import load_policy
from scripts.render_recovery import COUNT
from scripts.short_routes import describe
from scripts.summarize_offset import FAMILIES
from scripts.summarize_room import ROOT, check, digest, read

FAR_M = 1.5


def inputs(nav):
    poses = nav / "runs/dec20/poses"
    language = load_dict(poses / "train-siglip.pt")

    @cache
    def scene(name):
        return load_dict(poses / "features" / (name + ".pt"))

    x, t, y, short = [], [], [], []
    for i, e in enumerate(load_episodes(nav / "refs/ScaleNav", instructions="diverse")):
        if e.split != "val":
            continue
        data = scene(e.scene_id)
        idx = data["ids"].index(i)
        short.append(describe(e)["keep"])
        x.append(data["features"][0, idx, 4:])
        t.append(language[e.instruction].expand(COUNT - 4, -1))
        y.append(data["labels"][idx, 4:])
    check(len(x) == 140, "Validation demos changed")
    return (
        torch.cat(x),
        F.normalize(torch.cat(t), dim=-1),
        torch.cat(y),
        torch.tensor(short).repeat_interleave(COUNT - 4),
    )


def measure(xy, target):
    far = target.norm(dim=-1) >= FAR_M
    error = (xy - target).norm(dim=-1)
    bias = xy[far].norm(dim=-1) - target[far].norm(dim=-1)
    cosine = F.cosine_similarity(xy[far], target[far], dim=-1)
    return {
        "off_path_m": float(error.mean()),
        "close_m": float(error[~far].mean()),
        "far_m": float(error[far].mean()),
        "far_bias_m": float(bias.mean()),
        "far_degrees": float(cosine.clamp(-1, 1).acos().rad2deg().mean()),
    }


@torch.inference_mode()
def evaluate(folder, data):
    x, text, y, short = data
    selected = read(folder / "selected.json")
    check(digest(folder / "best.pt") == selected["sha256"], "Weight hash mismatch")
    net = load_policy(load_dict(folder / "best.pt"))
    check(net.centered and net.compass, "Expected centered compass policy")
    h = torch.zeros_like(y)
    h[:, 2] = y[:, 2]
    predictions = []
    for j in torch.arange(len(y)).split(256):
        z = net.encode(x[j])[:, None]
        xy, *_ = net.decode(z, text[j], h[j, None], torch.zeros_like(h[j, None]))
        predictions.append(xy[:, 0])
    xy = torch.cat(predictions)
    stats = measure(xy, y[:, :2])
    stats.update({"short_" + k: v for k, v in measure(xy[short], y[short, :2]).items()})
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nav", type=Path, default=Path("/nav"))
    p.add_argument("--root", type=Path, default=Path("/nav/runs/refocus/recovery"))
    p.add_argument("--parents", type=Path, default=ROOT / "assets/short")
    p.add_argument("--families", nargs="+", choices=FAMILIES, default=list(FAMILIES))
    a = p.parse_args()
    data = inputs(a.nav)
    distances = data[2][:, :2].norm(dim=-1)
    counts = {"far": int((distances >= FAR_M).sum()), "close": int((distances < FAR_M).sum())}
    short_distances = distances[data[3]]
    short_counts = {
        "far": int((short_distances >= FAR_M).sum()),
        "close": int((short_distances < FAR_M).sum()),
    }
    print("short", short_counts, flush=True)
    result = {"counts": counts, "short_counts": short_counts, "far_m": FAR_M, "models": {}}
    print(counts, flush=True)
    folders = {"short-jepa": a.parents / "jepa", "short-bc": a.parents / "bc"}
    for name in a.families:
        folders[name] = a.root / "export" / name
    for name, folder in folders.items():
        group = [evaluate(folder / f"wp-{seed}", data) for seed in range(3)]
        print(name, {k: sum(r[k] for r in group) / 3 for k in group[0]}, flush=True)
        result["models"][name] = group
    (a.root / "offset-probe.json").write_text(json.dumps(result, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
