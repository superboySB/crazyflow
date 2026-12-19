"""Replay fixed demonstration motion. Validation only, never a closed-loop success rate."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scale_nav.data import habitat_yaw, load_episodes, recover_actions
from scale_nav.full_dataset import digest, load_dict, validate_rows
from scale_nav.full_student import transform_text
from scale_nav.metric_transition import load_policy
from scale_nav.waypoint import NEAR, targets
from scale_nav.waypoint_tracking import TRACKERS, bounded_waypoint, update_waypoint
from scripts.cache_reflected_text import reflect
from scripts.train_student import write_json


def validation_images(nav, source):
    arrays = []
    for side in ("features", "mirror"):
        folder = nav / "data/full" / side / "simulation"
        path = folder / "manifest.json"
        meta = json.loads(path.read_text())
        rows = meta["rows"]
        validate_rows(rows, source, "simulation")
        sha = digest(path)
        if side == "features":
            original = meta
        elif meta.pop("transform") != "horizontal_flip" or meta != original:
            raise ValueError("Invalid reflected image cache")
        blocks = []
        first = 0
        for i, count in enumerate(meta["blocks"]):
            group = rows[first : first + count]
            first += count
            if all(r["split"] != "val" for r in group):
                continue
            batch = load_dict(folder / f"batch-{i:04d}.pt")
            if batch["fingerprint"] != sha or batch["first"] != group[0]["start"]:
                raise ValueError("Unexpected block identity")
            for r in group:
                if r["split"] == "val":
                    j = r["start"] - batch["first"]
                    blocks.append(
                        torch.cat([batch[t][j : j + r["frames"]] for t in ("siglip", "dinov2")], -1)
                    )
        arrays.append(torch.cat(blocks))
    return torch.stack(arrays)


def score(episodes, estimates, kind):
    errors, near, starts = [], [], []
    step = 0
    for ep in episodes:
        target = targets(ep)
        odom = np.vstack([np.zeros(3), recover_actions(ep.body_positions, ep.quats)])
        state, yaw = None, 0.0
        for j, (move, point) in enumerate(zip(odom, target, strict=True)):
            yaw += move[2]
            obs = estimates[step]
            if kind == "carry":
                state = predicted = update_waypoint(state, move, obs)
            else:
                state, predicted, _ = bounded_waypoint(state, move, yaw, obs, kind)
            error = np.linalg.norm(predicted - point)
            errors.append(error)
            if j == 0:
                starts.append(error)
            if np.linalg.norm(point) <= NEAR:
                near.append(error)
            step += 1
    if step != len(estimates):
        raise ValueError("Unmatched episodes")
    a, b, c = (float(np.mean(x)) for x in (errors, starts, near))
    return {"average_m": a, "start_m": b, "near_m": c, "selection": 0.5 * a + 0.3 * b + 0.2 * c}


@torch.inference_mode()
def run(nav, checkpoints, cache, output, device):
    source = nav / "refs/ScaleNav"
    val = load_episodes(source, "val", instructions="diverse")
    if len(val) != 140 or len({e.scene_id for e in val}) != 32:
        raise ValueError("Expected full validation set")
    features = validation_images(nav, source).to(device)
    strings = load_dict(cache)
    lens = torch.tensor([len(e.positions) for e in val], device=device)
    ids = torch.repeat_interleave(torch.arange(len(val), device=device), lens)
    yaw = torch.tensor(
        np.concatenate([habitat_yaw(e.quats)[0] - habitat_yaw(e.quats) for e in val]),
        device=device,
        dtype=torch.float32,
    )
    if features.shape != (2, 5614, 17, 1536) or len(ids) != 5614:
        raise ValueError("Unexpected validation features")
    results = []
    for seed in range(3):
        folder = checkpoints / f"wp-{seed}"
        path = folder / "best.pt"
        ck = load_dict(path)
        sha = digest(path)
        if (
            not ck["centered"]
            or sha != json.loads((folder / "selected.json").read_bytes())["sha256"]
        ):
            raise ValueError("Unselected model")
        model = load_policy(ck).to(device)
        predictions = []
        for flip, sign in enumerate((1, -1)):
            phrases = torch.stack(
                [strings[reflect(e.instruction) if flip else e.instruction] for e in val]
            )
            text = transform_text(phrases, ck["text_fit"]).to(device)
            blocks = []
            for j in torch.arange(len(ids), device=device).split(384):
                z = model.encode(features[flip, j])[:, None]
                hint = torch.zeros(len(j), 1, 3, device=device)
                hint[:, 0, 2] = sign * yaw[j]
                xy = model.decode(z, text[ids[j]], hint, torch.zeros_like(hint))[0][:, 0]
                blocks.append(xy)
            predictions.append(torch.cat(blocks).cpu().numpy() * np.array([1, sign]))
        obs = np.mean(predictions, axis=0)
        results.append(
            {"seed": seed, "sha256": sha, "scores": {k: score(val, obs, k) for k in TRACKERS}}
        )
    avg = {k: float(np.mean([r["scores"][k]["selection"] for r in results])) for k in TRACKERS}
    best = min(avg, key=avg.get)
    print(best, avg, flush=True)
    write_json(
        output, {"by_seed": results, "validation_m": avg, "chosen": best, "cache": digest(cache)}
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nav", type=Path, default=Path("/nav"))
    p.add_argument("--checkpoints", type=Path, default=Path("assets/metric"))
    p.add_argument("--cache", type=Path, default=Path("/nav/runs/dec20/poses/validation.pt"))
    p.add_argument("--output", type=Path, default=Path("/nav/runs/dec20/tracking.json"))
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    torch.set_num_threads(4)
    run(args.nav, args.checkpoints, args.cache, args.output, args.device)
