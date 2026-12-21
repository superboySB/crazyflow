"""Probe selected upper policies on the original demonstration validation split."""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.summarize_room import check, digest, read

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("base", "geometry", "rollout", "jepa", "bc")


def after_bend(ep):
    """After peak lateral excursion, before entering the near waypoint band."""
    from scripts.short_routes import BEND_M, NEAR_M

    p = ep.body_positions[:, [0, 2]].astype(float)
    direction = p[-1] - p[0]
    right = np.array([-direction[1], direction[0]]) / max(np.linalg.norm(direction), 1e-6)
    distance = np.abs((p - p[0]) @ right)
    mask = np.arange(len(p)) > distance.argmax()
    return mask & (distance.max() >= BEND_M) & (np.linalg.norm(p - p[-1], axis=1) > NEAR_M)


def probe(model, d, after, check_dynamics):
    import torch

    from scripts.train_consistent import reset_error
    from scripts.train_metric import cues

    model.eval()
    idx = d.eval_idx
    z = torch.zeros(len(d.ids), 256, device=d.device)
    errors = torch.zeros(len(d.ids), 2, device=d.device)
    for j in idx.split(512):
        z[j] = model.encode(d.x[j])
        ids = d.ids[j]
        hints = cues(d.hints[0, ids, 1], d.yaw[j, None])
        xy = model.decode(z[j, None], d.phrases[0, ids, 1], hints, d.prev[j, None])[0][:, 0]
        errors[j] = reset_error(xy, d.goal[j], d.yaw[j])
    # Since both observations refer to a fixed endpoint, displacement cancels in reset-frame errors.
    k = idx[idx >= d.starts[d.ids[idx]] + 8]
    mask = after[idx]
    episodes = torch.unique(d.ids[idx[mask]])
    query = idx[mask]
    short = episodes[d.short_validation[torch.searchsorted(d.val_ids, episodes)]]

    def episode_mean(y, ids=episodes):
        return float(torch.stack([y[d.ids[query] == ep].mean() for ep in ids]).mean())

    start = d.starts[d.ids[query]]
    first = errors[start]
    final = errors[query]
    result = {
        "frames_after_bend": len(query),
        "episodes_after_bend": len(episodes),
        "short_bends": len(short),
        "short_post_error_m": episode_mean(final.norm(dim=-1), short),
        "post_error_m": episode_mean(final.norm(dim=-1)),
        "initial_error_m": episode_mean(first.norm(dim=-1)),
        "post_change_m": episode_mean((final - first).norm(dim=-1)),
        "eight_step_change_m": float((errors[k] - errors[k - 8]).norm(dim=-1).mean()),
    }
    # Isolate correction gain from trajectory selection. Replay the two-frame, mirrored
    # visual readout without a distance/angle prior, STOP rule or access to a map.
    observations = torch.zeros_like(errors)
    for flip in (0, 1):
        side = 1 - 2 * flip
        reflected = z if not flip else torch.zeros_like(z)
        if flip:
            for j in idx.split(512):
                reflected[j] = model.encode(d.x[j + len(d.ids)])
        for j in idx.split(512):
            ids = d.ids[j]
            prev = (j - 1).maximum(d.starts[ids])
            state = 0.5 * (reflected[j] + reflected[prev])
            hints = cues(d.hints[flip, ids, 1], side * d.yaw[j, None])
            xy = model.decode(
                state[:, None], d.phrases[flip, ids, 1], hints, torch.zeros_like(d.prev[j, None])
            )[0][:, 0]
            observations[j] += xy * xy.new_tensor([0.5, 0.5 * side])
    residual = reset_error(observations, d.goal, d.yaw)
    origins = d.starts[d.val_ids]
    for tag, ids in (("all", origins), ("short", origins[d.short_validation])):
        error = observations[ids].norm(dim=-1) - d.goal[ids].norm(dim=-1)
        result[tag + "_episodes"] = len(ids)
        result[tag + "_initial_range_bias_m"] = float(error.mean())
        result[tag + "_initial_range_mae_m"] = float(error.abs().mean())
        result[tag + "_underestimate_1m"] = int((error < -1).sum())
    for gain in (0.0, 0.08, 0.30, 1.0):
        current = residual[start]
        for step in range(1, int((query - start).max()) + 1):
            active = (start + step) <= query
            observation = residual[(start + step).minimum(query)]
            current = torch.where(active[:, None], torch.lerp(current, observation, gain), current)
        result[f"copy_gain_{round(100 * gain):03d}_m"] = episode_mean(current.norm(dim=-1))
        result[f"short_gain_{round(100 * gain):03d}_m"] = episode_mean(current.norm(dim=-1), short)
    if check_dynamics:
        window = d.val_windows
        target = z[window[:, 3]]
        initial = z[window[:, 0]]
        actions = d.actions[window[:, :3]]

        def rollout(motion):
            out = []
            for state, u in zip(initial.split(512), motion.split(512), strict=True):
                x = state[:, None]
                a = model.action_encoder(u)
                for i in range(3):
                    x = model.forecast(x, a[:, i : i + 1])
                out.append(x[:, 0])
            return float((torch.cat(out) - target).square().mean())

        result.update(
            windows=len(window),
            three_step_mse=rollout(actions),
            shuffled_mse=rollout(actions.roll(len(window) // 2, 0)),
            copy_mse=float((target - initial).square().mean()),
        )
    return result


def audit(a):
    import torch

    from scale_nav.data import load_episodes
    from scale_nav.full_dataset import load_dict
    from scale_nav.metric_transition import load_policy
    from scripts.short_routes import describe
    from scripts.train_metric import prepare

    a.short_routes = a.dual = True
    d = prepare(a, device=a.device)
    eps = load_episodes(a.source)
    after = torch.as_tensor(np.concatenate([after_bend(e) for e in eps]), device=d.device)
    d.short_validation = torch.as_tensor([describe(eps[i])["keep"] for i in d.val], device=d.device)
    report = {"training": d.short, "runs": {}}
    locks = read(ROOT / "versions.lock.json")
    report["references"] = {
        name: locks[name]
        for name in (
            "vanwayplus/open_solved_jepa",
            "vanwayplus/open_solved_jepa@centered",
            "zju3dv/SADL",
        )
    }

    for method in a.methods:
        runs = report["runs"][method] = []
        for seed in range(3):
            name = f"wp-{seed}"
            folder = a.run / "upper" / method / name
            deployed = a.run / "export" / method / name
            choice = read(folder / "selected.json")
            exported = read(deployed / "selected.json")
            cfg = read(folder / "config.json")
            common = {
                k: v for k, v in cfg.items() if k not in ("recipe", "seed", "kind", "short_routes")
            }
            check(
                report.setdefault("config", common) == common, "Mismatched training budget or cache"
            )
            check(
                cfg["kind"] == ("metric_bc" if method == "bc" else "metric_jepa"), "Wrong objective"
            )
            history = [
                json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines()
            ]
            best = min(history, key=lambda r: r["val"]["selection"])
            check(
                cfg["short_routes"] == d.short and cfg["recipe"] == method and cfg["seed"] == seed,
                "Training mismatch",
            )
            check(
                cfg["features"] == d.sha
                and cfg["mirror"] == d.mirror_sha
                and cfg["siglip_text"] == digest(a.siglip_text),
                "Feature mismatch",
            )
            check(
                best["epoch"] == choice["epoch"] == exported["epoch"]
                and abs(best["val"]["selection"] - choice["val"]["selection"]) < 1e-5,
                "Selection mismatch",
            )
            check(
                digest(folder / "best.pt") == choice["sha256"] == exported["training_sha256"]
                and digest(deployed / "best.pt") == exported["sha256"],
                "Model mismatch",
            )
            checkpoint = load_dict(folder / "best.pt")
            model = load_policy(checkpoint, keep_predictor=True).to(d.device)
            with torch.inference_mode():
                detail = probe(model, d, after, method != "bc")
            print(method, seed, detail, flush=True)
            val = choice["val"].copy()
            if method == "bc":
                for key in ("next_mse", "shuffled_mse", "copy_mse"):
                    val.pop(key)
            runs.append(
                {
                    "seed": seed,
                    "epoch": choice["epoch"],
                    "trained": choice["sha256"],
                    "export": exported["sha256"],
                    "selection_m": [r["val"]["selection"] for r in history],
                    "validation": val,
                    "probe": detail,
                }
            )
    return report


def summarize(report):
    result = {}
    identities = set()
    lock = read(ROOT / "versions.lock.json")
    for name, ref in report["references"].items():
        check(lock[name] == ref, "Wrong upstream revision")
    check(
        report["training"]["train"] == 1164 and report["training"]["windows"] == 38173,
        "Training split changed",
    )
    check(report["config"]["steps"] == 1592 and report["config"]["batch"] == 192, "Budget mismatch")
    for method, records in report["runs"].items():
        check([r["seed"] for r in records] == [0, 1, 2] and method in METHODS, "Incomplete group")
        metrics = []
        for row in records:
            val = row["validation"]
            trace = row["selection_m"]
            check(
                val["episodes"] == 140 and val["frames"] == 5614 and len(trace) == 8,
                "Validation split or budget changed",
            )
            check(
                row["epoch"] == int(np.argmin(trace)) + 1
                and abs(min(trace) - val["selection"]) < 1e-5,
                "Unexpected selection",
            )
            check(
                abs(
                    val["selection"]
                    - (
                        0.5 * val["mean_error_m"]
                        + 0.3 * val["start_error_m"]
                        + 0.2 * val["near_error_m"]
                    )
                )
                < 1e-5,
                "Invalid error",
            )
            check(
                row["export"] not in identities and len(row["export"]) == 64,
                "Duplicate or invalid exported model",
            )
            identities.add(row["export"])
            detail = row["probe"]
            check(
                detail["episodes_after_bend"] == 73 and detail["frames_after_bend"] == 707,
                "Curve grouping mismatch",
            )
            check(
                detail["all_episodes"] == 140
                and detail["short_episodes"] == 66
                and detail["short_bends"] == 25,
                "Initial range groups mismatch",
            )
            if method != "bc":
                check(detail["windows"] == 5614 - 3 * 140, "Incorrect temporal windows")
            metrics.append({"selection_m": val["selection"], "drift_m": val["drift_m"], **detail})
        result[method] = {k: round(float(np.mean([m[k] for m in metrics])), 6) for k in metrics[0]}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("/nav/data/full"))
    p.add_argument("--source", type=Path, default=Path("/nav/refs/ScaleNav"))
    p.add_argument(
        "--siglip-text", type=Path, default=Path("/nav/runs/dec20/poses/train-siglip.pt")
    )
    p.add_argument("--run", type=Path, default=Path("/nav/runs/refocus/consistent"))
    p.add_argument("--methods", choices=METHODS, nargs="+", default=METHODS)
    p.add_argument("--output", type=Path)
    p.add_argument("--verify", nargs="?", type=Path, const=ROOT / "reports/consistent.json")
    p.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    a = p.parse_args()
    if a.verify:
        report = read(a.verify)
        check(
            set(report["runs"]) == set(METHODS) and report["means"] == summarize(report),
            "Incomplete or stale report",
        )
    else:
        report = audit(a)
        report["means"] = summarize(report)
        output = a.output or a.run / "consistent.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["means"], indent=2))


if __name__ == "__main__":
    main()
