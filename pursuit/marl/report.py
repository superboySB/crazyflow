"""Paired holdout, model drift and wall-clock analyses, all on direct simulator rollouts."""

import csv
import hashlib
import json

import jax
import jax.numpy as jnp
import numpy as np

from pursuit import evaluate, flight, learning

from . import common as c
from . import imagine, real, world

METHODS = ("mappo", "mabptt", "mappo-wm")
LABELS = ("MAPPO", "MA-BPTT", "MAPPO-WM")
SUITES = ("stress", "rotated", "grid")
SEED = 215917
N = 256


def validation(path):
    with path.open() as stream:
        return [{key: float(value) for key, value in row.items()} for row in csv.DictReader(stream)]


def cuts(args, cfg):
    """Compute two secondary comparisons without changing held-out model choices."""
    extra = json.loads((args.root / "world" / "timing.json").read_text())["team_steps"]
    result = {}
    for seed in cfg["seeds"]:
        logs = {m: validation(args.root / m / str(seed) / "validation.csv") for m in METHODS}
        seconds = min(logs[m][-1]["total_s"] for m in METHODS[:2])
        steps = min(rows[-1]["team_steps"] for rows in logs.values())
        cut = {"wall_s": seconds, "team_steps": steps}
        for name in METHODS:
            rows = logs[name]
            paid = extra if name != "mappo" else 0
            report = {}
            for constraint, allowed in (
                ("time", [x for x in rows if x["total_s"] <= seconds]),
                ("total_steps", [x for x in rows if x["team_steps"] + paid <= steps]),
                ("policy_only", rows),
            ):
                if not allowed:
                    report[constraint] = None
                    continue
                best = max(allowed, key=lambda x: x["val/score"])
                report[constraint] = {
                    "available": int(allowed[-1]["step"]),
                    "selected": int(best["step"]),
                    "score": best["val/score"],
                    "safe": best["val/safe"],
                    "last_safe": allowed[-1]["val/safe"],
                }
            cut[name] = report
        result[str(seed)] = cut
    return result


def aggregate(rows):
    metrics = {}
    for key, v in rows.items():
        if not np.all(np.isfinite(v)):
            raise FloatingPointError(f"Non-finite {key}")
        if v.dtype.kind == "b":
            metrics[key] = int(v.sum())
        else:
            metrics[key] = round(float(v.mean()), 7)
    metrics["episodes"] = int(rows["success"].size)
    metrics["first_s"] = round(metrics.pop("first") * 0.01, 6)
    return metrics


def holdout(args, cfg):
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    low, meta = learning.read(world.LOW)
    model = c.read(args.root / "world" / "best.npz")

    @jax.jit
    def evaluate_policy(net, scene):
        noise = jnp.zeros((c.H, scene.target.shape[0], 3, 3))
        smooth, ticks = real.episode(low, meta["tables"], net, scene, noise, "test")
        return dict(smooth=smooth, **flight.summary(ticks))

    @jax.jit
    def model_test(net, scene):
        noise = jnp.zeros((c.H, scene.target.shape[0], 3, 3))
        transitions = real.episode(low, meta["tables"], net, scene, noise, "world")
        data = tuple(v.reshape(c.H, -1, v.shape[-1]) for v in transitions)
        xi = real.domain(scene).reshape(-1, 6)
        x0 = imagine.initial(scene, meta["tables"])
        rew = imagine.rollout(net, model, scene, x0, noise, cfg["mabptt"]["horizon"])
        return world.diagnostics(model, (*data, xi)), rew.mean(0)

    scenes = {s: evaluate.conditions(s, SEED, N) for s in SUITES}
    scenes["nominal"] = evaluate.conditions("nominal", SEED, 4)
    runs = {}
    paired = {}
    initial = {}
    for seed in cfg["seeds"]:
        pair = []
        base = c.actor_init(seed)
        before = [jax.device_get(evaluate_policy(base, scenes[s])) for s in SUITES]
        initial[str(seed)] = aggregate(jax.tree.map(lambda *x: np.concatenate(x), *before))
        for method in METHODS:
            file = args.root / method / str(seed) / "best.npz"
            net = c.read(file)
            by_suite = {
                s: jax.device_get(evaluate_policy(net, scene)) for s, scene in scenes.items()
            }
            pooled = jax.tree.map(lambda *x: np.concatenate(x), *(by_suite[s] for s in SUITES))
            pair.append(pooled)
            model_error, estimated = jax.device_get(model_test(net, scenes["stress"]))
            measured = by_suite["stress"]["smooth"]
            with np.load(file, allow_pickle=False) as d:
                step = int(d["step"])
            scores = aggregate(pooled)
            runs[f"{method}/{seed}"] = {
                "best_step": step,
                "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
                "combined": scores,
                **{s: aggregate(v) for s, v in by_suite.items()},
                "stress_closed_loop": {
                    "imagined_smooth": float(estimated.mean()),
                    "real_smooth": float(measured.mean()),
                    "smooth_mae": float(np.abs(estimated - measured).mean()),
                },
                "stress_model_rmse": {k: float(v) for k, v in model_error.items()},
            }
            print(method, seed, step, scores, flush=True)
        p, m, wm = pair
        paired[str(seed)] = {
            "only_mabptt_safe": int((m["safe"] & ~p["safe"]).sum()),
            "only_mappo_safe": int((p["safe"] & ~m["safe"]).sum()),
            "safe_diff_pp": float(100 * (m["safe"].mean() - p["safe"].mean())),
            "ma_vs_wm_pp": float(100 * (m["safe"].mean() - wm["safe"].mean())),
            "wm_vs_real_ppo_pp": float(100 * (wm["safe"].mean() - p["safe"].mean())),
            "success_diff_pp": float(100 * (m["success"].mean() - p["success"].mean())),
            "first_diff_s": float(0.01 * (m["first"] - p["first"]).mean()),
            "reward_diff": float((m["reward"] - p["reward"]).mean()),
        }
    report = {
        "seed": SEED,
        "count_per_suite": N,
        "suites": SUITES,
        "device": jax.default_backend(),
        "tracking_sha256": hashlib.sha256(world.LOW.read_bytes()).hexdigest(),
        "world_sha256": hashlib.sha256((args.root / "world" / "best.npz").read_bytes()).hexdigest(),
        "initial_combined": initial,
        "runs": runs,
        "ma_minus_ppo": paired,
        "validation_budgets": cuts(args, cfg),
    }
    (output / "scores.json").write_text(json.dumps(report, indent=2) + "\n")


def curves(args, cfg):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(
        1, 3, figsize=(15, 4.25), width_ratios=[1, 1, 1.4], constrained_layout=True
    )
    colors = ("#BF5A2D", "#0C7681", "#7961B4")
    seeds = cfg["seeds"]
    title = ("Validation  /  equal steps", "Validation  /  elapsed", "Holdout  /  paired seeds")
    summary = json.loads((args.output / "scores.json").read_text())["runs"]
    for j, method in enumerate(METHODS):
        runs = [validation(args.root / method / str(s) / "validation.csv") for s in seeds]
        metric = np.array([[r["val/safe"] * 100 for r in rows] for rows in runs])
        for i, field in enumerate(("team_steps", "total_s")):
            xs = np.array([[r[field] for r in rows] for rows in runs]) / (1e6 if i == 0 else 1.0)
            for x, y in zip(xs, metric):
                ax[i].plot(x, y, color=colors[j], alpha=0.22, lw=0.7)
            ax[i].plot(xs.mean(0), metric.mean(0), color=colors[j], lw=1.8, label=LABELS[j])
            ax[i].set_ylim(0, 100)
        for k, s in enumerate(seeds):
            row = summary[f"{method}/{s}"]["combined"]
            y = 100 * row["safe"] / row["episodes"]
            ax[2].bar(k + (j - 1) * 0.28, y, width=0.25, color=colors[j])
            ax[2].text(k + (j - 1) * 0.28, y + 1, f"{y:.1f}", ha="center", fontsize=8, rotation=90)
    for i, a in enumerate(ax):
        a.set_title(title[i], fontweight="bold", loc="left", pad=12)
        a.spines[["top", "right", "bottom", "left"]].set_visible(False)
        a.grid(axis="y", color="#DEE5EB")
        a.set_axisbelow(True)
        a.set_ylim(0, 112 if i == 2 else 100)
    ax[0].set_ylabel("Clean captures (%)")
    ax[0].set_xlabel("Joint policy transitions (millions)")
    ax[0].legend(loc="lower right", frameon=False)
    ax[1].set_xlabel("Seconds incl. model and validation")
    ax[2].set_xticks(range(len(seeds)), [str(s) for s in seeds])
    ax[2].set_xlabel("Training seed")
    fig.savefig(args.output / "curves.png", dpi=155)
    plt.close(fig)
