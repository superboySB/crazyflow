"""Recompute outcome tables, paired differences, training curves and feature diagnostics."""

import argparse
import csv
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from matplotlib import pyplot as plt

from . import data, model, world
from .suite import CASES, ROOT

COLORS = ("#087f81", "#3472ad", "#b55b28")
LABEL = dict(
    full="RGB",
    splat="3DGS",
    baseline="Single",
    single="Single + FA",
    temporal="Pair + FA",
    depth="Depth",
    slow="2 m/s",
    fast="4 m/s",
    before="Before III",
)


def write(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read(paths):
    rows = []
    seen = set()
    for path in paths:
        with path.open() as stream:
            for row in csv.DictReader(stream):
                key = row["tag"], row["scene"], int(row["seed"])
                if key in seen or row["result"] not in ("success", "timeout", "collision"):
                    raise ValueError(f"Duplicate episode or unknown outcome: {key}")
                seen.add(key)
                rows.append(row)
    if not rows:
        raise ValueError("No episode records")
    return rows


def obstructed(scene, seed):
    """Analytic minimum gap to a horizontal centreline segment, including end caps."""
    a, p, q = world.scene(scene, seed)
    delta = abs(a[:, :3] - np.clip(a[:, :3], p, q)) - a[:, 3:6]
    return bool(np.linalg.norm(np.maximum(delta, 0), axis=-1).min() <= world.RADIUS)


def summary(rows):
    blocked = {(r["scene"], r["seed"]) for r in rows}
    blocked = {k for k in blocked if obstructed(k[0], int(k[1]))}
    outcomes = {}
    table = []
    for tag in dict.fromkeys(r["tag"] for r in rows):
        trials = [r for r in rows if r["tag"] == tag]
        outcomes[tag] = {(r["scene"], r["seed"]): r["result"] == "success" for r in trials}
        for scene in (*world.SCENES, "all"):
            group = [r for r in trials if r["scene"] == scene or scene == "all"]
            if not group:
                continue

            def mean(field):
                return round(float(np.mean([float(r[field]) for r in group])), 5)

            n = len(group)
            counts = {
                k: sum(r["result"] == k for r in group) for k in ("success", "collision", "timeout")
            }
            obstruct = [r for r in group if (r["scene"], r["seed"]) in blocked]
            table.append(
                dict(
                    tag=tag,
                    scene=scene,
                    episodes=n,
                    **counts,
                    percent=round(100 * counts["success"] / n, 2),
                    speed_mps=mean("speed_mps"),
                    clearance_m=mean("clearance_m"),
                    tracking_m=mean("tracking_m"),
                    blocked=len(obstruct),
                    blocked_success=sum(r["result"] == "success" for r in obstruct),
                )
            )
    paired = []
    if "full" in outcomes:
        ref = outcomes["full"]
        for tag, other in outcomes.items():
            if tag == "full":
                continue
            if other.keys() != ref.keys():
                raise ValueError("Paired comparisons require matching scene/seed keys")
            paired.append(
                dict(
                    other=tag,
                    both=sum(ref[k] and other[k] for k in ref),
                    full_only=sum(ref[k] and not other[k] for k in ref),
                    other_only=sum(other[k] and not ref[k] for k in ref),
                    neither=sum(not other[k] and not ref[k] for k in ref),
                )
            )
    return table, paired


def plot(table, root, out):
    plt.rcParams.update(
        {
            "text.color": "#172e46",
            "axes.labelcolor": "#172e46",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10,
        }
    )
    tags = [row["tag"] for row in table if row["scene"] == "all"]
    fig, (axis, bars) = plt.subplots(
        1, 2, figsize=(12, 5.3), width_ratios=(2.3, 1.35), layout="constrained"
    )
    scores = {(r["tag"], r["scene"]): r for r in table}
    cells = [[scores[t, s]["percent"] for s in world.SCENES] for t in tags]
    axis.imshow(cells, aspect="auto", cmap="GnBu", vmin=60, vmax=102)
    for i, t in enumerate(tags):
        for j, s in enumerate(world.SCENES):
            r = scores[t, s]
            axis.text(
                j,
                i,
                str(r["success"]) + " / " + str(r["episodes"]),
                ha="center",
                va="center",
                color="white" if cells[i][j] >= 89 else "#0e2732",
            )
    axis.set_yticks(range(len(tags)), [LABEL[t] for t in tags])
    axis.set_xticks(range(len(world.SCENES)), [s.title() for s in world.SCENES])
    axis.set_title("Arrivals by scene", loc="left", pad=15, fontweight="bold")
    bars.set_title("Failed flights", loc="left", pad=15, fontweight="bold")
    y = np.arange(len(tags))
    failures = np.array([scores[t, "all"]["timeout"] for t in tags])
    contacts = np.array([scores[t, "all"]["collision"] for t in tags])
    bars.barh(y, failures, label="Timeout", color="#94afc2")
    bars.barh(y, contacts, left=failures, label="Contact", color="#c74936")
    bars.set_yticks([])
    bars.set_ylim(len(tags) - 0.5, -0.5)
    bars.legend(loc="lower right", frameon=False)
    fig.savefig(out / "outcomes.png", dpi=155)
    plt.close(fig)
    records = [
        json.loads(line) for line in (root / "model/training.jsonl").read_text().splitlines()
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2), layout="constrained")
    for i, (stage, field, title) in enumerate(
        (
            ("expert", "loss", "I   Depth planning loss"),
            ("transfer", "mae_m", "II   Auxiliary depth MAE (m)"),
            ("adapt", "loss", "III   RGB planning loss"),
        )
    ):
        rows = [r for r in records if r["stage"] == stage and r["step"] > 1]
        axes[i].plot(
            [r["step"] / 1000 for r in rows], [r[field] for r in rows], color=COLORS[i], linewidth=2
        )
        axes[i].set(title=title, xlabel="Updates (thousands)")
        axes[i].grid(alpha=0.2)
    fig.savefig(out / "training.png", dpi=155)
    plt.close(fig)


def separability(a, b):
    """Balanced class 1-nearest-neighbour agreement, excluding self."""
    x = np.concatenate((a, b)).astype(np.float64)
    x = x.reshape(len(x), -1)
    x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
    sim = x @ x.T
    np.fill_diagonal(sim, -np.inf)
    return float(np.mean((sim.argmax(-1) >= len(a)) == (np.arange(len(x)) >= len(a))))


def features(root, seed=937):
    """Evaluate sensitivity on new paired poses with the same distribution as training."""
    teacher = model.load(root / "model/expert.npz")["depth"]

    @jax.jit
    def make(key):
        batch = data.sample(key, 64)
        x, pose = batch["images"], batch["pose"]
        noise = 0.045 * jax.random.normal(jax.random.fold_in(key, 1), x.shape)
        changed = ((x - 0.5) * 1.18 + 0.5) * jnp.array([0.71, 0.92, 1.07]) + noise
        return x, jnp.clip(changed, 0, 1), pose, batch["depth"]

    batches = [make(jax.random.fold_in(jax.random.key(seed), i)) for i in range(8)]
    get_depth = jax.jit(model.teacher)
    get_rgb = jax.jit(model.student)
    ref = np.concatenate([get_depth(teacher, z[-1]) for z in batches])
    rows = []
    for tag in ("baseline", "single", "temporal", "full"):
        file, mode, _, _ = CASES[tag]
        net = model.load(root / file)["rgb"]
        features = []
        for x, y, pose, _ in batches:
            if mode == "single":
                x, y = [jnp.repeat(z[:, 1:], 2, axis=1) for z in (x, y)]
                pose = jnp.zeros_like(pose).at[:, 3].set(1)
            features.append([np.asarray(get_rgb(net, z, pose)) for z in (x, y)])
        clean, changed = np.concatenate(features, axis=1)
        rows.append(
            dict(
                tag=tag,
                n=len(ref),
                seed=seed,
                depth_gsi=separability(ref, clean),
                perturbation_gsi=separability(clean, changed),
                depth_cos=float(np.mean(ref * clean)),
                perturbation_cos=float(np.mean(clean * changed)),
            )
        )
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("episodes", type=Path, nargs="+")
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--features", action="store_true")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = read(args.episodes)
    table, paired = summary(rows)
    write(args.out / "summary.csv", table)
    if paired:
        write(args.out / "paired.csv", paired)
    if args.features:
        write(args.out / "features.csv", features(args.root))
    plot(table, args.root, args.out)
    for row in table:
        if row["scene"] == "all":
            print(row)


if __name__ == "__main__":
    main()
