"""Cross-entropy search over static CTBR feedback gains on the evaluation clock."""

import argparse
import csv
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.compat.proto.summary_pb2 import Summary
from tensorboard.summary.writer.event_file_writer import EventFileWriter

from . import evaluate, official, plant
from .cases import Case

NAMES = ("kp_xy", "kd_xy", "kp_z", "kd_z", "kv_ff", "k_tilt", "k_level", "k_yaw")
# Internal coordinates: log of positive gains, except linear velocity feed-forward.
# Search positive k_tilt-k_level, the small-angle restoring coefficient.
LOW = np.array([4.0, 1.0, 5.0, 1.5, -0.5, 3.0, 2.0, 0.2])
HIGH = np.array([120.0, 24.0, 180.0, 32.0, 1.5, 36.0, 36.0, 12.0])
SPREAD = np.array([0.45, 0.34, 0.50, 0.30, 0.3, 0.38, 0.34, 0.26])
FLOOR = np.array([0.055, 0.04, 0.055, 0.04, 0.03, 0.04, 0.04, 0.035])
VALIDATION_SEED = 221917
AUDIT_SEED = 770173
RELEASE = Path(__file__).resolve().parents[1] / "release/ctbr/best.json"


def load_gains(path=RELEASE):
    item = json.loads(Path(path).read_text())
    gains = np.asarray(item["gains"], dtype=np.float32)
    if item.get("order") != list(NAMES) or gains.shape != (8,) or not np.isfinite(gains).all():
        raise ValueError("Expected eight finite CTBR gains in canonical order")
    return jnp.asarray(gains)


def encode(gains):
    coords = np.array(gains, dtype=float, copy=True)
    coords[..., 6] = coords[..., 5] - coords[..., 6]
    coords[..., 4] = np.exp(coords[..., 4])
    return np.log(coords)


def decode(points):
    gains = np.exp(points)
    gains[..., 4] = points[..., 4]
    gains = np.clip(gains, LOW, HIGH)
    gains[..., 6] = gains[..., 5] - gains[..., 6]
    return gains.astype(np.float32)


def scenarios(seed, count, *, clean=False):
    """Independent worlds, same marginal perturbations as full-difficulty train.sample.

    evaluate.inputs ties the three initial offsets/angles to two scalars, and
    evaluate.fly holds the trajectory phase fixed. Both constraints are retained.
    """
    rng = np.random.default_rng(seed)
    worlds = []
    for i, z in enumerate(rng.uniform(-1.0, 1.0, (count, 22))):
        obs = 10 * int(z[16] > 0.62)
        send = 10 * int(z[17] > 0.65)
        vel = 10 * (1 + int(z[19] > 0)) if z[18] > 0.35 else obs
        if clean:
            obs = send = vel = 0
        group = "delayed" if obs or send or vel else "immediate"
        worlds.append(
            Case(
                f"cem-{seed}-{i}",
                group,
                hz=100,
                obs=obs,
                send=send,
                vel=vel,
                mass=1 + 0.07 * z[0],
                drag=1 + 0.27 * z[1],
                up=1 + 0.24 * z[2],
                down=1 + 0.27 * z[3],
                wind_x=0.65 * z[4],
                wind_y=0.65 * z[5],
                wind_z=0.16 * z[6],
                phase=3.14 * z[7],
                radius=1 + 0.24 * z[8],
                period=6 + 1.6 * z[9],
                offset=0.11 * z[10],
                roll=0.11 * z[13],
            )
        )
    return worlds


def penalty(data):
    """Same 100 Hz samples and failure penalty as evaluate.metrics."""
    delta = data["pos"][600:] - data["target"][600:]
    sq = np.sum(delta.astype(float) ** 2, -1)
    scores = 100 * np.sqrt(np.mean(np.where(data["valid"][600:], sq, 1.0), axis=0))
    return scores, data["completed"].astype(bool)


class Evaluator:
    def __init__(self, batch):
        self.batch = batch
        self.p, self.c = plant.load()
        # The CTBR branch of fly ignores policy state. No teacher is used.
        self.w = official.load_weights()

    def __call__(self, proposals, cases):
        n = len(proposals)
        inputs = evaluate.inputs(cases)
        results = []
        for start in range(0, n * len(cases), self.batch):
            stop = min(start + self.batch, n * len(cases))
            world = np.arange(start, stop)
            s = {k: v[world % len(cases)] for k, v in inputs.items()}
            g = jnp.asarray(proposals[world // len(cases)], dtype=jnp.float32)
            flight = evaluate.fly(self.p, self.c, s, self.w, ctbr=True, gains=g)
            score, ok = penalty(jax.device_get(flight))
            results.append(np.stack([score, ok], -1))
        scores, ok = np.concatenate(results).reshape(n, len(cases), 2).transpose(2, 0, 1)
        return scores, ok.astype(bool)


def stats(scores, ok):
    return {"penalty_cm": float(scores.mean()), "complete": float(ok.mean())}


def save(path, record):
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


def cem(seed, evaluator, validation, options):
    rng = np.random.default_rng(seed)
    center = encode(plant.CTBR_DEFAULT)
    covariance = np.diag(SPREAD**2)
    elite = options.population // 4
    for step in range(options.steps + 1):
        train = {}
        if step:
            worlds = scenarios([seed, step], options.worlds, clean=options.no_delay)
            # All candidates share exactly these worlds. Include the current center.
            noise = rng.standard_normal((options.population - 1, len(NAMES)))
            points = np.vstack([center, center + noise @ np.linalg.cholesky(covariance).T])
            candidates = decode(points)
            loss, _ = evaluator(candidates, worlds)
            means = loss.mean(1)
            best = np.argsort(means, kind="stable")[:elite]
            # Re-encode after clipping so the optimizer cannot drift out of bounds.
            winners = encode(candidates[best])
            center = 0.3 * center + 0.7 * winners.mean(0)
            covariance = (
                0.55 * covariance + 0.45 * np.cov(winners.T, ddof=0) + 0.45 * np.diag(FLOOR**2)
            )
            train = {
                "search/center_cm": float(means[0]),
                "search/best_cm": float(means.min()),
                "search/mean_cm": float(means.mean()),
                "search/spread": float(np.trace(covariance)),
            }
        gains = decode(center)
        losses, ok = evaluator(gains[None], validation)
        val = stats(losses[0], ok[0])
        yield dict(
            seed=seed, step=step, **dict(zip(NAMES, gains.tolist(), strict=True)), **val, **train
        )


def held_out(evaluator, options, winners):
    cases = scenarios(AUDIT_SEED, options.audit, clean=options.no_delay)
    gains = np.array([plant.CTBR_DEFAULT] + [[r[k] for k in NAMES] for r in winners])
    labels = ["default"] + [str(r["seed"]) for r in winners]
    scores, passed = evaluator(gains, cases)
    with (options.out / "audit.csv").open("w") as fp:
        writer = None
        for label, penalties, outcomes in zip(labels, scores, passed, strict=True):
            for case, score, ok in zip(cases, penalties, outcomes, strict=True):
                row = dict(model=label, **asdict(case), penalty_cm=score, complete=int(ok))
                if writer is None:
                    writer = csv.DictWriter(fp, fieldnames=row.keys(), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
            print("audit", label, stats(penalties, outcomes), flush=True)


def run(options):
    if min(options.steps, options.batch, options.worlds, options.validation, options.audit) < 1:
        raise ValueError("Counts must be positive")
    if options.population < 8 or len(set(options.seeds)) != len(options.seeds):
        raise ValueError("Need at least 8 candidates and distinct seeds")
    out = options.out
    out.mkdir(exist_ok=False, parents=True)
    start = time.monotonic()
    evaluator = Evaluator(options.batch)
    config = {k: v for k, v in vars(options).items() if k != "out"}
    config.update(
        validation_seed=VALIDATION_SEED,
        audit_seed=AUDIT_SEED,
        jax=jax.__version__,
        numpy=np.__version__,
        device=str(jax.devices()[0]),
        physics=evaluate.PHYSICS,
        frames=evaluate.FRAMES,
    )
    save(out / "config.json", config)
    validation = scenarios(VALIDATION_SEED, options.validation, clean=options.no_delay)
    winners = []
    with (out / "curve.csv").open("w") as fp:
        fields = [
            "seed",
            "step",
            *NAMES,
            "penalty_cm",
            "complete",
            "search/center_cm",
            "search/best_cm",
            "search/mean_cm",
            "search/spread",
            "seconds",
        ]
        writer = csv.DictWriter(fp, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for seed in options.seeds:
            tb = EventFileWriter(str(out / "tensorboard" / str(seed)))
            best = None
            try:
                for row in cem(seed, evaluator, validation, options):
                    row["seconds"] = round(time.monotonic() - start, 3)
                    writer.writerow(row)
                    fp.flush()
                    if best is None or row["penalty_cm"] < best["penalty_cm"]:
                        best = row
                    tags = {
                        "valid/penalty_cm": row["penalty_cm"],
                        "valid/complete": row["complete"],
                        "valid/best_cm": best["penalty_cm"],
                        "elapsed_s": row["seconds"],
                    }
                    tags.update({f"gains/{k}": row[k] for k in NAMES})
                    tags.update({k: v for k, v in row.items() if k.startswith("search/")})
                    summary = Summary(
                        value=[Summary.Value(tag=k, simple_value=v) for k, v in tags.items()]
                    )
                    tb.add_event(Event(wall_time=time.time(), step=row["step"], summary=summary))
                    tb.flush()
                    print(seed, row["step"], row["seconds"], stats_string(row), flush=True)
            finally:
                tb.close()
            winners.append(best)
    best = min(winners, key=lambda r: r["penalty_cm"])
    save(
        out / "best.json",
        dict(
            order=NAMES,
            gains=[best[k] for k in NAMES],
            **{k: best[k] for k in ("seed", "step", "penalty_cm", "complete")},
        ),
    )
    held_out(evaluator, options, winners)
    print("elapsed (including audit)", round(time.monotonic() - start, 3), flush=True)


def stats_string(row):
    return f"validation {row['penalty_cm']:.3f} cm / {row['complete']:.2%} complete"


ABLATION_SEED = 923715


def variants(tuned, instant):
    """All subsets of gain families; every variant is fixed for the whole flight."""
    families = {"P": (0, 2), "V": (1, 3, 4), "A": (5, 6, 7)}
    gains = {}
    for name in ("Default", "P", "V", "A", "PV", "PA", "VA", "PVA"):
        g = np.array(plant.CTBR_DEFAULT, np.float32)
        for key, indices in families.items():
            if name != "Default" and key in name:
                g[list(indices)] = tuned[list(indices)]
        gains[name] = g
    gains["PVA w/o ff"] = gains["PVA"].copy()
    gains["PVA w/o ff"][4] = 0.0
    gains["Instant"] = np.asarray(instant)
    return gains


def paired_summary(label, name, scores, complete, baseline):
    """Percentile CI for the paired mean cost change at fixed gains."""
    delta = scores - baseline
    rng = np.random.default_rng(1007)
    draws = rng.integers(0, len(delta), (4000, len(delta)))
    lo, hi = np.quantile(delta[draws].mean(1), [0.025, 0.975])
    return dict(
        condition=label,
        model=name,
        flights=len(scores),
        complete=int(complete.sum()),
        penalty_cm=scores.mean(),
        delta_cm=delta.mean(),
        lower_cm=lo,
        upper_cm=hi,
    )


def write_rows(path, rows):
    with path.open("w") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def transfer_worlds(label, count):
    cases = scenarios(ABLATION_SEED, count, clean=label == "No delay")
    if label in ("Mixed", "No delay"):
        return cases
    if label not in ("Long delay", "Long + motors"):
        raise ValueError("Unknown transfer condition")
    # Match marginals of train.late_sample at full difficulty. Keep the same
    # initial poses, routes and winds. Separate delay from rotor perturbations.
    draws = np.random.default_rng(923716).uniform(size=(count, 6))
    result = []
    for case, z in zip(cases, draws, strict=True):
        obs = 10 * (int(z[0] > 0.42) + int(z[0] > 0.73))
        send = 10 * (int(z[1] > 0.45) + int(z[1] > 0.75))
        vel = obs if z[2] < 0.5 else 10 * int(z[3] * 4.99)
        scale = 0.32 if label == "Long + motors" else 0.0
        result.append(
            replace(
                case,
                group=label,
                obs=obs,
                send=send,
                vel=vel,
                up=case.up + scale * (z[4] - 0.7),
                down=case.down + scale * (z[5] - 0.7),
            )
        )
    return result


def plot_delays(rows, path):
    import matplotlib.pyplot as plt

    ink = "#162f43"
    fig, axes = plt.subplots(2, 3, figsize=(13.8, 8.5), dpi=140)
    fig.subplots_adjust(hspace=0.38, wspace=0.23, top=0.83, left=0.08, right=0.89, bottom=0.08)
    fig.text(
        0.06, 0.94, "CTBR   /   longer delays at fixed gains", fontsize=21, weight="bold", color=ink
    )
    fig.text(
        0.06,
        0.89,
        "Cells show completed flights / total and cost in cm. "
        "Velocity delay varies independently on half the flights.",
        fontsize=11,
        color=ink,
    )
    for i, condition in enumerate(("Long delay", "Long + motors")):
        for j, model in enumerate(("Default", "PVA", "Instant")):
            ax = axes[i, j]
            completion = np.full((3, 3), np.nan)
            for a in range(3):
                for b in range(3):
                    group = [
                        r
                        for r in rows
                        if r["condition"] == condition
                        and r["obs"] == 10 * a
                        and r["send"] == 10 * b
                    ]
                    if not group:
                        continue
                    count = sum(r[f"{model}_complete"] for r in group)
                    cost = np.mean([r[f"{model}_cm"] for r in group])
                    completion[a, b] = 100 * count / len(group)
                    text = f"{count}/{len(group)}\n{cost:.1f} cm"
                    ax.text(
                        b,
                        a,
                        text,
                        ha="center",
                        va="center",
                        fontsize=10,
                        color="#111f2f" if completion[a, b] >= 58 else "white",
                    )
            image = ax.imshow(completion, cmap="viridis", vmin=0, vmax=100, aspect="auto")
            ax.set_title(
                f"{condition}   /   {model}", fontsize=12, color=ink, weight="bold", pad=10
            )
            ax.set_xticks(range(3), [0, 10, 20])
            ax.set_yticks(range(3), [0, 10, 20])
            ax.set_xlabel("Command delay (ms)", color=ink)
            if j == 0:
                ax.set_ylabel("Pose & rate delay (ms)", color=ink)
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, labelcolor=ink, pad=6)
    fig.colorbar(image, cax=fig.add_axes((0.92, 0.19, 0.013, 0.56)), label="Completed (%)")
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def ablate(options):
    out = options.out
    out.mkdir(exist_ok=False, parents=True)
    mixed, clean = options.ablation
    for root, expected in ((mixed, False), (clean, True)):
        if json.loads((root / "config.json").read_text())["no_delay"] != expected:
            raise ValueError("Give the mixed and then the no-delay CEM directory")
    gains = variants(
        np.asarray(load_gains(mixed / "best.json")), np.asarray(load_gains(clean / "best.json"))
    )
    evaluator = Evaluator(options.batch)
    paired, summary = [], []
    for label in ("Mixed", "No delay", "Long delay", "Long + motors"):
        cases = transfer_worlds(label, options.audit)
        scores, passed = evaluator(np.stack(list(gains.values())), cases)
        for i, name in enumerate(gains):
            summary.append(paired_summary(label, name, scores[i], passed[i], scores[0]))
        for j, case in enumerate(cases):
            row = dict(
                condition=label,
                case=case.name,
                obs=case.obs,
                vel=case.vel,
                send=case.send,
                up=case.up,
                down=case.down,
            )
            for i, name in enumerate(gains):
                row[f"{name}_cm"] = scores[i, j]
                row[f"{name}_complete"] = int(passed[i, j])
            paired.append(row)
    write_rows(out / "paired.csv", paired)
    write_rows(out / "summary.csv", summary)
    plot(options.ablation, summary, out / "curves.png")
    plot_delays(paired, out / "delays.png")


def plot(roots, summary, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    colors = ["#09635a", "#9f421e", "#38578f"]
    ink, grid = "#162f43", "#dfE6EC"
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.6), dpi=145)
    fig.subplots_adjust(hspace=0.5, wspace=0.25, top=0.84, left=0.10, right=0.97, bottom=0.085)
    fig.text(0.055, 0.94, "CTBR   /   feedback gain search", fontsize=23, weight="bold", color=ink)
    fig.text(
        0.055,
        0.90,
        "100 Hz reference feedback     •     500 Hz rate loop     •     "
        "2 kHz dynamics     •     lower tracking cost is better",
        fontsize=12,
        color="#425d6f",
    )

    for ax in axes.flat:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelcolor=ink, pad=7, labelsize=10)
        ax.set_axisbelow(True)
    for ax, root, label in zip(axes[0], roots, ("A    Mixed delays", "B    No delay"), strict=True):
        with (root / "curve.csv").open() as fp:
            records = list(csv.DictReader(fp))
        winner = min(records, key=lambda r: float(r["penalty_cm"]))
        for i, seed in enumerate(dict.fromkeys(r["seed"] for r in records)):
            rows = [r for r in records if r["seed"] == seed]
            x = [int(r["step"]) for r in rows]
            y = [float(r["penalty_cm"]) for r in rows]
            ax.plot(x, y, color=colors[i % len(colors)], lw=1.7, label=seed)
        ax.grid(axis="y", color=grid)
        ax.set_title(label, loc="left", color=ink, weight="bold", fontsize=14, pad=14)
        ax.scatter(
            int(winner["step"]),
            float(winner["penalty_cm"]),
            marker="*",
            s=200,
            color=ink,
            edgecolors="white",
            zorder=6,
            label="selected",
        )
        ax.set_xlabel("Generation", color=ink)
        ax.set_ylabel("Validation cost (cm)", color=ink)
        ax.set_ylim(0, 1.21 * max(float(r["penalty_cm"]) for r in records))
        ax.set_xlim(-0.025 * x[-1], 1.025 * x[-1])
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.legend(loc="upper right", ncol=2, frameon=False, fontsize=9)

    for ax, label, title, color in zip(
        axes[1],
        ("Mixed", "No delay"),
        ("C    Mixed delays", "D    No delay"),
        ("#176d69", "#436497"),
        strict=True,
    ):
        rows = [r for r in summary if r["condition"] == label]
        ax.set_title(
            f"{title}   /   {rows[0]['flights']} paired flights",
            loc="left",
            color=ink,
            weight="bold",
            fontsize=14,
            pad=14,
        )
        y = np.arange(len(rows))
        values = [r["penalty_cm"] for r in rows]
        shades = [color if r["model"] in ("PVA", "Instant") else "#a6bdcc" for r in rows]
        ax.barh(y, values, height=0.67, color=shades)
        ax.set_yticks(y, [r["model"] for r in rows])
        ax.invert_yaxis()
        ax.set_xlim(0, max(values) * 1.2)
        ax.set_xlabel("Held-out cost (cm)", color=ink)
        ax.grid(axis="x", color=grid)
        for j, value in enumerate(values):
            ax.text(
                value + 0.018 * max(values), j, f"{value:.2f}", color=ink, va="center", fontsize=9
            )
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--ablation",
        type=Path,
        nargs=2,
        metavar=("MIXED", "INSTANT"),
        help="Analyze two frozen CEM runs on paired unseen flights",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[179401, 179402, 179403])
    parser.add_argument("--steps", type=int, default=48)
    parser.add_argument("--population", type=int, default=24)
    parser.add_argument("--worlds", type=int, default=32)
    parser.add_argument("--validation", type=int, default=256)
    parser.add_argument("--audit", type=int, default=512)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--no-delay", action="store_true")
    options = parser.parse_args()
    if options.ablation:
        options.out = options.out or Path("outputs/ablation")
        ablate(options)
    else:
        options.out = options.out or Path("outputs/ctbr")
        run(options)


if __name__ == "__main__":
    main()
