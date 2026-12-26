"""Validate paired flights, recompute all denominators and bootstrap by scene family."""

import argparse
import csv
from pathlib import Path

import numpy as np

from . import analyze, routes


def load(path, split="test"):
    """A partial policy panel, reordered pairs or a changed layout is not comparable."""
    expected = routes.routes(split)
    panels = {}
    with path.open() as f:
        for row in csv.DictReader(f):
            panels.setdefault(row["policy"], []).append(row)
    if not panels:
        raise ValueError("Empty results")
    for name, rows in panels.items():
        for r, t in zip(expected, rows, strict=True):
            key = t["family"], int(t["seed"]), t["layout"], int(t["blocked"]), t["distance"]
            if key != (
                r.family,
                r.seed,
                r.fingerprint,
                int(r.blocked),
                "short" if r.short else "long",
            ):
                raise ValueError(f"Route mismatch in {name}: {key}")
            n = int(t["ticks"])
            result = t["result"]
            length = float(t["length_m"])
            direct = np.linalg.norm(r.goal.astype(float) - r.start)
            eff = (
                min(1, (direct - routes.TOLERANCE) / max(length, 1e-9))
                if result == "success"
                else 0
            )
            if not (
                0 < n <= 150 * r.seconds
                and abs(n / 150 - float(t["seconds"])) <= 1e-6
                and abs(float(t["direct_m"]) - direct) < 1e-6
                and length > 0
                and abs(eff - float(t["efficiency"])) < 1e-6
                and result in ("collision", "success", "timeout")
                and (result == "collision") == (float(t["clearance_m"]) <= 0)
                and (
                    result == "collision"
                    or (result == "success") == (float(t["closest_m"]) <= routes.TOLERANCE)
                )
                and (result != "timeout" or n == 150 * r.seconds)
            ):
                raise ValueError(f"Inconsistent outcome in {name}: {key}")
    return panels


def summarize(panels):
    rows = []
    for name, trials in panels.items():
        groups = {"all": trials, "blocked": [], "clear": [], "short": [], "long": []}
        for t in trials:
            groups["blocked" if int(t["blocked"]) else "clear"].append(t)
            groups[t["distance"]].append(t)
            groups.setdefault(t["family"], []).append(t)
        for group, items in groups.items():
            if not items:
                continue
            ok = [t for t in items if t["result"] == "success"]
            collisions = sum(t["result"] == "collision" for t in items)
            n = len(items)

            def mean(data, field):
                return round(np.mean([float(t[field]) for t in data]), 7) if data else ""

            rows.append(
                dict(
                    policy=name,
                    group=group,
                    flights=n,
                    success=len(ok),
                    collision=collisions,
                    timeout=n - len(ok) - collisions,
                    success_pct=round(100 * len(ok) / n, 4),
                    collision_pct=round(100 * collisions / n, 4),
                    weighted_eff=mean(items, "efficiency"),
                    success_eff=mean(ok, "efficiency"),
                    success_length_m=mean(ok, "length_m"),
                    success_seconds=mean(ok, "seconds"),
                    mean_clearance_m=mean(items, "clearance_m"),
                )
            )
    return rows


def metrics(rows):
    return np.array(
        [
            (r["result"] == "success", r["result"] == "collision", float(r["efficiency"]))
            for r in rows
        ],
        dtype=float,
    )


def paired(panels):
    """95% percentile intervals. Pair methods first, then resample families within distance."""
    out = []
    count = len(next(iter(panels.values()))) // routes.COUNT
    rng = np.random.default_rng(7849)
    half = count // 2
    families = rng.integers(half, size=(10000, count))
    families[:, half:] += half
    pairs = [("robust", name) for name in panels if name != "robust"]
    pairs += [("robust_" + name, name) for name in ("shade", "matte", "splat")]
    pairs += [("robust15", "ppo"), ("robust15", "yopo5_15"), ("jepa", "bc")]
    pairs += [("material", name) for name in panels if not name.startswith("material")]
    pairs += [("material_matte", "robust_matte")]
    pairs += [("material_" + name, "robust_" + name) for name in ("shade", "splat")]
    for left, right in pairs:
        if left not in panels or right not in panels:
            continue
        for scope in ("all", "blocked"):
            a, b = metrics(panels[left]), metrics(panels[right])
            if scope == "blocked":
                mask = np.array([bool(int(t["blocked"])) for t in panels[left]])
                a, b = a[mask], b[mask]
            common = (a[:, 0] == 1) & (b[:, 0] == 1)
            delta = 100 * (a - b)
            by_family = delta.reshape(count, -1, 3).mean(1)
            intervals = np.percentile(by_family[families].mean(1), [2.5, 97.5], axis=0)
            result = dict(
                left=left,
                right=right,
                group=scope,
                flights=len(delta),
                only_left=int((delta[:, 0] > 0).sum()),
                only_right=int((delta[:, 0] < 0).sum()),
                both=int(common.sum()),
                common_eff_pp=round(delta[common, 2].mean(), 4) if common.any() else "",
            )
            for k, field in enumerate(("success", "collision", "weighted_eff")):
                result[field + "_pp"] = round(delta[:, k].mean(), 4)
                result[field + "_lo"], result[field + "_hi"] = intervals[:, k].round(4)
            out.append(result)
    return out


def plot(summary, path):
    from matplotlib import pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    names = {
        "robust": "RGB · retrained",
        "rgb": "RGB · original",
        "ppo": "CrazyRL ToF",
        "scale": "ScaleNav ToF",
        "jepa": "ToF · JEPA",
        "bc": "ToF · BC",
        "yopo5": "Depth YOPO · 5 m",
        "epoch50_5": "Depth epoch 50 · 5 m",
        "teacher": "RGB depth teacher",
        "robust_shade": "RGB · shadows",
        "robust_matte": "RGB · matte",
        "robust_splat": "RGB · 3DGS",
    }
    table = {(r["policy"], r["group"]): r for r in summary}
    labels = [k for k in names if (k, "all") in table]
    if not labels:
        return
    scenes = routes.SHORT + routes.LONG
    values = np.array([[table[k, s]["success"] for s in scenes] for k in labels])
    fig, ax = plt.subplots(figsize=(13.6, 0.48 * len(labels) + 2.35), facecolor="#f7f9fb")
    fig.subplots_adjust(
        left=0.19, right=0.88, top=1 - 1.5 / fig.get_figheight(), bottom=0.6 / fig.get_figheight()
    )
    palette = LinearSegmentedColormap.from_list(
        "arrivals", ["#efae90", "#fff2d2", "#c5e6de", "#096760"]
    )
    ax.imshow(values, vmin=0, vmax=routes.COUNT, cmap=palette, aspect="auto")
    for i, k in enumerate(labels):
        for j, s in enumerate(scenes):
            r = table[k, s]
            text = str(r["success"]) + (f" / {r['collision']}" if r["collision"] else "")
            ax.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                fontsize=10,
                weight="bold",
                color="white" if r["success"] >= 29 else "#192d38",
            )
        overall = table[k, "all"]
        ax.text(
            11.85,
            i,
            f"{overall['success']} / {overall['collision']}",
            va="center",
            weight="bold",
            color="#183046",
        )
    ax.set_yticks(range(len(labels)), [names[k] for k in labels])
    ax.set_xticks(range(12), [s.title() for s in scenes])
    ax.tick_params(axis="both", length=0, pad=9, colors="#183046", labelsize=10)
    ax.xaxis.tick_top()
    ax.set_xticks(np.arange(-0.5, 12), minor=True)
    ax.set_yticks(np.arange(-0.5, len(labels)), minor=True)
    ax.grid(which="minor", color="#f7f9fb", lw=2.5)
    ax.tick_params(which="minor", length=0)
    ax.axvline(5.5, color="#f7f9fb", lw=7)
    ax.spines[:].set_visible(False)
    fig.text(
        0.019, 0.944, "Same map, different sensors", fontsize=18, weight="bold", color="#183046"
    )
    fig.text(
        0.44,
        0.946,
        "Arrivals / collisions    ·    32 routes per family    ·    zero contacts omitted",
        fontsize=12,
        color="#335567",
    )
    for x, title in [(0.19, "01    SHORT RANGE"), (0.54, "02    LONG RANGE"), (0.9, "ALL 384")]:
        fig.text(
            x, 1 - 0.97 / fig.get_figheight(), title, fontsize=11, weight="bold", color="#096760"
        )
    fig.text(
        0.19,
        0.03,
        "Each family contains 16 clear and 16 obstructed routes. Remaining flights timed out.",
        fontsize=10,
        color="#335567",
    )
    fig.savefig(path, dpi=145)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--split", default="test", choices=routes.PARTITIONS)
    args = p.parse_args()
    panels = load(args.csv, args.split)
    summary = summarize(panels)
    args.out.mkdir(parents=True, exist_ok=True)
    analyze.write(args.out / "summary.csv", summary)
    pairs = paired(panels)
    if pairs:
        analyze.write(args.out / "paired.csv", pairs)
    if args.split == "test":
        plot(summary, args.out / "scenes.png")
    for row in summary:
        if row["group"] == "all":
            print(row)


if __name__ == "__main__":
    main()
