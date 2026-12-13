"""Check per-flight data and reconstruct paired statistics using only NumPy."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from experiments.gap.followup.audit import interval

HERE = Path(__file__).resolve().parent
WIDTHS = (80, 48, 40, 32, 24)


def group(
    folder: Path,
) -> tuple[dict[str, object], dict[tuple[int, str], np.ndarray], dict[str, list[float]]]:
    """Verify episode counts and margins, then group success flags by width and mode."""
    cfg = json.loads((folder / "config.json").read_text())
    n = cfg["eval_batches"] * 128
    rows = json.loads((folder / "results.json").read_text())
    keys = {f"seed{s}-{m}" for s in cfg["seeds"] for m in cfg["modes"]} | {"raw", "old"}
    expected = {(w, k) for w in cfg["widths"] for k in keys}
    data = {}
    stats = {}
    with np.load(folder / "episodes.npz") as episodes:
        for row in rows:
            w, name = row["width"], row["model"]
            expected.remove((w, name))
            field = f"w{w}-{name}"
            y = episodes[field + "-ok"]
            assert y.shape == (n,) and y.dtype == bool and int(y.sum()) == row["success"]
            assert n == row["n"]
            np.testing.assert_allclose(
                np.median(episodes[field + "-margin"]) * 1000, row["median_mm"], atol=1e-4
            )
            data[w, name] = y
            if "probe" in row:
                prev = stats.setdefault(name, row["probe"])
                assert prev == row["probe"] and np.isfinite(prev).all()
    assert not expected
    out = {}
    for w in cfg["widths"]:
        for m in ["raw", "old", *cfg["modes"]]:
            ids = [m] if m in ("raw", "old") else [f"seed{s}-{m}" for s in cfg["seeds"]]
            out[w, m] = np.stack([data[w, k] for k in ids])
    return cfg, out, stats


def write(path: Path, rows: list[dict[str, object]]) -> None:
    """Write a CSV in first-row field order with rounded floating-point values."""
    with path.open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow(
                {
                    k: round(float(v), 8) if isinstance(v, (np.floating, float)) else v
                    for k, v in r.items()
                }
            )


def compare(
    data: dict[tuple[int, str], np.ndarray],
    w: int,
    m: str,
    r: str,
    selection: slice | np.ndarray,
    label: str,
) -> dict[str, object]:
    """Compare a model with its paired reference on the selected flights."""
    a = data[w, m][:, selection]
    b = data[w, r][:, selection]
    delta = a.astype(int) - b
    lo, hi = interval(delta)
    return dict(
        width=w,
        group=label,
        model=m,
        reference=r,
        episodes=delta.size,
        success=int(a.sum()),
        ref_pct=100 * b.mean(),
        pct=100 * a.mean(),
        delta_pp=100 * delta.mean(),
        lo=lo,
        hi=hi,
        wins=int((delta > 0).sum()),
        losses=int((delta < 0).sum()),
        positive_seeds=int((delta.sum(1) > 0).sum()),
    )


def followups(folders: Path, dest: Path) -> None:
    """Verify shared controls and summarize the additional camera and training runs."""
    checks = []
    totals = []
    probes = []
    for name in ("new", "d455"):
        cfg, data, stats = group(folders / name)
        if name == "d455":
            cfg2, extra, more = group(folders / "d455-strong")
            for key in (
                "seeds",
                "steps",
                "batch",
                "map",
                "probe",
                "eval_batches",
                "train_batches",
                "d455",
            ):
                assert cfg[key] == cfg2[key]
            for key in data.keys() & extra.keys():
                np.testing.assert_array_equal(data[key], extra[key])
            data.update(extra)
            stats.update(more)
            r = dict(np.load(folders / "d455-reference.npz"))
            early = r["w87-early"]
            summary = {
                key: int(r[f"w87-{key}"].sum())
                for key in ("early", "regain", "level", "pitch_only", "large")
            }
            write(
                dest / "d455-reference.csv",
                [
                    dict(
                        n=len(early),
                        **summary,
                        median_first_s=0.04 * np.median(r["w87-first"][early]),
                        median_abs_pitch=np.median(abs(r["w87-pitch"][early])),
                    )
                ],
            )
        for mode in sorted({k.partition("-")[2] for k in stats}):
            b, v, h = np.mean([stats[f"seed{s}-{mode}"] for s in cfg["seeds"]], axis=0)
            probes.append(dict(group=name, mode=mode, action_mse=b, visual_mse=v, hidden_mse=h))
        for (width, mode), y in data.items():
            totals.append(
                dict(
                    group=name,
                    width=width,
                    mode=mode,
                    n=y.size,
                    success=int(y.sum()),
                    pct=100 * y.mean(),
                    per_seed=" ".join(map(str, y.sum(1).tolist())),
                )
            )
        for width in cfg["widths"]:
            tests = [
                ("h", "raw"),
                ("v", "raw"),
                ("h", "v"),
                ("vh", "v"),
                ("old", "raw"),
                ("h", "b"),
                ("h", "v03"),
                ("h", "v3"),
                ("h", "v10"),
                ("h4", "v4"),
                ("vh4", "v4"),
                ("h4", "b4"),
                ("h", "v4"),
            ]
            for mode, base in tests:
                if (width, mode) in data and (width, base) in data:
                    checks.append(compare(data, width, mode, base, slice(None), name))
    for fit in ("native-fit", "native-b"):
        native = folders / fit
        settings = json.loads((native / "config.json").read_text())
        rows = json.loads((native / "results.json").read_text())
        assert len(rows) == len(settings["seeds"]) * len(settings["modes"])
        table = {r["model"]: r["probe"] for r in rows}
        for mode in settings["modes"]:
            b, v, h = np.mean([table[f"seed{s}-{mode}"] for s in settings["seeds"]], axis=0)
            probes.append(
                dict(group="native-fit", mode=mode, action_mse=b, visual_mse=v, hidden_mse=h)
            )
    write(dest / "extended-probe.csv", probes)
    write(dest / "extended-scores.csv", totals)
    write(dest / "extended-paired.csv", checks)


def main() -> None:
    """Audit the archived experiments and rebuild the per-group CSV summaries."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    ap.add_argument("--records", type=Path, default=HERE / "evidence")
    args = ap.parse_args()
    dest = args.output
    dest.mkdir(exist_ok=True, parents=True)
    folders = args.records
    pilot, screen, _ = group(folders / "first")
    assert pilot["seeds"] == [311] and len(screen) == 40
    cfg, data, stats = group(folders / "confirm")
    strong, other, more = group(folders / "strong")
    for k in ("seeds", "steps", "batch", "map", "probe", "eval_batches", "train_batches", "widths"):
        assert cfg[k] == strong[k]
    assert cfg["seeds"] == list(range(321, 327))
    for k in data.keys() & other.keys():
        np.testing.assert_array_equal(other[k], data[k])
    data.update(other)
    stats.update(more)
    metrics = []
    for m in cfg["modes"] + strong["modes"]:
        b, v, h = np.mean([stats[f"seed{s}-{m}"] for s in cfg["seeds"]], axis=0)
        metrics.append(dict(mode=m, action_mse=b, visual_mse=v, hidden_mse=h))
    write(dest / "probe.csv", metrics)
    pairs = []
    totals = []
    geometry = []
    ref = dict(np.load(folders / "reference.npz"))
    all_ids = np.ones(len(ref["first_tick"]), bool)
    for w in WIDTHS:
        for mode in ("raw", "old", *cfg["modes"], *strong["modes"]):
            y = data[w, mode]
            totals.append(
                dict(
                    width=w,
                    mode=mode,
                    n=y.size,
                    success=int(y.sum()),
                    pct=100 * y.mean(),
                    per_seed=" ".join(map(str, y.sum(1).tolist())),
                )
            )
        for mode, base in (
            ("old", "raw"),
            ("h", "raw"),
            ("v", "raw"),
            ("h", "v"),
            ("vh", "v"),
            ("h4", "v4"),
            ("vh4", "v4"),
            ("h", "v4"),
            ("h", "v03"),
            ("h", "v3"),
            ("h", "v10"),
            ("h4", "b4"),
        ):
            pairs.append(compare(data, w, mode, base, all_ids, "all"))
        early = ref[f"w{w}-early"]
        for label, ids in (("early", early), ("other", ~early)):
            if ids.sum() >= 100:
                for model, base in (("h", "v"), ("vh", "v"), ("h", "raw")):
                    pairs.append(compare(data, w, model, base, ids, label))
        fields = {
            key: int(ref[f"w{w}-{key}"].sum())
            for key in ("early", "regain", "level", "pitch_only", "large")
        }
        geometry.append(
            dict(
                width=w,
                scenes=len(early),
                **fields,
                median_first_s=0.04 * np.median(ref[f"w{w}-first"][early]) if early.any() else "",
                median_abs_pitch=np.median(abs(ref[f"w{w}-pitch"][early])) if early.any() else "",
            )
        )
    write(dest / "scores.csv", totals)
    write(dest / "paired.csv", pairs)
    write(dest / "reference.csv", geometry)
    followups(folders, dest)
    print(
        "Audited",
        sum(v.size for v in data.values()),
        "confirmations and controls,",
        sum(v.size for v in screen.values()),
        "pilot flights. Repeated baselines counted once.",
    )


if __name__ == "__main__":
    main()
