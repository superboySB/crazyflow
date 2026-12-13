"""Pair seeds and scenes, preserving a scene's six shape outcomes in each resample."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.gap.followup.audit import interval
from experiments.gap.fov.audit import write

HERE = Path(__file__).resolve().parent
SHAPES = ("rectangle", "hexagon", "octagon", "trapezoid", "ellipse", "stadium")


def group(folder: Path) -> dict[str, np.ndarray]:
    """Validate an experiment archive and return success flags by shape, seed and scene.

    Fixed controls have a single seed row. This row broadcasts against every
    training seed when computing paired differences.
    """
    config = json.loads((folder / "config.json").read_text())
    n = config["eval_batches"] * 128
    frozen = "modes" in config
    arms = config.get("modes", config.get("arms"))
    seeds = config["seeds"]
    bases = ["raw", "privileged"] if frozen else ["raw"]
    data = {}
    with np.load(folder / "episodes.npz") as e:
        if frozen:
            rows = json.loads((folder / "results.json").read_text())
            results = {(r["shape"], r["model"]): r for r in rows}
        elif config.get("models") is None:
            steps = [json.loads(line) for line in (folder / "trace.jsonl").read_text().splitlines()]
            assert [r["step"] for r in steps] == list(
                range(config["chunk"], config["steps"] + 1, config["chunk"])
            )
            for r in steps:
                for s in seeds:
                    assert np.isfinite([r["means"][f"seed{s}-{a}"] for a in arms]).all()
        for arm in [*bases, *arms]:
            names = [arm] if arm in bases else [f"seed{s}-{arm}" for s in seeds]
            scores = []
            for shape in SHAPES:
                flags = []
                for name in names:
                    key = shape + "-" + name
                    y = e[key + "-ok"]
                    margins = e[key + "-margin"]
                    assert y.dtype == bool and y.shape == margins.shape == (n,)
                    assert np.all(margins[y] > 0)
                    if frozen:
                        rec = results.pop((shape, name))
                        assert rec["n"] == n and rec["success"] == y.sum()
                        np.testing.assert_allclose(
                            rec["margin_mm"],
                            np.median(margins[np.isfinite(margins)]) * 1000,
                            atol=1e-4,
                        )
                    flags.append(y)
                scores.append(np.stack(flags))
            data[arm] = np.stack(scores)
        if frozen:
            assert not results
    return data


def main() -> None:
    """Write success counts and paired differences with 95% bootstrap intervals."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--records", type=Path, default=HERE / "evidence")
    parser.add_argument("--groups", nargs="+", default=["main", "pilot", "confirm", "center", "reload"])
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    scores = []
    pairs = []
    for trial in args.groups:
        data = group(args.records / trial)
        for i, shape in enumerate((*SHAPES, "mean")):
            # Sum within a scene before resampling. This keeps all six outcomes together
            # and gives each shape equal weight in the mean.
            views = {k: (x[i].astype(int) if i < 6 else x.sum(0)) for k, x in data.items()}
            scale = 1 if i < 6 else 6
            for name, y in views.items():
                scores.append(
                    dict(
                        trial=trial,
                        shape=shape,
                        model=name,
                        n=y.size * scale,
                        success=int(y.sum()),
                        pct=y.mean() * 100 / scale,
                        per_seed=" ".join(map(str, y.sum(1).tolist())),
                    )
                )
                bases = ["raw"]
                if name in ("h", "vh"):
                    bases.append("v")
                if name in ("align", "predict", "temporal"):
                    bases.append("bptt")
                if name == "raw":
                    continue
                for base in bases:
                    delta = y - views[base]
                    lo, hi = interval(delta) / scale
                    pairs.append(
                        dict(
                            trial=trial,
                            shape=shape,
                            model=name,
                            base=base,
                            delta_pp=delta.mean() * 100 / scale,
                            lo=lo,
                            hi=hi,
                            positive_seeds=int((delta.sum(1) > 0).sum()),
                            net_by_seed=" ".join(map(str, delta.sum(1).tolist())),
                        )
                    )
    write(args.output / "scores.csv", scores)
    write(args.output / "paired.csv", pairs)


if __name__ == "__main__":
    main()
