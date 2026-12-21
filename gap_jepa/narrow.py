"""Train and audit a second matched experiment, on thinner openings."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from . import narrow_data, pulse_data, pulse_report, report
from . import pulse as p

WORK = Path("outputs/narrow24")
ROOT = Path("flight/results/narrow24")
SPLITS = {"test": narrow_data.SIMULATION, "wide": 5403}
RECIPES = ("bc", "jepa")
METHODS = (*RECIPES, "bank", "field", "mixed-bc", "wm-cem")
PAIRS = [
    ("jepa", "bc"),
    ("jepa", "bank"),
    ("bc", "bank"),
    ("jepa", "field"),
    ("jepa", "mixed-bc"),
    ("jepa", "wm-cem"),
]
HASH = "30018073722d0f7c4b75b89481477a27529ab51b47c72dd2fa526e9da0be5f8b"


def path(name: str, s: int, *, release: bool = False) -> Path:
    """Both refinements start from the *same* previous closed-loop BC."""
    if name not in RECIPES:
        return p.source(name, s, release=True)
    return (ROOT if release else WORK / name) / f"{name}-{s}.npz"


def data(split: str) -> Path:
    """The first test set is now a known regression benchmark."""
    if split == "wide":
        return p.plans("test")
    return WORK / f"{split}.npz"


def prepare() -> None:
    """Generate these splits without opening any trained actor."""
    WORK.mkdir(parents=True, exist_ok=True)
    for split, n, seed in (("train", 24576, 502812), ("pilot", 2048, 730561)):
        np.savez(data(split), **pulse_data.plans(n, seed, narrow=True))
    np.savez(data("test"), **narrow_data.plans())


def training(name: str, seeds: list[int]) -> None:
    """Use identical optimizer, initial policy, seeds, batch size and rollout cost."""
    for s in seeds:
        cmd = [
            sys.executable,
            "-u",
            "-m",
            "gap_jepa.train",
            "--init",
            str(path("bank", s)),
            "--out",
            str(WORK / name),
            "--name",
            f"{name}-{s}",
            "--seed",
            str(s),
            "--train",
            str(data("train")),
            "--pilot",
            str(data("pilot")),
            "--mix",
            ".07",
            "--steps",
            "550",
            "--interval",
            "110",
            "--batch",
            "96",
            "--straight",
            "--body",
            "--bank",
            "--aux",
            "0" if name == "bc" else ".035",
            "--lr",
            ".00013",
            "--reserve",
            ".017",
            "--domain",
            "1",
            "--exposure",
            ".16",
            "--randomize",
            "--spatial",
        ]
        if name == "jepa":
            cmd.extend(["--intercept", "1.0"])
        subprocess.run(cmd, check=True)


def archives() -> dict:
    """Match independent initial states and verify the committed blind geometry."""
    if report.digest(data("test")) != HASH:
        raise ValueError("Unexpected geometry")
    with np.load(data("test")) as d:
        pool = p.starts(d)
        if len(pool) != p.N or int(d["shape_seed"]) != narrow_data.SEED:
            raise ValueError("Duplicate or incorrect starts")
        np.testing.assert_array_equal(np.bincount(d["family"] - 27), [512] * 4)
    paths = {k: data(k) for k in ("train", "pilot", *SPLITS)}
    paths.update({"prior_" + k: p.plans(k) for k in ("train", "pilot", "previous", "convex")})
    paths["flights"] = Path("trajectory/data/flights.npz")
    paths["demos"] = Path("trajectory/data/pilot.npz")
    root = Path("outputs/osjg")
    old = [root / f"{k}.npz" for k in ("stress", "blind", "sealed", "sealed2")]
    old.extend(
        root / d / f"{k}.npz"
        for d in ("fresh", "tight", "wings", "pockets")
        for k in ("flights", "pilot")
    )
    paths.update({str(f.relative_to(root)): f for f in old if f.exists()})
    result = {}
    fit = set()
    for label, f in paths.items():
        with np.load(f) as d:
            starts = p.starts(d)
            if label != "test" and not pool.isdisjoint(starts):
                raise ValueError(f"Overlapping test starts {f}")
            if label in ("train", "pilot"):
                if not fit.isdisjoint(starts) or len(starts) != len(d["pos"]):
                    raise ValueError("Pilot and training overlap")
                fit.update(starts)
        result[label] = dict(sha=report.digest(f), size=len(starts))
    return result


def freeze() -> dict:
    """Check all matched hyperparameters and training steps before flying."""
    hashes = {m: [report.digest(path(m, s)) for s in p.SEEDS] for m in METHODS}
    logs = {}
    scores = {}
    for name in RECIPES:
        logs[name] = []
        for i, s in enumerate(p.SEEDS):
            record = json.loads(path(name, s).with_suffix(".json").read_text())
            cfg = record["args"]
            if report.digest(Path(cfg["init"])) != hashes["bank"][i]:
                raise ValueError("Wrong policy initializer")
            if (
                cfg["seed"] != s
                or cfg["aux"] != (0.035 if name == "jepa" else 0.0)
                or cfg.get("intercept", 0.0) != (1.0 if name == "jepa" else 0.0)
            ):
                raise ValueError("Wrong treatment")
            hist = record["history"]
            if [h["step"] for h in hist] != [0, 1, 10, 110, 220, 330, 440, 550]:
                raise ValueError("Incomplete seed")
            record["selected"] = max(hist, key=lambda h: (h["pilot"], h["clearance"]))["step"]
            logs[name].append(record)
        scores[name] = sum(max(h["pilot"] for h in r["history"]) for r in logs[name])
    for a, b in zip(logs["bc"], logs["jepa"], strict=True):
        for k in ("pilot", "clearance"):
            if a["history"][0][k] != b["history"][0][k]:
                raise ValueError("Initial rollout differs")
        for k in a["args"].keys() | b["args"].keys():
            if k not in ("name", "out", "aux", "intercept") and a["args"][k] != b["args"][k]:
                raise ValueError(f"Different setting {k}")
    return dict(
        sha=hashes,
        records=logs,
        scores=scores,
        jepa="jepa",
        control="bc",
        strongest_bc="bc",
        methods=list(METHODS),
        seeds=list(p.SEEDS),
        domain=list(p.DOMAIN),
        splits=SPLITS,
        archives=archives(),
    )


def collect(root: Path) -> None:
    """Export replay files for all ten newly trained controllers."""
    lock = WORK / "freeze.json"
    spec = json.loads(lock.read_text())
    if freeze() != spec:
        raise ValueError("Frozen study changed")
    root.mkdir(parents=True, exist_ok=True)
    (root / "freeze.json").write_bytes(lock.read_bytes())
    for name in RECIPES:
        for s in p.SEEDS:
            src = path(name, s)
            (root / src.name).write_bytes(src.read_bytes())
            if name == "jepa":
                with np.load(src.with_suffix(".model.npz")) as ck, np.load(src) as policy:
                    for k in policy:
                        if not k.startswith("check_"):
                            np.testing.assert_array_equal(ck[k], policy[k])
                    np.savez_compressed(
                        root / f"jepa-{s}-predictor.npz",
                        **{k: ck[k] for k in ck if k.startswith("forward.")},
                    )
    arrays = {}
    for split in SPLITS:
        with np.load(data(split)) as f:
            for k, field in (("ids", "sample_id"), ("family", "family")):
                arrays[split + "_" + k] = f[field]
        rows = []
        for m in METHODS:
            with np.load(WORK / "logs" / f"{m}-{split}.npz") as f:
                if (
                    str(f["method"]) != m
                    or str(f["split"]) != split
                    or str(f["lock"]) != report.digest(lock)
                ):
                    raise ValueError("Mismatched flight")
                np.testing.assert_array_equal(f["seeds"], p.SEEDS)
                for k in ("ids", "family"):
                    np.testing.assert_array_equal(f[k], arrays[split + "_" + k])
                rows.append(
                    {k: f[k] for k in (*report.FIELDS, "speed", "wide_mm", "short_mm", "bank_deg")}
                )
        for key in rows[0]:
            arrays[split + "_" + key] = np.stack([row[key] for row in rows])
    np.savez_compressed(root / "paired.npz", **arrays)
    files = [root / "freeze.json", *sorted(root.glob("*.npz"))]
    (root / "manifest.sha256").write_text("".join(f"{report.digest(f)}  {f.name}\n" for f in files))


def summary(root: Path) -> dict:
    """Verify selected checkpoints and all pairings with no JAX dependency."""
    for line in (root / "manifest.sha256").read_text().splitlines():
        sha, f = line.split()
        if report.digest(root / f) != sha:
            raise ValueError(f"Modified file {f}")
    spec = json.loads((root / "freeze.json").read_text())
    if (
        spec["archives"]["test"]["sha"] != HASH
        or spec["methods"] != list(METHODS)
        or spec["seeds"] != list(p.SEEDS)
        or spec["domain"] != list(p.DOMAIN)
        or spec["splits"] != SPLITS
    ):
        raise ValueError("Unexpected test protocol")
    for name in METHODS:
        for i, s in enumerate(p.SEEDS):
            if name in RECIPES:
                row = spec["records"][name][i]
                if (
                    row["selected"]
                    != max(row["history"], key=lambda h: (h["pilot"], h["clearance"]))["step"]
                ):
                    raise ValueError("Incorrect pilot choice")
                src = root / f"{name}-{s}.npz"
            else:
                src = path(name, s)
            if report.digest(src) != spec["sha"][name][i]:
                raise ValueError(f"Controller mismatch {src}")
    with np.load(root / "paired.npz") as f:
        return pulse_report.measure(spec, dict(f), PAIRS, first_family=27)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("data", "train", "freeze", "fly", "collect", "summary"))
    parser.add_argument("--methods", nargs="+", choices=METHODS)
    parser.add_argument("--seeds", nargs="+", type=int, choices=p.SEEDS, default=p.SEEDS)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--release", action="store_true")
    args = parser.parse_args()
    if args.stage == "data":
        prepare()
    elif args.stage == "train":
        for name in args.methods or RECIPES:
            if name not in RECIPES:
                parser.error("Only bc and jepa are trained here")
            training(name, args.seeds)
    elif args.stage == "freeze":
        spec = freeze()
        f = WORK / "freeze.json"
        if f.exists() and json.loads(f.read_text()) != spec:
            raise ValueError("Existing freeze differs")
        f.write_text(json.dumps(spec, indent=2, allow_nan=False) + "\n")
    elif args.stage == "fly":
        files = {
            m: [path(m, s, release=args.release) for s in args.seeds]
            for m in (args.methods or METHODS)
        }
        p.evaluate(
            WORK,
            (ROOT if args.release else WORK) / "freeze.json",
            {s: data(s) for s in SPLITS},
            files,
            tuple(args.seeds),
            release=args.release,
        )
    else:
        if args.stage == "collect":
            collect(args.root)
        result = summary(args.root)
        if args.json:
            args.json.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print("Split/domain", *METHODS)
        for name, table in result["results"].items():
            for d, row in table.items():
                print(name, d, *[v["count"] for v in row["metrics"].values()])
