"""Paired training, fresh five-geometry rollouts, and independent outcome audits."""

import argparse
import json
import subprocess
import sys
from functools import partial
from pathlib import Path

import numpy as np

from . import glass_data as data
from . import incline_data, pulse, report

WORK = data.ROOT
ROOT = Path("flight/results/glass")
STEPS = 840
SEEDS = pulse.SEEDS
BATCH = pulse.BATCH
DOMAIN = pulse.DOMAIN
TRAINED = ("bc", "jepa")
METHODS = ("mixed-bc", "wm-cem", "bank", "field", *TRAINED)
VOTES = ("bc", "jepa")
N = data.COUNTS["test"]
HASHES = {
    "pilot": "1f2b0b2e84cec802bde8832e2da646ee22bc1c97ba62aa6224fb0e8c0a4c0a42",
    "test": "fd59215676db8b48f2f9df00e32923d2dd1f46ff61d659a4e81ed4271fe22b33",
    "train": "62bc2b1100e3668b84078b69cf3788475d25f9fed568fd377fa7551c2659cba6",
}


class Study:
    """Run identical collection and validation logic for flat and inclined walls."""

    def __init__(self, inclined: bool = False) -> None:
        """Select the independent training and evaluation protocol."""
        self.inclined = inclined
        self.fields = (
            (*report.FIELDS, "section_success", "section_clearance") if inclined else report.FIELDS
        )
        self.work = incline_data.ROOT if inclined else WORK
        self.root = Path("flight/results/incline") if inclined else ROOT
        self.steps = 720 if inclined else STEPS
        self.env = incline_data.ENVIRONMENT if inclined else data.ENVIRONMENT
        self.hashes = (
            {
                "train": "f971ab3c7a0a11bd74122b05716aa251a311c8752f615e2dc2e263e00355e714",
                "pilot": "b9d5bc21ca492bf02f5cba504d1413e0f426de4239721303669618829df69741",
                "test": "25b4a05006f849a485c90de80477ae98757903725222d785b26799ddfc639bf7",
            }
            if inclined
            else HASHES
        )
        self.first, self.second = ("flat-bc", "flat-jepa") if inclined else ("bank", "field")
        self.methods = ("mixed-bc", "wm-cem", self.first, self.second, *TRAINED)

    def path(self, method: str, seed: int, root: Path | None = None) -> Path:
        """Locate a training, archived or historical checkpoint."""
        if method in TRAINED:
            return (root or self.work / "weights") / f"{method}-{seed}.npz"
        if method in ("flat-bc", "flat-jepa"):
            name = f"{method[5:]}-{seed}.npz"
            generated = WORK / "release" / name
            if root != self.root and generated.exists():
                return generated
            return ROOT / name
        return pulse.source(method, seed, release=True)

    def train(self, method: str, seed: int) -> None:
        """Match seeds and environment steps, varying only transition supervision."""
        if method not in TRAINED:
            raise ValueError(method)
        cmd = [
            sys.executable,
            "-u",
            "-m",
            "gap_jepa.train",
            "--train",
            str(self.work / "train.npz"),
            "--pilot",
            str(self.work / "pilot.npz"),
            "--init",
            str(self.path(self.first, seed)),
            "--out",
            str(self.work / "weights"),
            "--name",
            f"{method}-{seed}",
            "--seed",
            str(seed),
            "--batch",
            "96",
            "--steps",
            str(self.steps),
            "--interval",
            "120",
            "--lr",
            ".00016" if self.inclined else ".00020",
            "--domain",
            "1",
            "--reserve",
            ".015",
            "--aux",
            ".04" if method == "jepa" else "0",
            "--kinematics",
            ".25" if method == "jepa" else "0",
            "--straight",
            "--randomize",
            "--spatial",
            "--body",
            "--bank",
            "--exposure",
            ".16",
        ]
        subprocess.run(cmd, check=True)

    def audit(self) -> dict:
        """Lock all starts and reject overlap with any installed pretraining cohorts."""
        fresh = set()
        paths = {s: self.work / f"{s}.npz" for s in self.hashes}
        paths.update(
            {
                f"teacher-{s}": Path("trajectory/data") / f"{s}.npz"
                for s in ("flights", "pilot", "test")
            }
        )
        for base in (
            "pulse",
            "narrow24",
            "osjg",
            "osjg/fresh",
            "osjg/tight",
            "osjg/wings",
            "osjg/pockets",
        ):
            for name in (
                "flights",
                "pilot",
                "train",
                "test",
                "stress",
                "blind",
                "sealed",
                "sealed2",
                "sealed3",
                "previous",
                "limit",
            ):
                f = Path("outputs") / base / f"{name}.npz"
                if f.exists():
                    paths[str(f)] = f
        if self.inclined:
            for label in HASHES:
                prior = WORK / f"{label}.npz"
                if prior.exists():
                    paths[str(prior)] = prior
        info = {}
        for label, f in paths.items():
            with np.load(f) as d:
                starts = pulse.starts(d)
                digest = report.digest(f)
                if not fresh.isdisjoint(starts):
                    raise ValueError(f"Overlapping starts {f}")
                if label in self.hashes:
                    if digest != self.hashes[label] or len(starts) != data.COUNTS[label]:
                        raise ValueError(f"Changed cohort {f}")
                    np.testing.assert_array_equal(d["family"], np.arange(len(starts)) % 5)
                    fresh.update(starts)
                info[label] = dict(count=len(starts), sha=digest)
        return info

    def verify(self, spec: dict, root: Path | None = None) -> None:
        """Independently check pairing, complete training and development selections."""
        if (
            spec["methods"] != list(self.methods)
            or spec["seeds"] != list(SEEDS)
            or spec["domain"] != list(DOMAIN)
            or spec["votes"] != list(VOTES)
            or spec["env"] != self.env
        ):
            raise ValueError("Changed protocol")
        for split, digest in self.hashes.items():
            if spec["data"][split]["sha"] != digest:
                raise ValueError("Changed data")
        for i, s in enumerate(SEEDS):
            for m in self.methods:
                if spec["sha"][m][i] != report.digest(self.path(m, s, root)):
                    raise ValueError("Changed actor")
            pair = []
            for m in TRAINED:
                r = spec["runs"][m][i]
                a = r["args"]
                if (
                    a["seed"] != s
                    or a["init"]
                    not in (
                        [str(WORK / "release" / f"bc-{s}.npz"), str(ROOT / f"bc-{s}.npz")]
                        if self.inclined
                        else [str(self.path("bank", s))]
                    )
                    or a["steps"] != self.steps
                    or a["mix"] != 0
                    or a["batch"] != 96
                    or a["train"] != str(self.work / "train.npz")
                ):
                    raise ValueError("Different initial policy or budget")
                if (a["aux"], a["kinematics"]) != ((0.04, 0.25) if m == "jepa" else (0.0, 0.0)):
                    raise ValueError("Unexpected treatment")
                if [b["step"] for b in r["history"]] != [
                    0,
                    1,
                    10,
                    *range(120, self.steps + 1, 120),
                ]:
                    raise ValueError("Incomplete run")
                best = max(r["history"], key=lambda b: (b["pilot"], b["clearance"]))
                if r["selected"] != best["step"]:
                    raise ValueError("Incorrect pilot selection")
                pair.append(
                    (
                        {k: v for k, v in a.items() if k not in ("aux", "kinematics", "name")},
                        r["history"][0]["pilot"],
                        r["history"][0]["clearance"],
                    )
                )
            if pair[0][:2] != pair[1][:2] or abs(pair[0][2] - pair[1][2]) > (
                1e-4 if self.inclined else 0.0
            ):
                raise ValueError("Mismatched hyperparameters or initial flight")

    def freeze(self) -> dict:
        """Lock all actors, pilot histories and seeds before opening the test results."""
        spec = dict(
            data=self.audit(),
            methods=list(self.methods),
            votes=list(VOTES),
            seeds=list(SEEDS),
            domain=list(DOMAIN),
            env=self.env,
            selection_env=402,
            batch=BATCH,
            sha={m: [report.digest(self.path(m, s)) for s in SEEDS] for m in self.methods},
            runs={},
        )
        for m in TRAINED:
            runs = []
            for seed in SEEDS:
                item = json.loads(self.path(m, seed).with_suffix(".json").read_text())
                item["selected"] = max(item["history"], key=lambda a: (a["pilot"], a["clearance"]))[
                    "step"
                ]
                runs.append(item)
            spec["runs"][m] = runs
        self.verify(spec)
        lock = self.work / "freeze.json"
        if lock.exists() and json.loads(lock.read_text()) != spec:
            raise ValueError("Protocol already frozen")
        lock.write_text(json.dumps(spec, indent=2, allow_nan=False) + "\n")
        return spec

    def fly(self, methods: list[str], seeds: list[int], release: bool, split: str) -> None:
        """Fly each policy with the same disturbances and real lighted boundary."""
        import jax

        from flight import cem, shapes

        from . import actor, ensemble

        base = self.root if release else None
        lock = (base or self.work) / "freeze.json"
        spec = json.loads(lock.read_text())
        self.verify(spec, base)
        file = self.work / f"{split}.npz"
        if report.digest(file) != self.hashes[split]:
            raise ValueError("Dataset changed")
        with np.load(file) as d:
            ids, families = d["sample_id"], d["family"]
            inputs = jax.device_put(
                {k: d[k] for k in ("pos", "vel", "vertices", "nverts", "disc", "to_gate") if k in d}
            )
        batches = [
            (
                jax.random.fold_in(jax.random.key(self.env[split]), i),
                jax.tree.map(lambda x: x[i : i + BATCH], inputs),
            )
            for i in range(0, len(ids), BATCH)
        ]
        runners = {
            mode: jax.jit(partial(shapes.fly, size=BATCH, mode=mode)) for mode in ("gap", "cem")
        }

        def rollout(net: dict, mode: str) -> dict:
            scorer = ensemble.fly if mode == "mean" else runners[mode]
            by_domain = []
            for d in DOMAIN:
                chunks = [
                    jax.device_get(scorer(net, key, batch, domain=d)) for key, batch in batches
                ]
                by_domain.append(jax.tree.map(lambda *xs: np.concatenate(xs), *chunks))
            return jax.tree.map(lambda *xs: np.stack(xs), *by_domain)

        out = self.work / ("replay" if release else "logs")
        out.mkdir(exist_ok=True, parents=True)
        for m in methods:
            mode = "cem" if m == "wm-cem" else "gap"
            files = [self.path(m, s, base) for s in seeds]
            rows = [rollout((cem if m == "wm-cem" else actor).load(f), mode) for f in files]
            complete = list(seeds) == list(SEEDS)
            if complete and m in VOTES:
                rows.append(rollout(ensemble.load(files), "mean"))
            block = jax.tree.map(lambda *xs: np.stack(xs, axis=1), *rows)
            suffix = "" if complete else "-" + "-".join(map(str, seeds))
            np.savez_compressed(
                out / f"{m}-{split}{suffix}.npz",
                **block,
                ids=ids,
                family=families,
                method=m,
                split=split,
                seeds=seeds,
                lock=report.digest(lock),
            )
            print(m, split, block["success"].sum(-1).tolist(), flush=True)

    def collect(self, root: Path) -> None:
        """Export matched actors, auxiliary heads and the full paired outcomes."""
        spec = json.loads((self.work / "freeze.json").read_text())
        self.verify(spec)
        root.mkdir(exist_ok=True, parents=True)
        lock = root / "freeze.json"
        lock.write_bytes((self.work / "freeze.json").read_bytes())
        for m in TRAINED:
            for s in SEEDS:
                src = self.path(m, s)
                self.path(m, s, root).write_bytes(src.read_bytes())
                if m == "jepa":
                    with np.load(src.with_suffix(".model.npz")) as full, np.load(src) as actor:
                        for k in actor:
                            if not k.startswith("check_"):
                                np.testing.assert_array_equal(actor[k], full[k])
                        np.savez_compressed(
                            root / f"jepa-{s}-predictor.npz",
                            **{k: full[k] for k in full if k.startswith("forward.")},
                        )
        arrays = {}
        with np.load(self.work / "test.npz") as d:
            arrays.update(ids=d["sample_id"], family=d["family"])
        for method in self.methods:
            with np.load(self.work / "logs" / f"{method}-test.npz") as f:
                if (
                    str(f["method"]) != method
                    or str(f["split"]) != "test"
                    or str(f["lock"]) != report.digest(lock)
                ):
                    raise ValueError("Mismatched run")
                np.testing.assert_array_equal(f["seeds"], SEEDS)
                for key in ("ids", "family"):
                    np.testing.assert_array_equal(f[key], arrays[key])
                for key in self.fields:
                    arrays[f"{method}_{key}"] = f[key]
        np.savez_compressed(root / "paired.npz", **arrays)
        files = [lock, *sorted(root.glob("*.npz"))]
        (root / "manifest.sha256").write_text(
            "".join(f"{report.digest(f)}  {f.name}\n" for f in files)
        )

    def summarize(self, root: Path) -> dict:
        """Check the archived records and bootstrap the same starts across seeds."""
        for line in (root / "manifest.sha256").read_text().splitlines():
            digest, name = line.split()
            if report.digest(root / name) != digest:
                raise ValueError(f"Changed artifact {name}")
        spec = json.loads((root / "freeze.json").read_text())
        self.verify(spec, root)
        with np.load(root / "paired.npz") as f:
            arrays = dict(f)
        np.testing.assert_array_equal(arrays["ids"], np.arange(N))
        np.testing.assert_array_equal(arrays["family"], np.arange(N) % 5)
        blocks = {}
        for m in self.methods:
            rows = {k: arrays[f"{m}_{k}"] for k in self.fields}
            if any(
                v.shape != (len(DOMAIN), len(SEEDS) + int(m in VOTES), N) for v in rows.values()
            ):
                raise ValueError("Unexpected rollout axes")
            if not rows["valid"].all() or not np.isfinite(rows["clearance"][rows["crossed"]]).all():
                raise ValueError("Invalid trajectory")
            expected = (
                rows["passed"] & rows["crossed"] & ~rows["grounded"] & (rows["clearance"] > 0)
            )
            np.testing.assert_array_equal(rows["success"], expected)
            if self.inclined:
                np.testing.assert_array_equal(
                    rows["section_success"],
                    rows["passed"] & ~rows["grounded"] & (rows["section_clearance"] > 0),
                )
                if (rows["success"] & ~rows["section_success"]).any():
                    raise ValueError("Inconsistent body containment")
            blocks[m] = {k: v[:, : len(SEEDS)] for k, v in rows.items()}
            if m in VOTES:
                blocks[m + "-5"] = {k: v[:, -1:] for k, v in rows.items()}
        validation = {
            m: [max(row["pilot"] for row in r["history"]) for r in spec["runs"][m]] for m in TRAINED
        }
        pairs = [
            ("jepa", "bc"),
            ("jepa-5", "bc-5"),
            ("jepa", self.first),
            ("bc", self.first),
            ("jepa", self.second),
            ("jepa", "mixed-bc"),
            ("jepa", "wm-cem"),
            ("jepa-5", "jepa"),
            ("bc-5", "bc"),
        ]
        result = {}
        for i, domain in enumerate(DOMAIN):
            result[str(domain)] = {}
            for idx, label in enumerate(("all", *data.NAMES)):
                mask = arrays["family"] == idx - 1 if idx else np.ones(N, dtype=bool)
                length = int(mask.sum())
                index = np.random.default_rng(321).integers(
                    0, length, (4096, length), dtype=np.int32
                )
                table = {}
                outcomes = {}
                for m, block in blocks.items():
                    rows = {k: v[i][:, mask] for k, v in block.items()}
                    a = rows["success"]
                    outcomes[m] = a
                    mm = rows["clearance"][rows["crossed"]].astype(float) * 1000
                    table[m] = dict(
                        count=int(a.sum()),
                        total=a.size,
                        by_seed=a.sum(1).tolist(),
                        contact=int((rows["clearance"] <= 0).sum()),
                        not_passed=int((~rows["passed"]).sum()),
                        grounded=int(rows["grounded"].sum()),
                        margin_mm_q05_q50=np.percentile(mm, [5, 50]).tolist(),
                    )
                    if self.inclined:
                        table[m]["section_count"] = int(rows["section_success"].sum())
                        table[m]["sampled_section_contact"] = int(
                            (rows["section_clearance"] <= 0).sum()
                        )
                comp = {
                    a + " vs " + b: report.compare(outcomes[a], outcomes[b], index)
                    for a, b in pairs
                }
                result[str(domain)][label] = dict(metrics=table, pairs=comp)
                if self.inclined:
                    result[str(domain)][label]["section_pairs"] = {
                        a + " vs " + b: report.compare(
                            blocks[a]["section_success"][i][:, mask],
                            blocks[b]["section_success"][i][:, mask],
                            index,
                        )
                        for a, b in pairs
                    }
        return dict(
            validation=validation,
            domain=list(DOMAIN),
            seeds=list(SEEDS),
            resamples=4096,
            bootstrap_seed=321,
            results=result,
        )


def main() -> None:
    """Drive the archived experiment or replay one trained seed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("data", "train", "freeze", "fly", "collect", "summary"))
    parser.add_argument("--methods", nargs="+", choices=(*METHODS, "flat-bc", "flat-jepa"))
    parser.add_argument("--inclined", action="store_true")
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument("--release", action="store_true")
    parser.add_argument("--split", choices=data.ENVIRONMENT, default="test")
    parser.add_argument("--root", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    study = Study(args.inclined)
    if args.methods and not set(args.methods).issubset(study.methods):
        parser.error("Wrong method for this study")
    if args.stage == "data":
        (incline_data if args.inclined else data).prepare()
        print(study.audit())
    elif args.stage == "train":
        for method in args.methods or TRAINED:
            for seed in args.seeds:
                study.train(method, seed)
    elif args.stage == "freeze":
        study.freeze()
    elif args.stage == "fly":
        study.fly(args.methods or list(study.methods), args.seeds, args.release, args.split)
    else:
        root = args.root or (study.work / "release" if args.stage == "collect" else study.root)
        if args.stage == "collect":
            study.collect(root)
        result = study.summarize(root)
        if args.json:
            args.json.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        for domain, table in result["results"].items():
            print("domain", domain, *table["all"]["metrics"])
            for k, row in table.items():
                print(k, *[v["count"] for v in row["metrics"].values()])


if __name__ == "__main__":
    main()
