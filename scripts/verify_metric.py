"""Verify released weights, counts and paired SR intervals without benchmark assets."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def check(path, expected):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"Changed file {path}")


def verify(report, assets):
    data = json.loads(report.read_bytes())
    outcomes = data["outcomes"]
    counts = outcomes["scene_sizes"]
    by_seed = outcomes["by_seed"]
    if len(counts) != 45 or sum(counts) != 157 or set(by_seed) != set(data["models"]):
        raise ValueError("Invalid scope")
    released = []
    for i, choice in enumerate(data["selected"]["centered"]):
        folder = assets / "metric" / f"wp-{i}"
        meta = json.loads((folder / "selected.json").read_bytes())
        if (meta["seed"], meta["training_sha256"], meta["epoch"]) != (
            i,
            choice["sha256"],
            choice["epoch"],
        ):
            raise ValueError("Wrong selected model")
        check(folder / "best.pt", meta["sha256"])
        released.append(meta["sha256"])
    control = assets / "metric-bc/wp-2"
    bc = json.loads((control / "selected.json").read_bytes())
    if bc["training_sha256"] != data["selected"]["center-bc"][2]["sha256"]:
        raise ValueError("Wrong supervised reference")
    check(control / "best.pt", bc["sha256"])
    for family, filename in (
        ("jepa", "transition"),
        ("risk-jepa", "transition-risk"),
        ("risk-bc", "supervised-risk"),
        ("escape-risk-jepa", "transition-recovery"),
        ("escape-risk-bc", "supervised-recovery"),
    ):
        check(assets / "tof" / (filename + ".pt"), data["tof_sha256"][family])
    success = {}
    for name, seqs in by_seed.items():
        if len(seqs) != 3 or any(len(x) != 157 or set(x) - set("SFCT") for x in seqs):
            raise ValueError("Unexpected outcome")
        for group, metrics in [(seqs, data["models"][name])] + [
            ([seqs[r["seed"]]], r) for r in data["runs"] if r["name"] == name
        ]:
            for code, key in zip(
                "SFCT", ("successes", "false_stops", "collisions", "timeout"), strict=True
            ):
                if "".join(group).count(code) != metrics[key]:
                    raise ValueError(f"{name} has an inconsistent count for {key}")
        success[name] = np.mean([[x == "S" for x in s] for s in seqs], axis=0)
    w = np.random.default_rng(231).multinomial(45, np.full(45, 1 / 45), size=10000)
    idx = np.repeat(np.arange(len(counts)), counts)
    denom = w @ counts
    for label, pair in data["pairs"].items():
        a, b = label.split(" minus ")
        diff = success[a] - success[b]
        sample = (w @ np.bincount(idx, weights=diff)) / denom
        np.testing.assert_allclose(
            pair["sr"]["ci95"], np.quantile(sample, [0.025, 0.975]), atol=1e-10
        )
        np.testing.assert_allclose(pair["sr"]["delta"], diff.mean(), atol=1e-10)
    for policy in data["deployment"]["rows"].values():
        for result in policy.values():
            service = result["service"]
            if service["upper"] == "metric_jepa":
                if service.get("member_sha256", released) != released:
                    raise ValueError("Released ensemble has unexpected members")
                index = service["seed"]
                expected = (
                    released[index]
                    if index < 3
                    else hashlib.sha256("".join(released).encode()).hexdigest()
                )
                if service["checkpoint_sha256"] != expected:
                    raise ValueError("Different weights in release replay")
    print(f"Verified 9 files, {len(success)} groups and {len(data['pairs'])} paired SR intervals.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", type=Path, default=ROOT / "reports/metric.json")
    p.add_argument("--assets", type=Path, default=ROOT / "assets")
    verify(**vars(p.parse_args()))
