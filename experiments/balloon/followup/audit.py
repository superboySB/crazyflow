"""Validate training pairs, recompute paired contacts from episode logs, and summarize by seed."""

import argparse
import csv
import hashlib
import json
from functools import cache
from pathlib import Path

import numpy as np
from scipy.stats import t

HERE = Path(__file__).resolve().parent
ARMS = {
    "author": ["bc", "wm", "sadl"],
    "intent": ["intact", "intact_sadl"],
    "repeat": ["bc", "sadl"],
    "combined": ["intact_sadl"],
    "dual": ["intact"],
}


def read_group(
    root: Path, training: Path, group: str, seed: int
) -> tuple[dict, np.ndarray, dict, dict]:
    """Read one run, pairing every student by scene seed and episode number."""
    train = training / f"{group}-train"
    folder = root / f"{group}-eval" / str(seed)
    report = json.loads((folder / "summary.json").read_text())
    receipt = json.loads((train / f"{seed}-paired.json").read_text())
    offset = 2 if seed >= 85 else 0
    assert report["scenario"] == "noisy"
    assert 0 < receipt["windows"] <= 2048 * 140
    assert len(receipt["first_actions_sha256"]) == len(receipt["batch_indices_sha256"]) == 64
    assert report["seed"] == receipt["seed"] == seed
    assert report["probe_seeds"] == [8420 + offset, 8421 + offset]
    assert report["eval_seeds"] == [8430 + offset, 8431 + offset]
    expected = {arm + tail for arm in ARMS[group] for tail in ("", "-ridge")}
    if (group, seed) in {("author", 81), ("repeat", 85)}:
        expected.add("teacher")
    assert set(report["policies"]) == expected
    for arm in ARMS[group]:
        log = [json.loads(r) for r in (train / f"{seed}-{arm}.jsonl").read_text().splitlines()]
        assert log[0]["bc"] == receipt["first_bc"] and log[-1]["step"] == 1200
        with (
            np.load(train / "policies" / f"{seed}-{arm}.npz") as actor,
            np.load(folder / f"{seed}-{arm}-ridge.npz") as ridge,
        ):
            for key in ("0_w", "0_b", "1_w", "1_b"):
                np.testing.assert_array_equal(actor[key], ridge[key])
            assert not np.array_equal(actor["2_w"], ridge["2_w"])
            meta = json.loads(str(actor["metadata"]))
            assert meta["algorithm"] == "offline_behavior_cloning" and meta["steps"] == 1200
            assert meta["seed"] == seed and meta["auxiliary"] == arm
            assert json.loads(str(ridge["metadata"])) == {
                **meta,
                "ridge": {"lambda": 1.0, "fit_seed": 8420 + offset},
            }
        for key in ("position_r2", "velocity_r2", "excitation"):
            assert report["policies"][arm][key] == report["policies"][arm + "-ridge"][key]
    expected_keys = [(s, i) for s in report["eval_seeds"] for i in range(256)]
    with (folder / "episodes.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert {r["arm"] for r in rows} == expected
    success = {}
    mobile = None
    for arm, metrics in report["policies"].items():
        trials = [r for r in rows if r["arm"] == arm]
        assert [(int(r["seed"]), int(r["episode"])) for r in trials] == expected_keys
        mask = np.array([r["moving"] == "1" for r in trials])
        if mobile is not None:
            np.testing.assert_array_equal(mask, mobile)
        mobile = mask
        hit = np.array([r["outcome"] in {"hit", "too_fast_contact"} for r in trials])
        assert len(hit) == metrics["n"] and hit.sum() == metrics["hits"]
        assert mask.sum() == metrics["moving_n"] and hit[mask].sum() == metrics["moving_hits"]
        assert sum(r["outcome"] == "too_fast_contact" for r in trials) == metrics["too_fast"]
        success[arm] = hit
    for transition, expected_pair in report["paired"].items():
        source, target = transition.split("->")
        if target.endswith("-ridge"):
            source += "-ridge"
        a, b = success[source], success[target]
        assert expected_pair == {"lost": int((a & ~b).sum()), "gained": int((b & ~a).sum())}
    return receipt, mobile, report["policies"], success


@cache
def bootstrap_counts(start: int) -> tuple[np.ndarray, np.ndarray]:
    """Draw paired training seeds and common scene columns within each fixed cohort."""
    rng = np.random.default_rng(9000 + start)
    rows = rng.multinomial(4, np.full(4, 1 / 4), size=8192).astype(np.float32)
    scenes = rng.multinomial(256, np.full(256, 1 / 256), size=(8192, 2)).astype(np.float32)
    return rows, scenes.reshape(8192, 512)


def bootstrap_interval(seeds: range, changes: np.ndarray) -> list[float]:
    """Resample whole scene columns jointly for all policies evaluated on that scene."""
    samples = np.zeros(8192)
    for i in range(0, len(seeds), 4):
        rows, cols = bootstrap_counts(seeds[i])
        delta = rows @ changes[i : i + 4]
        samples += np.sum(delta * cols, axis=1)
    return np.quantile(samples * 100 / changes.size, [0.025, 0.975]).tolist()


def summarize(rows: dict, outcomes: dict, seeds: range, arms: list[str]) -> dict:
    """Compute descriptive paired t intervals over training seeds with held-fixed scenario sets."""
    totals = {}
    pairs = {}
    contrasts = [("bc", arm) for arm in arms if arm != "bc"] + [
        ("wm", "sadl"),
        ("wm", "intact"),
        ("sadl", "intact_sadl"),
        ("intact", "intact_sadl"),
    ]
    for tail in ("", "-ridge"):
        for arm in arms:
            key = arm + tail
            stats = [rows[seed][key] for seed in seeds]
            totals[key] = {
                "per_seed": [m["hits"] for m in stats],
                **{
                    k: sum(m[k] for m in stats)
                    for k in ("hits", "n", "moving_hits", "moving_n", "too_fast")
                },
                **{
                    k: float(np.mean([m[k] for m in stats]))
                    for k in ("action_mse", "position_r2", "velocity_r2", "excitation")
                },
            }
        for base, variant in contrasts:
            if base not in arms or variant not in arms:
                continue
            a, b = [np.array([outcomes[s][k + tail] for s in seeds]) for k in (base, variant)]
            delta = (b.mean(axis=1) - a.mean(axis=1)) * 100
            width = t.ppf(0.975, len(delta) - 1) * delta.std(ddof=1) / np.sqrt(len(delta))
            pairs[f"{base}->{variant}{tail}"] = {
                "lost": int((a & ~b).sum()),
                "gained": int((~a & b).sum()),
                "delta_pp": float(delta.mean()),
                "interval_pp": [float(delta.mean() - width), float(delta.mean() + width)],
                "seed_scene_bootstrap_pp": bootstrap_interval(seeds, b.astype(np.float32) - a),
                "positive_seeds": int((delta > 0).sum()),
                "tied_seeds": int((delta == 0).sum()),
            }
    return {"seeds": list(seeds), "arms": totals, "paired": pairs}


def main() -> None:
    """Verify the bundled or regenerated study with the same checks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE / "results")
    parser.add_argument(
        "--training", type=Path, help="Use separate training logs and policy files when replaying"
    )
    args = parser.parse_args()
    train = args.training or args.root
    data = json.loads((train / "author-data/manifest.json").read_text())
    assert (
        hashlib.sha256(Path("examples/balloon/policy.npz").read_bytes()).hexdigest()
        == data["teacher_sha256"]
    )
    assert [d["seed"] for d in data["shards"]] == list(range(8410, 8418))
    report = {
        "demonstrations": {
            key: sum(shard[key] for shard in data["shards"]) for key in ("n", "success", "frames")
        },
        "teacher": {},
    }
    rows, outcome = {}, {}
    masks = {}
    for seed in range(81, 89):
        rows[seed], outcome[seed] = {}, {}
        receipt = None
        groups = ["author", "intent"] if seed <= 84 else ["repeat", "combined", "dual"]
        for group in groups:
            metadata, mask, metrics, hits = read_group(args.root, train, group, seed)
            if receipt is not None:
                assert receipt == metadata
            receipt = metadata
            np.testing.assert_array_equal(mask, masks.setdefault(seed <= 84, mask))
            rows[seed].update(metrics)
            outcome[seed].update(hits)
            if "teacher" in metrics:
                report["teacher"][group] = metrics["teacher"]
    report["initial"] = summarize(rows, outcome, range(81, 85), ARMS["author"] + ARMS["intent"])
    repeated = ARMS["repeat"] + ARMS["dual"] + ARMS["combined"]
    report["replication"] = summarize(rows, outcome, range(85, 89), repeated)
    report["combined"] = summarize(rows, outcome, range(81, 89), repeated)
    print(json.dumps(report, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
