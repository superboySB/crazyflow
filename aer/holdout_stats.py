"""Aggregate held-out flights by room. Do not pool training diagnostics into test scores."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from aer.deadline import score
from aer.holdout import CONTROLS, COUNT, LAYOUTS, sample
from aer.memory import FIELDS, NAMES
from aer.novelty import digest
from aer.task import obstruction

POLICIES = ("jepa", "bc")
MODES = ("normal", "stack")


def read(path: Path) -> dict:
    """Read a local scorecard or an audit."""
    return json.loads(path.read_text())


def load(
    root: Path, layout: str, sha: str, seeds: list[int], manifest: dict
) -> tuple[np.ndarray, np.ndarray]:
    """Return [policy,seed,mode,room,command] arrays after checking the raw logs."""
    shape = (2, len(seeds), 2, COUNT // 2, 2)
    outcomes = np.empty(shape, dtype="U1")
    lengths = np.empty(shape, dtype=int)
    for i, tag in enumerate(POLICIES):
        for j, s in enumerate(seeds):
            for k, mode in enumerate(MODES):
                path = root / f"seed{s}" / f"{tag}-{layout}-{mode}.npz"
                meta = read(path.with_suffix(".json"))
                if (
                    meta["policy"],
                    meta["layout"],
                    meta["mode"],
                    meta["seed"],
                    meta["sha256"],
                    meta["rooms_sha256"],
                ) != (tag, layout, mode, s, manifest["weights"][tag][s], sha):
                    raise ValueError(f"Wrong scorecard at {path}")
                if (
                    meta["n"] != COUNT
                    or meta["steps"] != 240
                    or meta["step"] != 6000
                    or meta["split"] != ("memory" if layout in NAMES else "holdout")
                    or meta["prompts_sha256"] != manifest["prompts"]
                ):
                    raise ValueError(f"Wrong protocol or prompt table at {path}")
                with np.load(path) as log:
                    if digest(*(log[u] for u in FIELDS)) != sha or not np.array_equal(
                        log["command"], log["instruction"]
                    ):
                        raise ValueError(f"Unpaired room, reset or prompt at {path}")
                    code, time = log["outcome"], log["length"]
                    if (
                        code.shape != (COUNT,)
                        or time.shape != (COUNT,)
                        or time.dtype.kind not in "iu"
                        or score(code, time, 240) != meta["curve"]
                    ):
                        raise ValueError(f"Scorecard mismatch at {path}")
                    outcomes[i, j, k] = code.reshape(-1, 2)
                    lengths[i, j, k] = time.reshape(-1, 2)
    return outcomes, lengths


def metrics(code: np.ndarray) -> dict:
    """Summarize [policy,seed,mode,room,command] outcomes for one deadline."""
    rows = {}
    for key, values in zip(POLICIES, code, strict=True):
        rows[key] = dict(
            n=int(values.size),
            success=int((values == "S").sum()),
            collision=int((values == "C").sum()),
            false_stop=int((values == "F").sum()),
            timeout=int((values == "T").sum()),
            both=int((values == "S").all(-1).sum()),
            per_seed=(values == "S").sum((1, 2, 3)).tolist(),
        )
    return rows


def conditional_difference(code: np.ndarray, blocked: np.ndarray, draws: int = 10000) -> dict:
    """Resample whole rooms. Each resample recomputes denominators for both line-of-sight strata."""
    rng = np.random.default_rng(231)
    rates = (code == "S").mean((1, 2))
    delta = 100 * (rates[0] - rates[1])
    mask = blocked.reshape(delta.shape)
    # One row per room, preserving the correlation of all observations and both commands.
    rows = np.stack(
        ((delta * mask).sum(1), mask.sum(1), (delta * ~mask).sum(1), (~mask).sum(1)), axis=1
    )
    samples = np.zeros((draws, 4))
    for family in rows.reshape(len(LAYOUTS), COUNT // 2, 4):
        for i in range(0, draws, 250):
            chunk = samples[i : i + 250]
            chunk += family[rng.integers(len(family), size=(len(chunk), len(family)))].sum(1)
    values = np.vstack([rows.sum(0), samples])
    obstructed = values[:, 0] / values[:, 1]
    clear = values[:, 2] / values[:, 3]
    return {
        key: dict(delta_pp=float(arr[0]), ci95_pp=np.percentile(arr[1:], [2.5, 97.5]).tolist())
        for key, arr in (
            ("blocked", obstructed),
            ("clear", clear),
            ("interaction", obstructed - clear),
        )
    }


def by_obstruction(code: np.ndarray, draws: int = 10000) -> dict:
    """Stratify by the straight line before takeoff, never by a policy's chosen path."""
    masks = []
    for name in LAYOUTS:
        scene, start, goal, _ = sample(COUNT, name)
        masks.append(obstruction(scene, start, goal))
    blocked = np.concatenate(masks)
    report = {}
    for condition, mask in (("blocked", blocked), ("clear", ~blocked)):
        group = {}
        for policy, outcomes in zip(POLICIES, code, strict=True):
            rows = outcomes.reshape(*outcomes.shape[:2], -1)[..., mask]
            group[policy] = dict(
                n=rows.size,
                success=int((rows == "S").sum()),
                collision=int((rows == "C").sum()),
                false_stop=int((rows == "F").sum()),
                timeout=int((rows == "T").sum()),
                per_seed=(rows == "S").sum((1, 2)).tolist(),
            )
        report[condition] = group
    report["paired_success"] = conditional_difference(code, blocked, draws)
    return report


def difference(x: np.ndarray, draws: int = 10000) -> dict:
    """Resample rooms within each family, keeping all seeds and modes of a room together."""
    rng = np.random.default_rng(231)
    # Input dimensions: family, policy, seed, mode, room, command.
    output = {}
    for code in "SC":
        rates = (x == code).mean((2, 3, 5))
        delta = 100 * (rates[:, 0] - rates[:, 1])
        trials = np.zeros(draws)
        for row in delta:
            for i in range(0, draws, 250):
                chunk = trials[i : i + 250]
                chunk += row[rng.integers(len(row), size=(len(chunk), len(row)))].mean(1)
        output[code] = dict(
            delta_pp=float(delta.mean()),
            ci95_pp=np.percentile(trials / len(delta), [2.5, 97.5]).tolist(),
        )
    return output


def summarize(root: Path, seeds: list[int], memory: bool, assets: Path) -> dict:
    """Score all records independently at 8.5 and 12 seconds."""
    manifest = read(assets / "manifest.json")
    path = assets / "audit.json"
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["audit"]:
        raise ValueError("Wrong room audit for this run")
    plan = read(path)
    meta = dict(
        audit=plan,
        seeds=seeds,
        weights={k: [manifest["weights"][k][s] for s in seeds] for k in POLICIES},
        prompts_sha256=manifest["prompts"],
        novel=list(LAYOUTS),
        controls=list(CONTROLS),
        bootstrap=dict(
            draws=10000, rng=231, unit="room within layout", direction="JEPA minus BC, fixed seeds"
        ),
    )
    groups = {
        layout: load(root, layout, plan["layouts"][layout]["sha256"], seeds, manifest)
        for layout in LAYOUTS + CONTROLS
    }
    if memory:
        membership = read(root / "memory" / "membership.json")
        meta["membership"] = membership
        for name in NAMES:
            groups[name] = load(
                root / "memory", name, membership["layouts"][name]["sha256"], seeds, manifest
            )
    for tick in (170, 240):
        outcomes = {k: np.where(length <= tick, code, "T") for k, (code, length) in groups.items()}
        novel = np.stack([outcomes[k] for k in LAYOUTS])
        outcomes["novel"] = np.concatenate(list(novel), axis=3)
        meta[str(tick)] = dict(
            paired=difference(novel),
            straight=by_obstruction(outcomes["novel"]),
            by_layout={name: difference(novel[i : i + 1]) for i, name in enumerate(LAYOUTS)},
            by_mode={name: difference(novel[:, :, :, i : i + 1]) for i, name in enumerate(MODES)},
            pooled={k: metrics(x) for k, x in outcomes.items()},
            **{
                m: {k: metrics(x[:, :, i : i + 1]) for k, x in outcomes.items()}
                for i, m in enumerate(MODES)
            },
        )
    if (root / "reference.json").exists():
        meta["reference"] = read(root / "reference.json")
    return meta


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seeds", nargs="+", type=int, choices=[0, 1, 2], default=[0])
    p.add_argument("--memory", action="store_true")
    p.add_argument(
        "--physics",
        action="store_true",
        help="Reintegrate published JEPA flights in the normal condition",
    )
    a = p.parse_args()
    if len(a.seeds) != len(set(a.seeds)):
        p.error("Specify distinct training seeds")
    if a.physics and 0 not in a.seeds:
        p.error("--physics audits seed 0, include it in --seeds")
    report = summarize(a.root, a.seeds, a.memory, a.assets)
    if a.physics:
        from aer.audit import audit

        report["physics"] = {k: audit(a.root / "seed0" / f"jepa-{k}-normal.npz") for k in LAYOUTS}
    a.out.parent.mkdir(exist_ok=True, parents=True)
    a.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for t in ("170", "240"):
        print(t, report[t]["pooled"]["novel"], report[t]["paired"])
