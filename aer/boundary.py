"""Intervene on frozen policies in the six holdouts, with no training or room selection.

Each repaint keeps the instruction and exchanges the two door paints and physical goals.
Blank uses the training text mean for both instructions. No-stop keeps control actions
and ignores the stop logit. Its first sustained hover before impact is a diagnostic
that uses ground truth offline, never a policy success. Run once per policy and seed
set, then use --summarize for pooled, per-seed and per-layout counts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from aer.deadline import score
from aer.holdout import COUNT, LAYOUTS, sample
from aer.language import prompts
from aer.task import HZ, arrived

if TYPE_CHECKING:
    import torch

    from aer.bridge import RemoteFlight
    from aer.model import Model
    from aer.physics import Flight
    from aer.task import Cases

POLICIES = ("jepa", "bc")
TICKS = (170, 240)
END = TICKS[-1]
HOLD = 10
type Tape = dict[str, np.ndarray]


def _sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _write(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def _assets(directory: Path, policies: list[str], seeds: list[int]) -> dict:
    manifest = json.loads((directory / "manifest.json").read_text())
    if _sha(directory / "prompts.pt") != manifest["prompts"]:
        raise ValueError("Prompt checksum mismatch")
    if "audit" in manifest:
        from aer.novelty import digest

        audit = directory / "audit.json"
        if _sha(audit) != manifest["audit"]:
            raise ValueError("Room audit checksum mismatch")
        plan = json.loads(audit.read_text())["layouts"]
        for layout in LAYOUTS:
            if digest(*sample(COUNT, layout)) != plan[layout]["sha256"]:
                raise ValueError(f"Room audit disagrees with the current sampler for {layout}")
    for p in policies:
        for seed in seeds:
            if _sha(directory / f"{p}-s{seed}.pt") != manifest["weights"][p][seed]:
                raise ValueError(f"Checkpoint checksum mismatch for {p} seed {seed}")
    return manifest


def _normal(path: Path, identity: dict) -> Tape:
    from aer.novelty import digest

    meta = json.loads(path.with_suffix(".json").read_text())
    if any(meta.get(k) != v for k, v in identity.items()):
        raise ValueError(f"Wrong normal scorecard at {path}")
    with np.load(path, allow_pickle=False) as src:
        log = dict(src)
    fields = ("scene", "initial", "goal", "instruction")
    if digest(*(log[k] for k in fields)) != identity["rooms_sha256"] or not np.array_equal(
        log["command"], log["instruction"]
    ):
        raise ValueError(f"Unmatched rooms or prompts at {path}")
    if (
        log["state"].shape != (COUNT, END + 1, 12)
        or log["action"].shape != (COUNT, END, 4)
        or log["stop"].shape != (COUNT, END)
        or log["length"].shape != (COUNT,)
        or not np.issubdtype(log["length"].dtype, np.integer)
        or score(log["outcome"], log["length"], END) != meta["curve"]
    ):
        raise ValueError(f"Invalid normal tape at {path}")
    return log


def repaint(cases: Cases) -> Cases:
    """Change the paint bit and target only. Keep each instruction and reset pose."""
    scene, initial, goal, words = cases
    painted = scene.copy()
    painted[:, 7] = 1 - painted[:, 7]
    return painted, initial, goal[np.arange(len(goal)) ^ 1], words


def _prefix(normal: Tape, free: Tape, predicted: np.ndarray) -> dict:
    """Verify controls, poses and raw stop probabilities through each original terminal step."""
    length = normal["length"]
    original_hit = np.where(normal["outcome"] == "C", length, END + 1)
    replay_hit = np.where(
        (free["outcome"] == "C") & (free["length"] <= length), free["length"], END + 1
    )
    if not np.array_equal(original_hit, replay_hit):
        raise ValueError("Contact timing changed during normal prefix")
    errors = {}
    for key, other in (("action", free["action"]), ("state", free["state"]), ("stop", predicted)):
        ref = normal[key]
        active = np.arange(ref.shape[1]) < (length + (key == "state"))[:, None]
        delta = np.abs(other - ref)
        errors[key] = float(delta[active].max())
        if not np.isfinite(errors[key]) or errors[key] > 1e-4:
            raise ValueError(f"No-stop prefix changed {key} by {errors[key]}")
    return errors


def first_hover(free: Tape, goal: np.ndarray) -> np.ndarray:
    """First ten consecutive post-control arrivals. Contact wins any same-tick tie."""
    n = len(goal)
    first = np.full(n, END + 1)
    dwell = np.zeros(n, int)
    last = free["length"] - (free["outcome"] == "C")
    for tick in range(1, END + 1):
        dwell = np.where(arrived(free["state"][:, tick], goal), dwell + 1, 0)
        first[(dwell == HOLD) & (tick <= last) & (first > tick)] = tick
    return first


def _codes(log: Tape, tick: int) -> np.ndarray:
    return np.where(log["length"] <= tick, log["outcome"], "T")


def counts(normal: Tape, painted: Tape, blank: Tape, free: Tape) -> dict:
    """Count flights, both-command successes, and all four instruction/paint combinations."""
    goal = normal["goal"]
    n = len(goal)
    correct = first_hover(free, goal)
    opposite = first_hover(free, goal[np.arange(n) ^ 1])
    result = {}
    for tick in TICKS:
        row = dict(n=n, rooms=n // 2)
        for name, log in (("normal", normal), ("repaint", painted), ("blank", blank)):
            code = _codes(log, tick)
            for symbol, label in zip(
                "SCFT", ("success", "collision", "false_stop", "timeout"), strict=True
            ):
                row[f"{name}_{label}"] = int((code == symbol).sum())
            row[f"{name}_both"] = int((code == "S").reshape(-1, 2).all(1).sum())
        original = _codes(normal, tick)
        joint = (original == "S") & (_codes(painted, tick) == "S")
        if ((original == "S") & (correct > tick)).any():
            raise ValueError("No-stop trace lost an original success")
        row.update(
            same_command_both_paints=int(joint.sum()),
            all_four_rooms=int(joint.reshape(-1, 2).all(1).sum()),
            no_stop_reached=int((correct <= tick).sum()),
            no_stop_both=int((correct <= tick).reshape(-1, 2).all(1).sum()),
            no_stop_correct_first=int(((correct <= tick) & (correct < opposite)).sum()),
            no_stop_opposite_first=int(((opposite <= tick) & (opposite < correct)).sum()),
            no_stop_after_false_stop=int(
                ((original == "F") & (normal["length"] < correct) & (correct <= tick)).sum()
            ),
            no_stop_collision_before_target=int(
                ((_codes(free, tick) == "C") & (correct > tick)).sum()
            ),
        )
        result[str(tick)] = row
    return result


def intervene(
    flight: Flight | RemoteFlight, net: Model, vectors: torch.Tensor, cases: Cases, normal: Tape
) -> dict:
    """Re-fly without stopping, then with repaint and mean text. Never filter failures."""
    import torch

    from aer.evaluate import run

    predicted = []

    def ignore_stop(rgb: torch.Tensor, obs: torch.Tensor, text: torch.Tensor) -> tuple:
        action, logits, aux = net(rgb, obs, text)
        predicted.append(logits.sigmoid())
        return action, torch.full_like(logits, -100), aux

    free = run(flight, ignore_stop, vectors, cases, steps=END)
    raw = np.zeros_like(normal["stop"])
    raw[:, : len(predicted)] = torch.cat(predicted, dim=1).cpu().numpy()
    errors = _prefix(normal, free, raw)
    painted = run(flight, net, vectors, repaint(cases), steps=END)

    # Blanking leaves a single observable input per room. Evaluate it once and
    # score that physical trajectory against both door labels. Parallel GPU
    # reductions on duplicate rows can diverge over 240 closed-loop steps.
    def shared_blank(rgb: torch.Tensor, obs: torch.Tensor, text: torch.Tensor) -> tuple:
        if not (
            torch.equal(rgb[::2], rgb[1::2])
            and torch.equal(obs[::2], obs[1::2])
            and torch.equal(text[::2], text[1::2])
        ):
            raise ValueError("Blank observations must be identical within each room")
        action, logits, _ = net(rgb[::2], obs[::2], text[::2])
        return action.repeat_interleave(2, 0), logits.repeat_interleave(2, 0), {}

    blank = run(flight, shared_blank, vectors, cases, mode="blank", steps=END)
    # Score labels may differ across a pair, but no input differs under blanking.
    blank_error = {}
    for key in ("action", "state", "stop", "length"):
        values = blank[key]
        error = float(np.abs(values[::2] - values[1::2]).max())
        if not np.isfinite(error) or error > 1e-4:
            raise ValueError(f"Blank command pair changed {key} by {error}")
        blank_error[key] = error
    result = counts(normal, painted, blank, free)
    if any(r["blank_both"] or r["blank_success"] > r["rooms"] for r in result.values()):
        raise ValueError("Blank commands reached both targets in the same room")
    return dict(prefix_max_abs_error=errors, blank_pair_max_abs_error=blank_error, **result)


def _job(
    root: Path, manifest: dict, policy: str, seed: int, layout: str
) -> tuple[Path, Path, Cases, dict]:
    from aer.novelty import digest

    cases = sample(COUNT, layout)
    folder = root / f"seed{seed}"
    key = f"{policy}-{layout}"
    identity = dict(
        policy=policy,
        layout=layout,
        mode="normal",
        split="holdout",
        seed=seed,
        steps=END,
        n=COUNT,
        sha256=manifest["weights"][policy][seed],
        prompts_sha256=manifest["prompts"],
        rooms_sha256=digest(*cases),
    )
    return folder / f"{key}-normal.npz", folder / f"{key}-boundary.json", cases, identity


def evaluate(args: argparse.Namespace, manifest: dict) -> None:
    """One worker can own a disjoint policy/seed set on its own simulator port."""
    import torch

    from aer.bridge import RemoteFlight
    from aer.evaluate import read_policy
    from aer.physics import Flight

    torch.backends.cuda.matmul.allow_tf32 = True
    package = torch.load(args.assets / "prompts.pt", map_location="cpu", weights_only=True)
    if package["commands"] != prompts():
        raise ValueError("Unexpected prompt order")
    vectors = package["vectors"].to(args.device)
    initial = sample(COUNT, LAYOUTS[0])[1]
    flight = RemoteFlight(initial, args.port) if args.port else Flight(initial)
    try:
        for seed in args.seeds:
            net, _ = read_policy(args.assets / f"{args.policy}-s{seed}.pt", args.device)
            for layout in LAYOUTS:
                log, out, cases, identity = _job(args.root, manifest, args.policy, seed, layout)
                original = _normal(log, identity)
                result = intervene(flight, net, vectors, cases, original)
                _write(out, dict(source=identity, normal_sha256=_sha(log), **result))
                print(seed, args.policy, layout, result["170"], flush=True)
    finally:
        flight.close()


def summarize(root: Path, manifest: dict, seeds: list[int]) -> dict:
    """Sum both policies over the same seeds, room families and deadlines."""
    rows = {}
    output = dict(
        layouts=list(LAYOUTS),
        seeds=seeds,
        hz=HZ,
        hold=HOLD,
        prompts_sha256=manifest["prompts"],
        weights={p: [manifest["weights"][p][s] for s in seeds] for p in POLICIES},
        definitions={
            "normal": "Unmodified flights with learned stopping.",
            "repaint": "Keep the command and change which physical door has that colour.",
            "blank": "Same mean of the twelve training vectors for both commands in a room.",
            "both": "Rooms succeeding on red and blue in a condition.",
            "same_command_both_paints": "Flights successful in both colour assignments.",
            "all_four_rooms": "Rooms succeeding on both commands and both paint assignments.",
            "no_stop": "Diagnostic only. Ten consecutive arrivals before impact, ignoring stop.",
            "no_stop_after_false_stop": "First target hover strictly after a false stop.",
            "pooling": "Counts repeat rooms once per training seed.",
        },
    )
    for p in POLICIES:
        for seed in seeds:
            for layout in LAYOUTS:
                log, path, _, identity = _job(root, manifest, p, seed, layout)
                report = json.loads(path.read_text())
                if report["source"] != identity or report["normal_sha256"] != _sha(log):
                    raise ValueError(f"Stale result at {path}")
                rows[p, seed, layout] = report
    for group in ("prefix_max_abs_error", "blank_pair_max_abs_error"):
        output[group] = {
            k: max(r[group][k] for r in rows.values()) for k in next(iter(rows.values()))[group]
        }
    for t in map(str, TICKS):

        def total(selected_seeds: list[int], layouts: tuple[str, ...], tick: str = t) -> dict:
            totals = {}
            for p in POLICIES:
                records = [rows[p, s, layout][tick] for s in selected_seeds for layout in layouts]
                totals[p] = {k: sum(r[k] for r in records) for k in records[0]}
            return totals

        output[t] = dict(
            pooled=total(seeds, LAYOUTS),
            per_seed={str(s): total([s], LAYOUTS) for s in seeds},
            per_layout={layout: total(seeds, (layout,)) for layout in LAYOUTS},
        )
    return output


if __name__ == "__main__":
    # The audit loads scipy.spatial before Crazyflow starts its local simulator.
    os.environ.setdefault("SCIPY_ARRAY_API", "1")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--policy", choices=POLICIES)
    mode.add_argument("--summarize", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", choices=(0, 1, 2), default=[0, 1, 2])
    parser.add_argument("--port", type=int)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Use distinct seeds")
    assets = _assets(args.assets, list(POLICIES) if args.summarize else [args.policy], args.seeds)
    if args.summarize:
        results = summarize(args.root, assets, args.seeds)
        _write(args.root / "boundary.json", results)
        for tick in map(str, TICKS):
            print(tick, results[tick]["pooled"])
    else:
        evaluate(args, assets)
