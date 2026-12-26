"""Offline paired flight comparisons, stratified by split and sampled by room.

Each --runs NAME=DIR contains only <task-id>.json files from loops.evaluate.
The first name sets the direction of all paired differences. Omitting --panels
allows identical subsets, never an intersection of mismatched runs. Consistency
checks do not replace a physics replay or independent semantic re-scoring.
by_center re-scores the same final STOP with the vehicle centre in place
of the ScaleNav capsule, leaving the doorway contract and trajectories intact.

Rates are fractions, differences ending in _pp are percentage points. The
episode slices overlap. pairs.no_side_cue excludes both episodes if either
instruction gives a direction. logs_sha256 hashes concatenated binary SHA-256
digests in filename order, including measured inference timings. ids_sha256
hashes sorted UTF-8 IDs separated by newlines, without a trailing newline.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from aer_pear.control import Motion, should_stop
from scale_nav.geometry import habitat_poses, realized, wrap
from scale_nav.rollout import LIMITS

PANELS = ("train", "val", "novel", "test")
ENDS = ("model_stop", "max_steps", "turn_limit", "collision")


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _number(x):
    return type(x) in (float, int) and np.isfinite(x)


def _array(data, shape):
    a = np.asarray(data)
    _check(a.shape == shape and a.dtype.kind in "fiu" and np.isfinite(a).all(), "Bad array")
    return a.astype(float)


def _hash(data):
    return hashlib.sha256(data).hexdigest()


def _digest(x):
    return isinstance(x, str) and re.fullmatch("[0-9a-f]{64}", x)


def _tasks(rows):
    tasks, owners, pairs = {}, {}, defaultdict(list)
    for row in rows:
        key, scene, split = row["id"], row["scene_id"], row["split"]
        _check(key and key not in tasks, f"Duplicate or empty id {key}")
        _check(
            scene and split in PANELS and owners.setdefault(scene, split) == split,
            f"Invalid split or room leakage: {scene}",
        )
        _check(
            all(type(row[k]) is bool for k in ("straight", "strict", "blocked", "side_cue"))
            and (not row["strict"] or row["blocked"]),
            f"Invalid slice flags: {key}",
        )
        if row["pair"] is not None:
            pairs[row["pair"]].append(row)
        tasks[key] = row
    same = (
        "scene_id",
        "start_xyz",
        "start_quat_wxyz",
        "cam_height_m",
        "cam_forward_m",
        "cam_pitch_deg",
        "hfov_deg",
    )
    for key, group in pairs.items():
        _check(key and len(group) == 2, f"Invalid manifest pair: {key}")
        a, b = group
        _check(
            all(a[k] == b[k] for k in same)
            and a["instruction"] != b["instruction"]
            and a["target_instance_id"] != b["target_instance_id"]
            and a["goal_xyz"] != b["goal_xyz"],
            f"Inconsistent paired goals: {key}",
        )
    return tasks


def _duration(code):
    # Block duration is independent of measured clearance and odometry.
    motion = Motion(code, guard=False)
    while motion.command(np.zeros((4, 8, 8))) is not None:
        motion.observe(np.zeros(3))
    return motion.ticks


_TICKS = tuple(map(_duration, range(10)))


def _turns(turns, n, end, cfg, poses):
    limit, batch = cfg["limit"], cfg["batch"]
    cm = cfg.get("stop_cm", 0)
    _check(type(cm) is int and cm in (0, 10, 30, 60, 125), "Unknown STOP threshold")
    _check(
        type(limit) is int
        and type(batch) is int
        and batch > 0
        and 0 < len(turns) <= limit
        and (end != "turn_limit" or len(turns) == limit),
        "Bad turn count or batch config",
    )
    _check(turns[0]["start"] == 0, "Missing start")
    for i, t in enumerate(turns):
        code, start, ms, p = t["code"], t["start"], t["latency_ms"], t["stop_prob"]
        last = i + 1 == len(turns)
        ticks = (n if last else turns[i + 1]["start"]) - start
        cut = last and end in ("collision", "max_steps")
        _check(
            type(code) is int
            and 0 <= code <= 9
            and type(start) is int
            and (code == 0) == (last and end == "model_stop")
            and (0 < ticks <= _TICKS[code] if cut else ticks == _TICKS[code]),
            "Invalid turn",
        )
        _check(
            type(t["batch"]) is int and 0 < t["batch"] <= batch and _number(ms) and ms >= 0,
            "Bad decision latency or batch",
        )
        a = _array(t["probs"], (10,))
        raw = int(a.argmax())
        expected = raw
        if cm:
            _check(t["selected"] == raw, "Wrong pre-intervention action")
            if i:
                prev = turns[i - 1]
                f, r, _ = realized(np.asarray(poses[prev["start"]]), np.asarray(poses[start]))
                state = {
                    "flight": {"move": prev["code"]},
                    "odometry": {"forward_cm": round(f * 100), "right_cm": round(r * 100)},
                }
                if should_stop(state, p, cm, 0):
                    expected = 0
        _check(
            _number(p)
            and p == a[0]
            and np.min(a) >= 0
            and np.max(a) <= 1
            and abs(a.sum() - 1) < 1e-5
            and code == expected,
            "Invalid greedy probabilities",
        )


def _trajectory(f, task, n, end):
    poses = _array(f["poses"], (n + 1, 4))
    start = habitat_poses(task["start_xyz"], task["start_quat_wxyz"])
    start[2] += task["cam_height_m"] - f["floor_y_m"]
    _check(
        np.linalg.norm(start[:3] - poses[0, :3]) < 1e-4
        and abs(wrap(start[3] - poses[0, 3])) < 1e-4,
        "Wrong initial pose",
    )
    elapsed = n / 4
    if n:
        commands = f["commands"]
        issued = _array([c["issued_action3"] for c in commands], (n, 3))
        actual = _array([c["realized_delta3"] for c in commands], (n, 3))
        c, s = np.cos(poses[:-1, 3]), np.sin(poses[:-1, 3])
        dx, dy, _, da = np.diff(poses, axis=0).T
        expected = np.column_stack((c * dx + s * dy, s * dx - c * dy, wrap(-da)))
        _check(
            np.all(abs(issued) <= LIMITS + 1e-7) and np.max(abs(actual - expected)) < 1e-6,
            "Invalid command or measured delta",
        )
        for i, cmd in enumerate(commands):
            tick, frac = cmd["collision_tick"], cmd["collision_tick_fraction"]
            if end == "collision" and i == n - 1:
                _check(
                    type(tick) is int and 1 <= tick <= 125 and _number(frac) and 0 <= frac <= 1,
                    "Invalid collision",
                )
                elapsed = (n - 1) / 4 + (tick - 1 + frac) / 500
            else:
                _check(tick is None and frac is None, "Unexpected collision")
    _check(_number(f["elapsed_s"]) and abs(f["elapsed_s"] - elapsed) < 1e-7, "Invalid time")
    length = f["path_length_m"]
    chords = np.linalg.norm(np.diff(poses[:, :2], axis=0), axis=1).sum()
    _check(
        _number(length) and length >= 0 and length + 1e-6 >= chords and (n or length == 0),
        "Invalid path length",
    )


@dataclass
class Result:
    success: bool
    center_success: bool
    spl: float
    end: str
    path: float
    steps: int
    seconds: float
    first: int
    times: list
    batches: list


def _record(record, task):
    f, turns = record["flight"], record["turns"]
    n, end = len(f["commands"]), f["termination"]
    _check(
        record["id"] == f["case_id"] == task["id"] and f["scene"] == task["scene_id"],
        "Flight identity mismatch",
    )
    _check(
        end in ENDS
        and n <= 100
        and (n == 100 or end != "max_steps")
        and (n < 100 or end in ("max_steps", "collision")),
        "Invalid termination",
    )
    _turns(turns, n, end, record["config"], f["poses"])
    _trajectory(f, task, n, end)
    m = f["metrics"]
    ref, final, sem = m["reference_distance_m"], m["final_distance_m"], m["semantic"]
    _check(
        _number(ref)
        and ref > 0
        and abs(ref - task["geodesic_m"]) < 0.002
        and _number(final)
        and final >= 0,
        "Reference or final distance mismatch",
    )
    door = task["target_mode"] == "doorway"
    dist = sem["point_distance_m" if door else "robot_footprint_distance_m"]
    radius = sem["point_radius_m" if door else "target_footprint_max_distance_m"]
    _check(
        _number(dist)
        and dist >= 0
        and radius == 1.25
        and sem["target_mode"] == ("doorway" if door else "object")
        and (not door or dist == final)
        and sem["contract_success"] is (dist < radius if door else dist <= radius),
        "Goal contract mismatch",
    )
    ok = end == "model_stop" and sem["contract_success"]
    center_ok = ok
    if not door:
        center = sem["agent_center_to_target_footprint_distance_m"]
        # The oriented ScaleNav capsule encloses a 25 cm disc and fits in
        # a 43 cm disc. Allow the scorer's tolerance at polygon boundaries.
        _check(
            sem["robot_footprint_body_radius_m"] == 0.25
            and sem["robot_footprint_body_offset_m"] == 0.18
            and _number(center)
            and center >= 0
            and center - 0.43 - 2e-6 <= dist <= max(0, center - 0.25) + 2e-6,
            "Inconsistent capsule and centre distances",
        )
        center_ok = end == "model_stop" and center <= radius
    path = f["path_length_m"]
    spl = float(ok) * ref / max(ref, path)
    _check(
        m["success"] is ok and _number(m["spl"]) and abs(spl - m["spl"]) < 1e-7,
        "Success or SPL mismatch",
    )
    return Result(
        ok,
        center_ok,
        spl,
        end,
        path,
        n,
        f["elapsed_s"],
        turns[0]["code"],
        [t["latency_ms"] for t in turns],
        [t["batch"] for t in turns],
    )


def _load(path, tasks, digest, images):
    results = {}
    hashes = hashlib.sha256()
    meta = None
    files = sorted(Path(path).glob("*.json"))
    _check(files and not any(Path(path).glob("*.tmp")), f"Empty or unfinished run: {path}")
    for file in files:
        try:
            raw = file.read_bytes()
            hashes.update(hashlib.sha256(raw).digest())
            r = json.loads(raw)
            key = file.stem
            _check(key in tasks, "Unknown task")
            info = {k: r[k] for k in ("model", "config", "tasks_sha256", "checkpoint_sha256")}
            if meta is None:
                meta = info
                ck = info["checkpoint_sha256"]
                _check(
                    isinstance(info["model"], str)
                    and info["model"]
                    and info["tasks_sha256"] == digest
                    and (ck is None or _digest(ck)),
                    "Invalid run metadata or task digest",
                )
            _check(
                json.dumps(info, sort_keys=True, allow_nan=False)
                == json.dumps(meta, sort_keys=True),
                "Mixed run metadata",
            )
            image = r["initial_sha256"]
            pair = tasks[key]["pair"]
            group = ("pair", pair) if pair else ("id", key)
            _check(
                _digest(image) and images.setdefault(group, image) == image,
                "Different initial images",
            )
            results[key] = _record(r, tasks[key])
        except (KeyError, TypeError, IndexError, ValueError) as e:
            raise ValueError(f"{file}: {e}") from e
    return results, dict(meta, logs_sha256=hashes.hexdigest())


def _r(x):
    return round(float(x), 6)


def _summary(rows):
    ends = Counter(r.end for r in rows)
    ms = [t for r in rows for t in r.times]
    return {
        "termination": {k: ends[k] for k in ENDS},
        "false_stops": ends["model_stop"] - sum(r.success for r in rows),
        "mean_path_m": _r(np.mean([r.path for r in rows])),
        "mean_steps": _r(np.mean([r.steps for r in rows])),
        "mean_turns": _r(len(ms) / len(rows)),
        "mean_elapsed_s": _r(np.mean([r.seconds for r in rows])),
        "latency_ms": {
            "n": len(ms),
            "mean": _r(np.mean(ms)),
            "p50": _r(np.median(ms)),
            "p95": _r(np.quantile(ms, 0.95)),
            "max": _r(max(ms)),
            "mean_batch": _r(np.mean([b for r in rows for b in r.batches])),
        },
    }


def _compare(group, labels, rooms, draws, seed):
    """Cluster bootstrap. A sampled room contributes all its episodes each time drawn."""
    out = {"n": len(rooms), "rooms": len(set(rooms))}
    if not rooms:
        return out
    primary = next(iter(group))
    a = group[primary]
    scores, delta = {}, {}
    _, idx, counts = np.unique(rooms, return_inverse=True, return_counts=True)
    k = len(counts)
    if k >= 2 and len(group) > 1:
        weights = np.random.default_rng(seed).multinomial(k, np.full(k, 1 / k), size=draws)
        sizes = (weights @ counts)[:, None]
    for name, b in group.items():
        scores[name] = {key: _r(val) for key, val in zip(labels, b.mean(axis=0), strict=True)}
        if name == primary:
            continue
        diff = (a - b) * np.array([100 if label.endswith("_rate") else 1 for label in labels])
        ci = None
        if k >= 2:
            totals = np.zeros((k, len(labels)))
            np.add.at(totals, idx, diff)
            ci = np.quantile((weights @ totals) / sizes, [0.025, 0.975], axis=0).T
        change = {}
        for j, label in enumerate(labels):
            key = label.replace("_rate", "_pp")
            change[key] = {
                "diff": _r(diff[:, j].mean()),
                "ci95": None if ci is None else list(map(_r, ci[j])),
            }
        delta[name] = change
    return dict(out, scores=scores, delta=delta)


def _episodes(ids, tasks, runs, draws, seed, full=False):
    values = {key: [run[i] for i in ids] for key, run in runs.items()}
    a = {
        k: np.array([(r.success, r.spl, r.end == "collision") for r in rows])
        for k, rows in values.items()
    }
    report = _compare(
        a,
        ("success_rate", "spl", "collision_rate"),
        [tasks[i]["scene_id"] for i in ids],
        draws,
        seed,
    )
    if not full:
        return report
    center = _compare(
        {k: np.array([[r.center_success] for r in rows], float) for k, rows in values.items()},
        ("success_rate",),
        [tasks[i]["scene_id"] for i in ids],
        draws,
        seed,
    )
    center["doorways"] = sum(tasks[i]["target_mode"] == "doorway" for i in ids)
    center["radius_m"] = 1.25
    report["by_center"] = center
    first = next(iter(values.values()))
    for k, rows in values.items():
        original = sum(r.success for r in rows)
        count = sum(r.center_success for r in rows)
        center["scores"][k].update(
            original_successes=original,
            successes=count,
            lost=original - count,
            lost_pp=_r(100 * (original - count) / len(rows)),
        )
        report["scores"][k].update(_summary(rows), successes=original)
        if k in report["delta"]:
            counts = np.bincount(
                [2 * x.success + y.success for x, y in zip(first, rows, strict=True)], minlength=4
            )
            report["delta"][k]["outcomes"] = dict(
                zip(
                    ("neither", "baseline_only", "primary_only", "both"),
                    counts.tolist(),
                    strict=True,
                )
            )
            report["delta"][k]["different_first"] = sum(
                x.first != y.first for x, y in zip(first, rows, strict=True)
            )
    return report


def _pairs(groups, tasks, runs, draws, seed):
    flags = {
        k: np.array(
            [
                (
                    run[i].success and run[j].success,
                    run[i].first != run[j].first,
                    run[i].success != run[j].success,
                )
                for i, j in groups
            ],
            float,
        )
        for k, run in runs.items()
    }
    report = _compare(
        flags,
        ("both_rate", "different_first_rate", "only_one_rate"),
        [tasks[i]["scene_id"] for i, _ in groups],
        draws,
        seed,
    )
    if groups:
        for k, data in flags.items():
            both, diff, one = data.sum(axis=0).astype(int).tolist()
            report["scores"][k].update(
                both=both, only_one=one, neither=len(groups) - both - one, different_first=diff
            )
    return report


def build_report(tasks_path, paths, panels=None, *, draws=20000, seed=231, pairs_only=False):
    """Return matched, task-weighted scores. Latency is whole-batch wall time per decision."""
    _check(paths and draws > 0 and seed >= 0, "Expected runs, positive draws and nonnegative seed")
    raw = Path(tasks_path).read_bytes()
    digest = _hash(raw)
    tasks = _tasks(json.loads(raw))
    ids = None
    if panels is not None:
        _check(
            panels
            and len(panels) == len(set(panels))
            and set(panels) <= {r["split"] for r in tasks.values()},
            "Unknown, empty or duplicate panels",
        )
        ids = {k for k, r in tasks.items() if r["split"] in panels}
    all_ids = ids
    if pairs_only:
        _check(all_ids is not None, "Specify complete --panels to select all pairs")
        ids = {k for k in all_ids if tasks[k]["pair"]}
        _check(ids, "No paired cases on these panels")
    metadata, runs, images = {}, {}, {}
    for name, path in paths.items():
        results, metadata[name] = _load(path, tasks, digest, images)
        if pairs_only and results.keys() == all_ids:
            results = {k: v for k, v in results.items() if k in ids}
        if ids is None:
            ids = set(results)
        _check(
            ids == results.keys(),
            f"{name}: ID set mismatch, missing {len(ids - results.keys())}, "
            f"extra {len(results.keys() - ids)}",
        )
        runs[name] = results
    splits = {}
    for split in PANELS:
        panel = {k for k, r in tasks.items() if r["split"] == split}
        chosen = sorted(ids & panel)
        if not chosen:
            continue
        data = _episodes(chosen, tasks, runs, draws, seed, full=True)
        data.update(
            total=len(panel),
            complete=len(chosen) == len(panel),
            ids_sha256=_hash("\n".join(chosen).encode()),
        )
        slices, paired = defaultdict(list), defaultdict(list)
        rooms, modes = defaultdict(list), defaultdict(list)
        for key in chosen:
            row = tasks[key]
            rooms[row["scene_id"]].append(key)
            modes[row["target_mode"]].append(key)
            slices["straight" if row["straight"] else "not_straight"].append(key)
            for col in ("blocked", "strict", "pair"):
                if row[col]:
                    slices[col].append(key)
            if row["strict"] and not row["straight"]:
                slices["strict_not_straight"].append(key)
            if not row["side_cue"]:
                slices["no_side_cue"].append(key)
            if row["pair"]:
                paired[row["pair"]].append(key)
        data["slices"] = {
            k: _episodes(slices[k], tasks, runs, draws, seed)
            for k in (
                "straight",
                "not_straight",
                "blocked",
                "strict",
                "strict_not_straight",
                "pair",
                "no_side_cue",
            )
        }
        data["by_mode"] = {
            mode: _episodes(subset, tasks, runs, draws, seed)
            for mode, subset in sorted(modes.items())
        }
        data["by_room"] = {
            room: {
                "n": len(subset),
                "successes": {
                    name: sum(run[key].success for key in subset) for name, run in runs.items()
                },
            }
            for room, subset in sorted(rooms.items())
        }
        groups = [g for g in paired.values() if len(g) == 2]
        plain = [g for g in groups if all(not tasks[i]["side_cue"] for i in g)]
        data["pairs"] = {
            "incomplete": len(paired) - len(groups),
            "all": _pairs(groups, tasks, runs, draws, seed),
            "no_side_cue": _pairs(plain, tasks, runs, draws, seed),
        }
        splits[split] = data
    return {
        "primary": next(iter(paths)),
        "runs": metadata,
        "bootstrap": {
            "method": "paired_room_percentile",
            "draws": draws,
            "seed": seed,
            "confidence": 0.95,
            "min_rooms": 2,
        },
        "latency": "whole batch wall time per task-turn",
        "splits": splits,
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tasks", required=True, type=Path)
    p.add_argument("--runs", required=True, nargs="+", metavar="NAME=DIR")
    p.add_argument("--panels", nargs="+", choices=PANELS)
    p.add_argument(
        "--pairs-only",
        action="store_true",
        help="Accept complete panels or all paired IDs on those panels. Never select a run-dependent subset.",
    )
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--draws", default=20000, type=int)
    p.add_argument("--seed", default=231, type=int)
    a = p.parse_args(argv)
    paths = {}
    for arg in a.runs:
        name, _, path = arg.partition("=")
        if not name or not path or name in paths:
            p.error("Expected unique NAME=DIR")
        paths[name] = Path(path).resolve()
    if a.out.resolve() == a.tasks.resolve() or a.out.resolve().parent in paths.values():
        p.error("Write --out outside the input files and run directories")
    report = build_report(
        a.tasks, paths, a.panels, draws=a.draws, seed=a.seed, pairs_only=a.pairs_only
    )
    data = json.dumps(report, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(data + "\n", encoding="utf-8")
    for split, s in report["splits"].items():
        print(f"{split} {s['n']}/{s['total']} in {s['rooms']} rooms")
        for name, x in s["scores"].items():
            print(
                f"  {name}: SR {x['success_rate']:.2%}, SPL {x['spl']:.4f}, "
                f"collision {x['collision_rate']:.2%}"
            )
        for name, d in s["delta"].items():
            print(f"  {report['primary']} - {name} SR (pp): {d['success_pp']}")


if __name__ == "__main__":
    main()
