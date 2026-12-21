"""Offline waypoint and progress measurements on complete guarded detour flights."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from scale_nav.data import load_benchmark
from scale_nav.geometry import habitat_poses, heading, wrap
from scripts.summarize_room import ROOT, check, digest, fingerprint, read

MANIFEST = ROOT / "assets/detours/cases.json"
VISIBILITY = MANIFEST.with_name("visibility.json")


def norm(x):
    return np.linalg.norm(x, axis=-1)


def diagnose(row, goal, geometry):
    """Each waypoint belongs to the pose *before* the corresponding command."""
    p = np.asarray(row["poses"], dtype=float)
    commands = row["commands"]
    n = len(commands)
    check(n > 0 and p.shape == (n + 1, 4) and np.isfinite(p).all(), "Invalid poses")
    wp = np.array([c["waypoint"] for c in commands])
    delta = np.array([np.subtract(c["issued_action3"], c["base"])[:2] for c in commands])
    check(wp.shape == (n, 2) and np.isfinite([wp, delta]).all(), "Invalid commands")
    correction = norm(delta) > 0.01
    changes = np.flatnonzero(correction)
    points = p[:, :2]
    targets = points[:-1] + np.array(
        [heading(yaw) @ w for yaw, w in zip(p[:-1, 3], wp, strict=True)]
    )
    ray = goal - points[0]
    distance = norm(ray)
    check(abs(distance - geometry["direct_m"]) < 1e-4 and distance > 0, "Wrong reference point")
    axis = ray / distance
    progress = (points - points[0]) @ axis
    entry, exit_ = geometry["entry_m"], geometry["exit_m"]

    diff = targets - goal
    side = np.array([-axis[1], axis[0]])
    body = targets - points[:-1]
    ref = goal - points[:-1]
    # Undefined angular errors are omitted, e.g. exactly at the reference point.
    angle = np.degrees(
        np.abs(wrap(np.arctan2(body[:, 1], body[:, 0]) - np.arctan2(ref[:, 1], ref[:, 0])))
    )
    angle[(norm(ref) < 1e-6) | (norm(body) < 1e-6)] = np.nan
    fields = {
        "error_m": norm(diff),
        "range_abs_m": np.abs(norm(body) - norm(ref)),
        "forward_bias_m": diff @ axis,
        "lateral_abs_m": np.abs(diff @ side),
        "drift_m": norm(targets - targets[0]),
        "bearing_deg": angle,
        "reference_range_m": norm(ref),
    }
    phases = {"start": 0, "last": n - 1}
    if changes.size:
        # Indexing the first correction selects the last observation before it is executed.
        first, last = int(changes[0]), int(changes[-1])
        phases.update(onset=first, intervention=changes, release=last)
        if last + 1 < n:
            phases.update(after=slice(last + 1, min(n, last + 5)))
            phases["before_paired"] = first
            phases["intervention_paired"] = changes
    passed = np.flatnonzero(progress[:-1] >= exit_)
    if passed.size:
        phases["first_beyond_exit"] = int(passed[0])
        later = int(passed[0]) + 4
        if later < n and progress[later] >= exit_:
            phases["one_second_beyond_exit"] = later
    stats = {}
    for key, idx in phases.items():
        stats[key] = {}
        for field, values in fields.items():
            v = values[idx]
            stats[key][field] = float(np.nanmean(v)) if np.isfinite(v).any() else None

    end = progress[-1]
    terminal_band = "before" if end < entry else "along" if end < exit_ else "beyond"
    reason = row["termination"]
    outcome = {"collision": "collision", "max_steps": "timeout", "model_stop": "wrong_stop"}[reason]
    if row["metrics"]["success"]:
        check(reason == "model_stop", "Success without STOP")
        outcome = "success"
    tail = points[-9:]
    return {
        "outcome": outcome,
        "terminal_band": terminal_band,
        "observations": stats,
        "values": {
            "terminal_progress_m": float(end),
            "terminal_range_m": float(norm(goal - points[-1])),
            "tail_net_m": float(norm(tail[-1] - tail[0])),
            "tail_travel_m": float(norm(np.diff(tail, axis=0)).sum()),
            "guard_steps": int(correction.sum()),
            "initial_range_m": float(norm(wp[0])),
        },
        "flags": {
            "ever_beyond_exit": bool(np.max(progress) >= exit_),
            "near_start": bool(norm(points[-1] - points[0]) < 1.75),
            "short_initial": bool(norm(wp[0]) <= 1.7501),
            "stalled": bool(
                n >= 8 and norm(tail[-1] - tail[0]) < 0.25 and np.sum(correction[-8:]) >= 6
            ),
            "guarded": bool(changes.size),
        },
    }


def averages(rows):
    values = {}
    for name in rows[0]:
        present = [r[name] for r in rows if r[name] is not None]
        values[name] = round(float(np.mean(present)), 4) if present else None
    return values


def summarize(rows):
    stages = {}
    for key in sorted({phase for r in rows for phase in r["observations"]}):
        group = [r["observations"][key] for r in rows if key in r["observations"]]
        stages[key] = {"flights": len(group), **averages(group)}
    return {
        "flights": len(rows),
        "terminal_band": dict(Counter(r["terminal_band"] for r in rows)),
        "counts": {k: sum(r["flags"][k] for r in rows) for k in rows[0]["flags"]},
        "means": averages([r["values"] for r in rows]),
        "phases": stages,
    }


def collect(folders, policies, source, probe=None):
    """Use explicit policy names to keep different experiments in a folder separate."""
    cases = read(MANIFEST)
    visibility = read(VISIBILITY)
    check([c["id"] for c in cases] == [v["id"] for v in visibility], "Visibility list mismatch")
    targets = {(t["scene_id"], t["episode_id"]): t for t in load_benchmark(source)["episodes"]}
    checksum = digest(MANIFEST)
    bindings = {}
    flights = []
    for c, v in zip(cases, visibility, strict=True):
        task = targets[c["scene"], c["episode"]]
        goal = np.array(task["goal_xyz"])[[0, 2]] * [1, -1]
        start = habitat_poses(c["start_xyz"], c["start_quat_wxyz"])
        start[2] = task["cam_height_m"]
        pairing = None
        for policy in policies:
            matches = [d / (c["id"] + "__" + policy + ".json") for d in folders]
            files = [f for f in matches if f.is_file()]
            check(len(files) == 1, f"Missing or duplicate flight {c['id']}, {policy}")
            r = read(files[0])
            b = r["binding"]
            check(
                r["scene"] == c["scene"]
                and r["episode"] == c["id"]
                and r["policy"] == policy
                and r["instruction"] == task["instruction"]
                and r["cases_sha256"] == checksum
                and r["mode"] == "state_dynamics"
                and r["steps"] == len(r["commands"])
                and not b["direct"]
                and b["planner"] == "tof"
                and bindings.setdefault(policy, b) == b,
                f"Unmatched guarded flight {files[0]}",
            )
            pose = r["poses"][0]
            check(np.allclose(pose, start, atol=1e-5, rtol=0), "Wrong initial pose")
            pair = (pose, r["seed"])
            check(pairing is None or pair == pairing, "Unmatched starts")
            pairing = pair
            flights.append(
                {
                    "id": c["id"],
                    "scene": c["scene"],
                    "start": fingerprint([r["instruction"], *pair, r["floor_y_m"]]),
                    "seed": b["seed"],
                    **({"reached": probe(r, c, task)} if probe else {}),
                    "policy": policy,
                    "visible": v["visible"],
                    **diagnose(r, goal, c["geometry"]),
                }
            )
    check(len({b["seed"] for b in bindings.values()}) == len(policies), "Use one policy per seed")
    for key in ("upper", "controller", "tracker", "tof_sha256", "text_sha256"):
        check(len({b[key] for b in bindings.values()}) == 1, f"Mixed settings for {key}")
    check(len({b.get("fusion") for b in bindings.values()}) == 1, "Mixed waypoint fusion")
    result = {
        "cases_sha256": checksum,
        "visibility_sha256": digest(VISIBILITY),
        "policies": bindings,
    }
    for label, rows in (("all", flights), ("visible", [r for r in flights if r["visible"]])):
        result[label] = {
            key: summarize([r for r in rows if r["outcome"] == key])
            for key in sorted({r["outcome"] for r in rows})
        }
    return result, flights


def semantic_probe(data, source):
    """If local licensed assets exist, score each actual policy decision with the official contract."""
    from awm.habitat_extensions.benchmark import prepare_episode

    from scale_nav.data import prepare_task, verify_file
    from scale_nav.navmesh import NavMesh
    from scripts.image_goal_reach import opportunities, stop_here

    assets = load_benchmark(source)["assets"]
    tasks = {}

    def probe(r, c, target):
        if c["id"] not in tasks:
            scene = c["scene"]
            t = {
                **target,
                "start_xyz": c["start_xyz"],
                "start_quat_wxyz": c["start_quat_wxyz"],
                "episode_id": c["id"],
            }
            labels = data / "labels" / (scene + ".json")
            verify_file(labels, assets[scene]["labels.json"])
            task = prepare_episode(prepare_task(t, labels), "habitatgs_ln")
            mesh = None
            if task["target_mode"] == "doorway":
                nav = data / "navmeshes" / (scene + ".navmesh")
                verify_file(nav, assets[scene]["navmesh"])
                mesh = NavMesh(nav)
            tasks[c["id"]] = task, mesh
        task, mesh = tasks[c["id"]]

        def hit(i):
            return stop_here(r["poses"][i], r["floor_y_m"], task, mesh)

        info = opportunities(r["steps"], r["termination"], hit)
        check(
            not info["start_success"]
            and r["metrics"]["success"]
            == (r["termination"] == "model_stop" and info["last_legal_success"]),
            "Unmatched semantic contract",
        )
        return info["decision_only_no_start_success"]

    return probe


def event_counts(pairs, event):
    a = sum(event(x) for x, _ in pairs)
    b = sum(event(y) for _, y in pairs)
    both = sum(event(x) and event(y) for x, y in pairs)
    return {"a": a, "b": b, "both": both, "a_only": a - both, "b_only": b - both}


def common_observations(pairs, stage):
    """Each policy crosses at its own time. Only compare metrics on joint support."""
    matched = [
        (x, y) for x, y in pairs if stage in x["observations"] and stage in y["observations"]
    ]
    result = {"flights": len(matched)}
    for key in ("bearing_deg", "range_abs_m", "error_m", "reference_range_m"):
        rows = [
            (x["scene"], x["observations"][stage][key], y["observations"][stage][key])
            for x, y in matched
        ]
        rows = [(s, a, b) for s, a, b in rows if a is not None and b is not None]
        if not rows:
            continue
        scene, a, b = zip(*rows, strict=True)
        values = np.array([a, b])
        delta = values[0] - values[1]
        rooms = np.array(scene)
        names = np.unique(rooms)
        n = len(names)
        summary = {
            "n": len(rows),
            "rooms": n,
            "a": round(float(np.mean(a)), 4),
            "b": round(float(np.mean(b)), 4),
            "delta": round(float(delta.mean()), 4),
        }
        if n > 1:
            design = (names[:, None] == rooms).astype(float)
            weights = np.random.default_rng(231).multinomial(n, np.ones(n) / n, 10000)
            means = (weights @ (design @ delta)) / (weights @ design.sum(1))
            summary["ci95"] = np.percentile(means, [2.5, 97.5]).round(4).tolist()
        result[key] = summary
    return result


def paired_summary(first, second):
    pairs = list(zip(first, second, strict=True))
    for x, y in pairs:
        check(
            x["start"] == y["start"]
            and x["seed"] == y["seed"]
            and x["id"] == y["id"]
            and x["visible"] == y["visible"],
            "Mismatched evaluation pair",
        )
    crossed = [
        (x, y)
        for x, y in pairs
        if x["flags"]["ever_beyond_exit"] and y["flags"]["ever_beyond_exit"]
    ]
    counts = {
        "flights": len(pairs),
        "crossed": event_counts(pairs, lambda r: r["flags"]["ever_beyond_exit"]),
        "success": event_counts(pairs, lambda r: r["outcome"] == "success"),
        "stalled": event_counts(pairs, lambda r: r["flags"]["stalled"]),
        "crossed_success": event_counts(crossed, lambda r: r["outcome"] == "success"),
        "at_exit": common_observations(crossed, "first_beyond_exit"),
        "one_second": common_observations(crossed, "one_second_beyond_exit"),
    }
    if pairs and "reached" in pairs[0][0]:
        counts["reached"] = event_counts(pairs, lambda r: r["reached"])
        counts["crossed_reached"] = event_counts(crossed, lambda r: r["reached"])
    return counts


def compare_prefixes(folders, pairs, source, data=None):
    probe = semantic_probe(data, source) if data else None
    methods = {}
    sessions = {}
    groups = {}
    for name in sorted({label for pair in pairs for label in pair}):
        # The original detour protocol named training seed 1 without its suffix.
        prefix = {"short-jepa": "short", "short-bc": "bc"}.get(name)
        policies = (
            [prefix + "0", prefix, prefix + "2"] if prefix else [f"{name}{i}" for i in range(3)]
        )
        summary, rows = collect(folders, policies, source, probe)
        bindings = [summary["policies"][p] for p in policies]
        check([b["seed"] for b in bindings] == [0, 1, 2], "Expected a 0, 1, 2 seed triple")
        for b in bindings:
            for k in ("controller", "tracker", "tof_sha256", "text_sha256"):
                check(sessions.setdefault(k, b[k]) == b[k], f"Unmatched pair setting {k}")
        methods[name] = {
            "upper": bindings[0]["upper"],
            "fusion": bindings[0].get("fusion", "legacy"),
            "checkpoints": [b["checkpoint_sha256"] for b in bindings],
        }
        groups[name] = rows
    result = {
        "cases_sha256": digest(MANIFEST),
        "visibility_sha256": digest(VISIBILITY),
        "methods": methods,
        **sessions,
        "all": {},
        "visible": {},
    }
    for a, b in pairs:
        key = f"{a} vs {b}"
        check(a != b and key not in result["all"], "Duplicate comparison")
        result["all"][key] = paired_summary(groups[a], groups[b])
        result["visible"][key] = paired_summary(
            *([r for r in groups[m] if r["visible"]] for m in (a, b))
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flights", type=Path, nargs="+", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--policies", nargs="+")
    mode.add_argument(
        "--pair",
        nargs=2,
        metavar=("A", "B"),
        action="append",
        help="Compare prefixes A and B, suffixes 0/1/2. Repeat to include more comparisons.",
    )
    parser.add_argument(
        "--data",
        type=Path,
        help="For --pair, score legal STOP opportunities using labels and meshes in the InteriorGS directory.",
    )
    parser.add_argument("--source", type=Path, default=Path("/nav/refs/ScaleNav"))
    parser.add_argument("--output", type=Path, help="Save statistics and per-flight details")
    args = parser.parse_args()
    if args.pair:
        result = compare_prefixes(args.flights, args.pair, args.source, args.data)
        output = result
    else:
        if args.data:
            parser.error("--data requires --pair")
        result, flights = collect(args.flights, args.policies, args.source)
        output = {**result, "flights": flights}
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(json.dumps(output, separators=(",", ":"), allow_nan=False) + "\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
