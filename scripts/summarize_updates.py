"""Audit upper training traces and full sensor-in-the-loop rollouts for the recovery study."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from scale_nav.data import load_benchmark
from scale_nav.teacher import episode_seed
from scripts.metric_suite import UPDATED_REPLAY, UPDATES, deployment, upper_folder
from scripts.summarize_metric import check_epoch, outcomes
from scripts.summarize_transition import compare, metrics
from scripts.summarize_waypoint import SEEDS, lines, load, load_trials
from scripts.verify_metric import check

BASE = {"recovery": ("centered", "escape-risk-jepa", "carry")}
FILES = {
    "escape-risk-jepa": "transition-recovery",
    "horizon-margin": "transition-guard",
    "horizon-base-static": "transition-progress-static",
    "horizon-base": "transition-progress",
    "bypass-margin": "transition-bypass",
    "bypass-fit": "transition-flight-bypass",
    "bypass-fit-bc": "supervised-flight-bypass",
    "guard-margin-bc": "supervised-guard",
}
REFERENCE = {
    "bypass": ["sector", "progress"],
    "guard": ["recovery"],
    "safety": ["guard"],
    "envelope": ["safety"],
    "horizon": ["recovery", "safety"],
    "sector": [
        "horizon",
        "sector-local",
        "sector-upper",
        "sector-bc",
        "sector-static",
        "recovery",
        "envelope",
    ],
    "progress": [
        "sector",
        "sector-local",
        "envelope",
        "recovery",
        "progress-static",
        "progress-upper",
    ],
    "lead": ["sector"],
    "lead-local": ["sector-local", "lead"],
    "lead-sig": ["sig-local", "lead-local"],
    "forecast": ["copy", "progress", "recovery", "forecast-zero"],
    "refit-one": ["forecast", "one-zero", "copy"],
    "refit-recursive": ["forecast", "recursive-zero", "refit-one", "copy"],
    "copy-static": ["copy", "progress-static", "sig-static", "copy-static-bc", "recovery"],
    "copy-static-bc": ["copy-bc"],
    "copy-static-sig": ["copy-static", "sig-static", "copy-sig", "copy-static-sig-bc", "recovery"],
    "sig-forecast": ["sig-forecast-zero", "copy-sig", "sig-progress", "forecast"],
    "sig-static-bc": ["sig-bc"],
    "copy": ["progress", "copy-bc", "recovery"],
    "copy-bc": ["progress-upper"],
    "copy-sig": ["sig-progress", "copy"],
    "gate": ["horizon"],
    "range": ["gate", "horizon", "sector"],
    "close": ["sector", "horizon", "recovery"],
    "sector-local": ["sector-bc", "recovery"],
    "progress-static": ["sector-local", "recovery", "sector-static"],
    "sig-static": ["progress-static", "sig-progress", "recovery", "sig-static-bc"],
    "sig-progress": ["progress", "sig", "sig-local", "recovery"],
    "sig-local": ["sector-local", "sig"],
    "flight": ["flight-bc", "sector", "sector-local"],
    "sig": ["sector", "sig-bc"],
    "relocalize": ["sector", "relocalize-views", "relocalize-bc", "recovery"],
    "relocalize-views": ["sector"],
    "relocalize-bc": ["sector-upper"],
}
HOME = Path(__file__).resolve().parents[1]


def check_training(root, names):
    selected, configs = {}, {}
    views = None
    for model in names:
        adapted = model.startswith("adapt/")
        column = model.startswith("column")
        bc = model.endswith("bc")
        rounds = 4 if adapted else 10 if column else 8
        selected[model], configs[model] = [], []
        for seed in [0] if column else SEEDS:
            folder = upper_folder(root, model) / f"wp-{seed}"
            cfg = load(folder / "config.json")
            epochs = list(lines(folder / "metrics.jsonl"))
            pick = load(folder / "selected.json")
            kind = "metric_bc" if bc else "metric_jepa"
            if (
                cfg["kind"] != kind
                or not all(cfg[x] for x in ("centered", "dual", "compass"))
                or cfg["seed"] != seed
                or cfg["batch"] != 192
                or cfg["steps"] != 472 * rounds
                or cfg["epochs"] != rounds
                or len(epochs) != rounds + int(adapted)
                or bool(cfg.get("columns")) != column
                or bool(cfg.get("siglip_text")) != model.startswith("sig-")
            ):
                raise ValueError(f"Wrong training configuration for {folder}")
            if adapted:
                base = "center-bc" if bc else "centered"
                parent = selected[base][seed]
                views = views or cfg["views"]
                if (
                    cfg["parent"] != parent["sha256"]
                    or cfg["adaptation"] != model.split("/")[1]
                    or cfg["views"] != views
                    or len(views) != 64
                ):
                    raise ValueError("Wrong parent or modified recovery views")
                np.testing.assert_allclose(
                    epochs[0]["val"]["on_path"], parent["val"]["selection"], atol=1e-5
                )
            if bc and not adapted:
                ref = {"column-bc": "column", "sig-bc": "sig-center", "center-bc": "centered"}[
                    model
                ]
                if cfg != {**configs[ref][seed], "kind": kind}:
                    raise ValueError("Unmatched supervised budget")
            for j, e in enumerate(epochs, int(not adapted)):
                if (e["seed"], e["step"], e["epoch"]) != (seed, 472 * j, j):
                    raise ValueError("Incomplete training trace")
                val = e["val"]
                score = (
                    0.5 * val["mean_error_m"]
                    + 0.3 * val["start_error_m"]
                    + 0.2 * val["near_error_m"]
                )
                if adapted:
                    np.testing.assert_allclose(score, val["on_path"], atol=1e-5)
                    score = 0.5 * score + 0.2 * val["realigned_start_m"] + 0.3 * val["off_path_m"]
                    if j:
                        loss, base_loss, target, physical = e["losses"]
                        weight = 1.5 if model == "adapt/jepa" else 0.0
                        np.testing.assert_allclose(
                            loss, base_loss + 0.85 * target + weight * physical, atol=1e-5
                        )
                else:
                    check_epoch(e["train"], bc)
                np.testing.assert_allclose(score, val["selection"], atol=1e-5)
            best = min(epochs, key=lambda e: e["val"]["selection"])
            v = pick["val"]
            if (
                (pick["seed"], pick["epoch"]) != (seed, best["epoch"])
                or (v["episodes"], v["frames"], v["pairs"]) != (140, 5614, 5474)
                or len(pick["sha256"]) != 64
                or not np.isfinite(list(v.values())).all()
            ):
                raise ValueError("Incorrect validation selection")
            np.testing.assert_allclose(v["selection"], best["val"]["selection"], atol=1e-5)
            if (folder / "best.pt").exists():
                check(folder / "best.pt", pick["sha256"])
            configs[model].append(cfg)
            selected[model].append(pick)
    return selected, configs


def deployment_contrasts():
    for role in ("single", "ensemble"):
        for name in (
            "sector",
            "sig",
            "copy",
            "progress",
            "sig-static",
            "copy-static",
            "copy-static-sig",
        ):
            normal = "deploy-progress" if name == "progress" else name + "-export"
            if "noise-" + name in UPDATED_REPLAY:
                yield name + " " + role + " noise minus clean", "noise-" + name, normal, role
            yield name + " " + role + " vs shuffled", normal, name + "-shuffle", role
        for a, b in [
            ("copy-export", "deploy-progress"),
            ("copy-static-export", "copy-export"),
            ("copy-static-sig-export", "copy-static-export"),
            ("copy-static-sig-export", "sig-static-export"),
            ("noise-copy-static-sig", "noise-copy-static"),
            ("noise-copy-static-sig", "noise-sig-static"),
            ("copy-static-export", "sig-static-export"),
            ("noise-copy-static", "noise-copy"),
            ("copy-export", "sig-static-export"),
            ("noise-copy", "noise-sig-static"),
            ("noise-copy", "noise-progress"),
            ("static-export", "deploy-progress"),
            ("sig-static-export", "deploy-sig-progress"),
            ("deploy-progress", "local-export"),
            ("deploy-sig-progress", "sig-local-export"),
            ("deploy-progress", "sector-export"),
            ("deploy-sig-progress", "sig-export"),
        ]:
            yield f"{a} {role} minus {b}", a, b, role


def deployment_audit(root, expected, selected, text, controllers, trials, weights, index):
    keys = sorted(expected)
    summaries, replay, pairs = {}, {}, {}
    for name, base in UPDATED_REPLAY.items():
        top, bottom, ids = deployment(root, name)
        group, ctrl, tracker = UPDATES[base]
        checksums = []
        choices = []
        for i in SEEDS:
            pick = load(top / f"wp-{i}/selected.json")
            trained = selected[group][i]
            if pick["training_sha256"] != trained["sha256"] or pick["epoch"] != trained["epoch"]:
                raise ValueError("Export source mismatch")
            check(top / f"wp-{i}/best.pt", pick["sha256"])
            checksums.append(pick["sha256"])
            choices.append(pick)
        ensemble = hashlib.sha256("".join(checksums).encode()).hexdigest()
        choices.append({"epoch": 0, "sha256": ensemble})
        folder = root / name
        scores, sha = load_trials(folder, expected, choices, ("wp-net",), ids)
        check(bottom, sha)
        if sha != controllers[ctrl]:
            raise ValueError("Mismatched release ToF controller")
        protocol = load(folder / "eval/summary.json")["protocol"]
        noise = name.startswith("noise-")
        if bool(protocol.get("sensor_noise")) != noise:
            raise ValueError("Mismatched sensor stress")
        for item in lines(folder / "eval/episode_results.jsonl"):
            if item["mode"] != "state_dynamics" or item["seed"] != episode_seed(
                item["scene"], item["episode"]
            ):
                raise ValueError("Unpaired deployment")
        kind = "siglip" if group == "sig-center" else "umt5"
        summaries[name] = {}
        for role, i in zip(("single", "ensemble"), ids, strict=True):
            tag = f"wp-net-{i}"
            items = scores[tag]
            m = protocol["waypoint_services"][tag]
            if (
                m.get("tracker") != tracker
                or m["reactive"] != (tracker not in ("forecast", "forecast-zero", "copy"))
                or m["shuffle"] != name.endswith("-shuffle")
                or m.get("member_sha256", checksums) != checksums
                or [m["text_sha256"], m["mirror_sha256"]] != text[kind]
                or m["controller"] != "transition"
                or not all(m[k] for k in ("centered", "dual", "compass", "carry_waypoint"))
            ):
                raise ValueError("Mismatched release configuration")
            replay[name, role] = items
            summaries[name][role] = {
                "service": m,
                "sensor_noise": noise,
                "outcomes": outcomes({name: [items]}, keys)["by_seed"][name][0],
                **metrics(list(items.values())),
            }
            if role == "single" and not (m["shuffle"] or noise):
                ref = trials[base][i]
                summaries[name][role]["outcome_changes"] = sum(
                    (items[k]["sr"], items[k]["termination"])
                    != (ref[k]["sr"], ref[k]["termination"])
                    for k in keys
                )
    for key, a, b, role in deployment_contrasts():
        pairs[key] = compare([replay[a, role]], [replay[b, role]], keys, weights, index)
    return {"rows": summaries, "pairs": pairs}


UPPER_CONTROLS = {
    "copy-static-sig": "copy-static-sig-bc",
    "copy-static": "copy-static-bc",
    "sig-static": "sig-static-bc",
    "copy": "copy-bc",
    "progress": "progress-upper",
    "sector": "sector-upper",
    "sector-local": "sector-bc",
    "sig": "sig-bc",
    "relocalize": "relocalize-bc",
}


def family_intervals(codes, counts):
    """Joint SR bands using the 95th percentile of the largest centered deviation."""
    sizes = np.array(counts)
    w = np.random.default_rng(231).multinomial(
        len(sizes), np.full(len(sizes), 1 / len(sizes)), size=10000
    )
    offsets = np.cumsum([0, *counts[:-1]])

    def reduced(rows):
        if any(len(row) != sum(counts) for row in rows):
            raise ValueError("Unpaired episodes")
        sr = np.mean([[c == "S" for c in row] for row in rows], axis=0)
        return np.add.reduceat(sr, offsets)

    successes = {name: reduced(rows) for name, rows in codes.items()}

    def estimate(pairs):
        by_scene = np.stack([successes[a] - successes[b] for a, b in pairs.items()], axis=1)
        delta = by_scene.sum(0) / sizes.sum()
        draws = (w @ by_scene) / (w @ sizes)[:, None]
        margin = float(np.quantile(np.max(np.abs(draws - delta), axis=1), 0.95))
        return {
            "margin": margin,
            "pairs": {
                f"{a} minus {b}": [float(d - margin), float(d + margin)]
                for (a, b), d in zip(pairs.items(), delta, strict=True)
            },
        }

    return {
        "previous": estimate({k: "recovery" for k in codes if k != "recovery"}),
        "upper": estimate(UPPER_CONTROLS),
    }


def select_without_scene(codes, counts):
    """Rank recipes on all other scenes, keeping every repeat of the held scene together."""
    folds = []
    start = 0
    for n in counts:
        stop = start + n
        training = {}
        for name, rows in codes.items():
            remainder = "".join(r[:start] + r[stop:] for r in rows)
            training[name] = (-remainder.count("S"), remainder.count("C"), name)
        chosen = min(training, key=training.get)
        test = "".join(r[start:stop] for r in codes[chosen])
        folds.append(
            {
                "chosen": chosen,
                "episodes": len(test),
                "successes": test.count("S"),
                "collisions": test.count("C"),
            }
        )
        start = stop
    if any(len(r) != start for rows in codes.values() for r in rows):
        raise ValueError("Inconsistent folds")
    return {
        "folds": folds,
        **{k: sum(f[k] for f in folds) for k in ("episodes", "successes", "collisions")},
    }


def summarize(source, root):
    episodes = load_benchmark(source)["episodes"]
    expected = {(e["scene_id"], e["episode_id"]): e["instruction"] for e in episodes}
    modes = {(e["scene_id"], e["episode_id"]): e["target_mode"] for e in episodes}
    if len(episodes) != len(expected):
        raise ValueError("Duplicate benchmark key")
    keys = sorted(expected)
    scenes, index = np.unique([k[0] for k in keys], return_inverse=True)
    if len(scenes) != 45 or len(keys) != 157:
        raise ValueError("Unexpected test split")
    names = [
        "centered",
        "center-bc",
        "column",
        "column-bc",
        "sig-center",
        "sig-bc",
        "adapt/jepa",
        "adapt/bc",
        "adapt/views",
    ]
    selected, cfg = check_training(root, names)
    for mode in ("one", "recursive"):
        name = "refit/" + mode
        selected[name] = []
        for seed in SEEDS:
            folder = upper_folder(root, name) / f"wp-{seed}"
            pick = load(folder / "selected.json")
            if (folder / "best.pt").exists():
                check(folder / "best.pt", pick["sha256"])
            selected[name].append(pick)
        cfg[name] = cfg["centered"]
    all_trials = BASE | UPDATES
    text, controllers, reference, trials, models, rows = {}, {}, {}, {}, {}, []
    for trial, (model, controller, tracker) in all_trials.items():
        folder = root / trial
        scores, sha = load_trials(folder, expected, selected[model], ("wp-net",))
        if controllers.setdefault(controller, sha) != sha:
            raise ValueError("Different controller in paired comparison")
        if controller in FILES:
            check(HOME / "assets/tof" / (FILES[controller] + ".pt"), sha)
        elif (root / "tof2" / controller / "best.pt").exists():
            check(root / "tof2" / controller / "best.pt", sha)
        before_contact = []
        for r in lines(folder / "eval/episode_results.jsonl"):
            if r["termination"] == "collision":
                readings = np.asarray([c["tof_min_m"] for c in r["commands"][-4:]])
                before_contact.append(
                    (float(readings[-1].min()), float(readings.min()), float(readings[-1, 0]))
                )
            if r["mode"] != "state_dynamics" or r["seed"] != episode_seed(r["scene"], r["episode"]):
                raise ValueError("Unpaired simulation")
        protocol = load(folder / "eval/summary.json")["protocol"]
        if protocol.get("sensor_noise", False):
            raise ValueError("Expected clean sensor simulation")
        trials[trial] = []
        for i in SEEDS:
            tag = f"wp-net-{i}"
            m = protocol["waypoint_services"][tag]
            if (
                not all(m[k] for k in ("centered", "dual", "compass", "carry_waypoint"))
                or m["reactive"] != (tracker not in ("forecast", "forecast-zero", "copy"))
                or m["controller"] != "transition"
                or m["upper"] != cfg[model][i]["kind"]
                or m.get("tracker", "carry") != tracker
                or m.get("shuffle")
            ):
                raise ValueError(f"Wrong deployment for {trial}")
            kind = "siglip" if model.startswith("sig-") else "umt5"
            hashes = [m["text_sha256"], m["mirror_sha256"]]
            if (
                text.setdefault(kind, hashes) != hashes
                or any(len(x) != 64 for x in hashes)
                or (kind == "siglip") != (hashes[0] == hashes[1])
            ):
                raise ValueError("Unexpected instruction embeddings")
            items = scores[tag]
            distances = [items[k]["ref_m"] for k in keys]
            np.testing.assert_allclose(distances, reference.setdefault("m", distances), atol=1e-4)
            initial = [items[k]["initial"] for k in keys]
            # The very first observation cannot depend on prior motion or refitted dynamics.
            encoder = "centered" if model.startswith("refit/") else model
            sector = tracker in ("copy", "forecast", "forecast-zero", "lead")
            group = encoder, i, ("sector" if sector else tracker)
            np.testing.assert_allclose(initial, reference.setdefault(group, initial), atol=1e-5)
            trials[trial].append(items)
            rows.append({"name": trial, "seed": i, **metrics(list(items.values()))})
        all_rows = [r for x in trials[trial] for r in x.values()]
        models[trial] = metrics(all_rows)
        models[trial]["missed_by_reason"] = {
            reason: sum(
                r["reached"] and not r["sr"] and r["termination"] == reason for r in all_rows
            )
            for reason in ("collision", "model_stop", "max_steps")
        }
        stats = models[trial]
        # The first successful decision need not be followed by another successful pose.
        delays = {reason: [] for reason in stats["missed_by_reason"]}
        for r in lines(folder / "eval/episode_reach.jsonl"):
            if r["decision_only_success"] and not r["actual_success"]:
                first = r["decision_only_first_step"]
                if not 0 <= first <= r["last_decision_step"]:
                    raise ValueError("Impossible first stopping opportunity")
                delays[r["termination"]].append(r["steps"] - first)
        stats["missed_stop_lead_steps"] = delays
        if len(before_contact) != stats["collisions"]:
            raise ValueError("Inconsistent contact coverage")
        stats["contact_ranges_m"] = before_contact
        print(
            trial,
            *[stats[k] for k in ["successes", "collisions", "false_stops", "timeout", "spl"]],
            flush=True,
        )
    weights = np.random.default_rng(231).multinomial(45, np.full(45, 1 / 45), size=10000)
    pairs = {
        f"{a} minus {b}": compare(trials[a], trials[b], keys, weights, index)
        for a, refs in REFERENCE.items()
        for b in refs
    }
    codes = outcomes(trials, keys)
    return {
        "simultaneous_sr": family_intervals(codes["by_seed"], codes["scene_sizes"]),
        "leave_one_scene_out": select_without_scene(codes["by_seed"], codes["scene_sizes"]),
        "deployment": deployment_audit(
            root, expected, selected, text, controllers, trials, weights, index
        ),
        "groups": all_trials,
        "models": models,
        "outcomes": {
            **codes,
            "scene_ids": scenes.tolist(),
            "target_modes": [modes[k] for k in keys],
        },
        "selected": selected,
        "configs": cfg,
        "tof_sha256": controllers,
        "text_sha256": text,
        "runs": rows,
        "pairs": pairs,
        "tracking": load(root / "tracking.json"),
    }


def verify_refits(data, probe):
    for mode in ("one", "recursive"):
        picks = data["selected"]["refit/" + mode]
        for i, pick in zip(SEEDS, picks, strict=True):
            parent = data["selected"]["centered"][i]
            cfg = pick["config"]
            if (
                cfg["mode"] != mode
                or cfg["parent"] != parent["sha256"]
                or cfg["lr"] != 0.00008
                or cfg["parameters"] != 5267212
                or (cfg["windows"], cfg["epochs"], cfg["batch"]) != (90507, 5, 512)
                or (pick["seed"], cfg["seed"], pick["steps"]) != (i, i, 885)
                or pick["epoch"] != parent["epoch"]
                or len(pick["sha256"]) != 64
                or len(pick["losses"]) != cfg["epochs"]
                or not np.isfinite(pick["losses"]).all()
            ):
                raise ValueError("Unmatched refit")
            for h in ("1", "3"):
                val = pick["val"][h]
                expected = probe["centered"][i][h]
                if not np.isfinite(list(val.values())).all() or min(val.values()) < 0:
                    raise ValueError("Invalid refit metrics")
                for k in ("windows", "copy_m", "copy_mse", "observed_m", "carry_m"):
                    np.testing.assert_allclose(val[k], expected[k], atol=1e-5)


def verify_forecasts(data, probe):
    verify_refits(data, probe)
    for name in ("centered", "sig-center", "adapt/jepa", "adapt/views"):
        for i, (record, selected) in enumerate(
            zip(probe[name], data["selected"][name], strict=True)
        ):
            if record["seed"] != i or record["sha256"] != selected["sha256"]:
                raise ValueError("Unmatched forecast checkpoint")
            for steps, count in (("1", 5474), ("3", 5194)):
                item = record[steps]
                if (
                    item["windows"] != count
                    or not np.isfinite(list(item.values())).all()
                    or min(item.values()) < 0
                ):
                    raise ValueError("Bad recursive forecast coverage")
            for a, b in (
                ("actual_mse", "next_mse"),
                ("copy_mse", "copy_mse"),
                ("shuffled_mse", "shuffled_mse"),
            ):
                np.testing.assert_allclose(record["1"][a], selected["val"][b], atol=1e-5)


def verify(data):
    verify_forecasts(data, load(HOME / "reports/metric_rollout.json"))
    counts = data["outcomes"]["scene_sizes"]
    modes = data["outcomes"]["target_modes"]
    scenes = data["outcomes"]["scene_ids"]
    if scenes != sorted(set(scenes)) or len(scenes) != len(counts):
        raise ValueError("Invalid scene order")
    if len(modes) != 157 or [modes.count(k) for k in ("object", "near", "doorway")] != [124, 30, 3]:
        raise ValueError("Invalid target modes")
    if (
        len(counts) != 45
        or sum(counts) != 157
        or data["groups"] != {k: list(v) for k, v in (BASE | UPDATES).items()}
    ):
        raise ValueError("Different experiment design")
    for k, name in FILES.items():
        check(HOME / "assets/tof" / (name + ".pt"), data["tof_sha256"][k])
    for i, row in enumerate(data["tracking"]["by_seed"]):
        meta = load(HOME / f"assets/metric/wp-{i}/selected.json")
        if (
            row["sha256"] != meta["sha256"]
            or meta["training_sha256"] != data["selected"]["centered"][i]["sha256"]
        ):
            raise ValueError("Inconsistent tracking validation")
        check(HOME / f"assets/metric/wp-{i}/best.pt", row["sha256"])
    for i, pick in enumerate(data["selected"]["sig-center"]):
        meta = load(HOME / f"assets/metric-siglip/wp-{i}/selected.json")
        if meta["seed"] != i or meta["training_sha256"] != pick["sha256"]:
            raise ValueError("Unselected SigLIP checkpoint")
        check(HOME / f"assets/metric-siglip/wp-{i}/best.pt", meta["sha256"])
    for name in UPDATED_REPLAY:
        top, bottom, ids = deployment(HOME, name)
        table = data["deployment"]["rows"][name]
        members = [load(top / f"wp-{i}/selected.json")["sha256"] for i in SEEDS]
        for role, i in zip(("single", "ensemble"), ids, strict=True):
            meta = table[role]["service"]
            expected = (
                members[i] if i < 3 else hashlib.sha256("".join(members).encode()).hexdigest()
            )
            check(bottom, meta["tof_sha256"])
            if (
                meta["seed"] != i
                or meta["checkpoint_sha256"] != expected
                or meta["shuffle"] != name.endswith("-shuffle")
                or table[role]["sensor_noise"] != name.startswith("noise-")
                or meta["tracker"] != UPDATES[UPDATED_REPLAY[name]][2]
                or table[role]["episodes"] != 157
            ):
                raise ValueError("Invalid deployment identity")
            codes = table[role]["outcomes"]
            if len(codes) != 157 or set(codes) - set("SFCT"):
                raise ValueError("Missing deployment outcome")
            for code, field in zip(
                "SFCT", ("successes", "false_stops", "collisions", "timeout"), strict=True
            ):
                if codes.count(code) != table[role][field]:
                    raise ValueError("Inconsistent deployment counts")
            if role == "single" and not (meta["shuffle"] or table[role]["sensor_noise"]):
                raw = data["outcomes"]["by_seed"][UPDATED_REPLAY[name]][i]
                changes = sum(a != b for a, b in zip(codes, raw, strict=True))
                if changes != table[role]["outcome_changes"]:
                    raise ValueError("Inconsistent release replay")
    avg = data["tracking"]["validation_m"]
    for mode, value in avg.items():
        np.testing.assert_allclose(
            value, np.mean([r["scores"][mode]["selection"] for r in data["tracking"]["by_seed"]])
        )
    if min(avg, key=avg.get) != data["tracking"]["chosen"]:
        raise ValueError("Unselected tracking mode")
    for name in data["groups"]:
        runs = [r for r in data["runs"] if r["name"] == name]
        codes = data["outcomes"]["by_seed"][name]
        if (
            len(codes) != 3
            or [r["seed"] for r in runs] != list(SEEDS)
            or any(len(x) != 157 or set(x) - set("SFCT") for x in codes)
        ):
            raise ValueError("Missing or unexpected trial")
        for x, m in zip([*codes, "".join(codes)], [*runs, data["models"][name]], strict=True):
            for code, k in zip(
                "SFCT", ["successes", "false_stops", "collisions", "timeout"], strict=True
            ):
                if x.count(code) != m[k] or m["episodes"] != len(x):
                    raise ValueError("Counts disagree")
            np.testing.assert_allclose(m["sr"], x.count("S") / len(x))
        if (
            sum(data["models"][name]["missed_by_reason"].values())
            != data["models"][name]["missed_stops"]
        ):
            raise ValueError("Inconsistent missed stop counts")
        delays = data["models"][name]["missed_stop_lead_steps"]
        if {k: len(v) for k, v in delays.items()} != data["models"][name][
            "missed_by_reason"
        ] or any(not 1 <= t <= 100 for group in delays.values() for t in group):
            raise ValueError("Invalid time to failure")
        ranges = np.asarray(data["models"][name]["contact_ranges_m"]).reshape(-1, 3)
        if (
            len(ranges) != data["models"][name]["collisions"]
            or int((ranges[:, 0] > 0.5).sum())
            != data["models"][name]["collisions_all_tof_over_half_m"]
            or not ((ranges[:, 1] <= ranges[:, 0]) & (ranges[:, 0] <= ranges[:, 2])).all()
        ):
            raise ValueError("Inconsistent pre-contact ranges")
    w = np.random.default_rng(231).multinomial(45, np.full(45, 1 / 45), size=10000)
    idx = np.repeat(np.arange(45), counts)

    def audit_pair(pair, a, b):
        mask_a = np.array([[x == "S" for x in seq] for seq in a])
        mask_b = np.array([[x == "S" for x in seq] for seq in b])
        diff = mask_a.mean(0) - mask_b.mean(0)
        dist = (w @ np.bincount(idx, weights=diff)) / (w @ counts)
        np.testing.assert_allclose(
            pair["sr"]["ci95"], np.quantile(dist, [0.025, 0.975]), atol=1e-10
        )
        np.testing.assert_allclose(pair["sr"]["delta"], diff.mean(), atol=1e-10)
        if (pair["pairs"]["won"], pair["pairs"]["lost"]) != (
            int((mask_a & ~mask_b).sum()),
            int((mask_b & ~mask_a).sum()),
        ):
            raise ValueError("Mismatched paired outcomes")

    trials = data["outcomes"]["by_seed"]
    for family, expected in family_intervals(trials, counts).items():
        actual = data["simultaneous_sr"][family]
        np.testing.assert_allclose(actual["margin"], expected["margin"], atol=1e-12)
        if set(actual["pairs"]) != set(expected["pairs"]):
            raise ValueError("Inconsistent comparison family")
        for k, bounds in expected["pairs"].items():
            np.testing.assert_allclose(actual["pairs"][k], bounds, atol=1e-12)
    if select_without_scene(trials, counts) != data["leave_one_scene_out"]:
        raise ValueError("Inconsistent out-of-scene selection")
    for a, names in REFERENCE.items():
        for b in names:
            audit_pair(data["pairs"][f"{a} minus {b}"], trials[a], trials[b])
    replays = data["deployment"]["rows"]
    for key, a, b, role in deployment_contrasts():
        audit_pair(
            data["deployment"]["pairs"][key],
            [replays[a][role]["outcomes"]],
            [replays[b][role]["outcomes"]],
        )
    print(
        "Verified",
        len(trials),
        "groups,",
        len(data["pairs"]),
        "pairs,",
        len(replays),
        "replays and",
        len(data["deployment"]["pairs"]),
        "deployment pairs",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("/nav/refs/ScaleNav"))
    p.add_argument("--root", type=Path, default=Path("/nav/runs/dec20"))
    p.add_argument("--output", type=Path, default=HOME / "reports/updates.json")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if not args.verify:
        result = summarize(args.source, args.root)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    verify(load(args.output))
