"""Verify a bundled JAX / Torch deployment, its training curves and paired flight reports."""

import hashlib
import json
from pathlib import Path

import numpy as np
import yaml
from tensorboard.backend.event_processing import event_accumulator

from . import model
from .report import BASELINE_SHA, METRICS, check, paired, sha256

ROOT = Path("assets/yopo")
REFERENCE = "efb91d61e6d0ef4d71f91a836831cbc3537b5a85"
ORIGINAL_EVENTS = "6aade5a59e3bd7ee4c16cbbdb75d20f9089c4d6a326267f31576409c58aa64ea"


def describe_reference(checkpoint: Path, event: Path) -> None:
    """Distinguish cumulative BN updates from the epoch count in the original log."""
    _, stats = model.load(checkpoint)
    counts = [int(v) for k, v in stats.items() if k.endswith(".num_batches_tracked")]
    tb = event_accumulator.EventAccumulator(str(event), size_guidance={"scalars": 0})
    tb.Reload()
    trajectory = tb.Scalars("Train/TrajLoss")
    parts = [tb.Scalars(f"Detail/{term}Loss") for term in ("Smooth", "Safety", "Goal")]
    residual = max(
        abs(total.value - sum(item.value for item in components))
        for total, *components in zip(trajectory, *parts, strict=True)
    )
    print(
        f"Original: {len(counts)} BN counters {sorted(set(counts))}, "
        f"{len(tb.Scalars('Eval/TrajLoss'))} validations, latest log step {trajectory[-1].step}, "
        f"max |trajectory - smooth - safety - goal| {residual:.3g}"
    )


def verify_replay(checkpoint: Path) -> None:
    """The diagnostic replay must retain every original map and reference flight."""
    folder = ROOT / "evaluation"
    before = json.loads((folder / "mixed-native.json").read_text())
    after = json.loads((folder / "replay-native.json").read_text())
    paired(before)
    result = paired(after)
    check(after["models"]["policy"] == sha256(checkpoint), "replay checkpoint")
    check(after["episodes"] == 100 and after["rows"][0]["seed"] == 2001, "replay seeds")
    for key in ("source", "maze_type", "timeout_s", "goal"):
        check(before[key] == after[key], f"changed replay setting {key}")
    for a, b in zip(before["rows"], after["rows"], strict=True):
        for key in ("seed", "map_sha256", "straight_line_hit", "original"):
            check(a[key] == b[key], f"changed reference for seed {a['seed']}")
    print("Replayed 100 identical reference flights")
    for metric in METRICS:
        print(metric, result[metric]["policy_success"], "vs", result[metric]["original_success"])


def verify_cave(checkpoint: Path) -> None:
    """Check cave evidence independently of the two release benchmarks."""
    folder = ROOT / "evaluation"
    report = json.loads((folder / "cave.json").read_text())
    result = paired(report)
    check(report["source"] == REFERENCE and report["maze_type"] == 1, "cave source")
    check(report["goal"] == [50, 0, 2] and report["timeout_s"] == 25, "cave task")
    check(report["episodes"] == 100 and report["rows"][0]["seed"] == 6001, "cave seeds")
    check(report["models"]["policy"] == sha256(checkpoint), "cave checkpoint")

    row = report["rows"][1]
    camera = json.loads((folder / "cave-camera.json").read_text())
    fixture = folder / "cave-io.npz"
    check(camera["fixture_sha256"] == sha256(fixture), "camera evidence")
    check(camera["map_sha256"] == row["map_sha256"], "camera map")
    check(camera["shape"] == [row["policy"]["depth_frames"], 96, 160], "camera frames")
    check(camera["pixels"] == np.prod(camera["shape"]), "camera pixels")
    with np.load(fixture, allow_pickle=False) as data:
        check(int(data["seed"]) == row["seed"] == 6002, "cave input seed")
        check(data["map_sha256"].item() == row["map_sha256"], "cave input map")
        digest = hashlib.sha256(data["trace"].tobytes()).hexdigest()
        check(digest == data["trace_sha256"].item() == row["policy"]["trace_sha256"], "cave trace")
        check(digest == camera["trace_sha256"], "camera flight")
        stamps = data["ros_stamps"]
        check(np.all(np.diff(stamps) > 0), "ROS image timestamps")
        check(data["ros_poses"].shape == (len(stamps), 7), "ROS camera poses")
        raw_hash = data["ros_depth_sha256"].item()

    ros = json.loads((folder / "cave-ros.json").read_text())
    script = Path("sim2sim/yopo/upstream/YOPO/test_yopo_ros.py")
    check(ros["test_yopo_ros_sha256"] == sha256(script), "ROS planner")
    for key in ("source", "models", "goal", "maze_type", "arrival_radius_m"):
        check(ros[key] == report[key], f"cave ROS {key}")
    for name in ("policy", "recording", "original"):
        flight = ros["flights"][name]
        if name != "original":
            check(flight["loaded_sha256"] == report["models"]["policy"], f"ROS {name} weights")
        check(flight["seed"] == ros["seed"] == 6002 and flight["maze_type"] == 1, "ROS scene")
        check(flight["reached"] and flight["arrival_distance"] < 5, f"ROS {name} arrival")
        check(
            flight["total_collision_samples"] > 0
            and flight["first_counter"] == flight["last_counter"] == 0
            and flight["first_nonzero_counter_s"] is None,
            f"ROS {name} center collisions",
        )
    replay = ros["recording_cuda_replay_at_matching_odom_stamps"]
    check(raw_hash == replay["raw_32fc1_sha256"] and camera["ros_depth_bit_exact"], "ROS depth")
    check(len(stamps) == replay["frames"] == camera["ros_frames"], "ROS timestamps")
    check(replay["map_sha256"] == row["map_sha256"], "ROS replay map")
    check(replay["frames"] == ros["flights"]["recording"]["total_depth_frames"] > 0, "ROS frames")
    check(replay["equal"] == replay["pixels"] == replay["frames"] * 160 * 90, "ROS depth pixels")
    check(replay["max_abs_m"] == 0, "ROS depth error")

    print_comparison("Two-stage cave", result)


def check_reference(old: dict, new: dict, label: str) -> None:
    """Require identical environments and baseline flights, including full trace digests."""
    for key in ("source", "maze_type", "goal", "timeout_s", "episodes"):
        check(old.get(key) == new.get(key), f"{label} {key}")
    for a, b in zip(old["rows"], new["rows"], strict=True):
        for key in ("seed", "map_sha256", "straight_line_hit", "original"):
            check(a.get(key) == b.get(key), f"{label} changed {key}: {a['seed']}")


def print_comparison(name: str, result: dict) -> None:
    """Report the existing engineering targets without hiding missed targets."""
    times = result["center"]["median_s_on_common_success"]
    passed = (
        all(result[m]["delta_pp"] >= -5.0 for m in METRICS)
        and all(t is not None for t in times.values())
        and times["policy"] <= 1.2 * times["original"]
    )
    print(
        name,
        "PASS" if passed else "NOT MET",
        "success differences (pp)",
        {m: result[m]["delta_pp"] for m in METRICS},
        "median seconds",
        times,
    )


def verify_epoch50() -> None:
    """Check the separate 50-epoch run and paired flight results against unchanged references."""
    run = ROOT / "epoch50"
    reports = ROOT / "evaluation"
    npz, pth = run / "epoch50.npz", run / "epoch50.pth"
    manifest = json.loads((run / "training.json").read_text())
    config = yaml.safe_load(Path("config/yopo-epoch50.yaml").read_text())
    steps = 5625 * config["epochs"]
    check(manifest["initial"] == "random", "epoch50 initialization")
    check(manifest["config"] == dict(config, updates=steps), "epoch50 configuration")
    check(
        manifest["collection"]
        == dict(seed=3, maps=10, frames=10000, batch=80, precision="highest"),
        "epoch50 forest collection",
    )
    check(steps == 281250 and config["batch_size"] == 16, "epoch50 training budget")
    for path in (npz, pth):
        check(sha256(path) == manifest[path.suffix[1:] + "_sha256"], path.name)
    for tree, other in zip(model.load(npz), model.load(pth), strict=True):
        check(tree.keys() == other.keys(), "epoch50 export keys")
        for name, value in tree.items():
            np.testing.assert_array_equal(value, other[name], err_msg=name)
            if name.endswith(".num_batches_tracked"):
                check(int(value) == steps, "epoch50 BatchNorm updates")

    (event,) = (run / "tensorboard").glob("events.out.tfevents.*")
    check(sha256(event) == manifest["event_sha256"], "epoch50 event digest")
    tb = event_accumulator.EventAccumulator(str(event), size_guidance={"scalars": 0})
    tb.Reload()
    for tag in tb.Tags()["scalars"]:
        values = tb.Scalars(tag)
        start, interval = (125, 125) if tag.startswith("Train/") else (0, 5625)
        check([v.step for v in values] == list(range(start, steps + 1, interval)), tag)
        check(np.isfinite([v.value for v in values]).all(), tag)
    val = json.loads((reports / "epoch50/validation.json").read_text())
    check(val["config"] == config and val["collection"] == manifest["collection"], "epoch50 data")
    check(val["held_out_per_map"] == 1000, "epoch50 validation split")
    original, previous, last = val["results"]
    check(original["sha256"] == BASELINE_SHA, "epoch50 validation reference")
    check(previous["sha256"] == sha256(ROOT / "jax/policy.npz"), "previous JAX validation")
    check(last["sha256"] == sha256(npz), "epoch50 validation")
    for key, value in last["metrics"].items():
        check(np.isclose(value, tb.Scalars(f"Eval/{key}")[-1].value), key)
    print("Epoch 50 from scratch: 281,250 updates, 4,500,000 samples")

    ros = json.loads((reports / "epoch50/ros.json").read_text())
    check(ros["policy_sha256"] == manifest["pth_sha256"], "epoch50 ROS weights")
    check(ros["source"] == REFERENCE and ros["seed"] == 6002, "epoch50 ROS scene")
    check(ros["replayed_depth"]["bit_exact"], "epoch50 ROS depth")
    check(ros["flight"]["reached"] and ros["flight"]["last_counter"] == 0, "epoch50 ROS center")
    replay = ros["offline_odom_replay"]
    check(replay["radius_m"] == 0.322 and replay["sphere_samples"] > 0, "recorded sphere contact")

    checks = manifest["flight_checks"]
    check([entry["epoch"] for entry in checks] == [5, 10, 20, 30, 40, 50], "diagnostic epochs")
    reference = None
    for item in checks:
        epoch = item["epoch"]
        report = json.loads((reports / f"epoch50/diagnostic/epoch{epoch}.json").read_text())
        paired(report)
        check(report["models"]["policy"] == item["pth_sha256"], "diagnostic weights")
        if reference is None:
            check(
                report["episodes"] == 30 and report["rows"][0]["seed"] == 8001, "diagnostic seeds"
            )
            reference = report
        else:
            check_reference(reference, report, f"epoch {epoch}")
    check(checks[-1]["npz_sha256"] == manifest["npz_sha256"], "final diagnostic model")

    for env in ("native", "cave", "cave-fresh", "mujoco"):
        old = json.loads((reports / f"{env}.json").read_text())
        new = json.loads((reports / "epoch50" / f"{env}.json").read_text())
        paired(old)
        summary = paired(new)
        suffix = "npz" if env == "mujoco" else "pth"
        check(old["models"]["policy"] == sha256(ROOT / f"jax/policy.{suffix}"), env)
        check(new["models"]["policy"] == manifest[f"{suffix}_sha256"], env)
        check_reference(old, new, env)
        if env == "cave":
            stage1 = json.loads((reports / "cave-stage1.json").read_text())
            paired(stage1)
            check_reference(old, stage1, "first training stage")
        if env == "cave-fresh":
            check(old["episodes"] == 100 and old["rows"][0]["seed"] == 7001, "fresh cave seeds")
        print_comparison(f"epoch50 {env}", summary)


def verify() -> None:
    """Check the published weights, logs and evidence without training or simulating."""
    original = ROOT / "original/epoch50.pth"
    jax_dir = ROOT / "jax"
    check(sha256(original) == BASELINE_SHA, "original model hash")
    (events,) = (original.parent / "tensorboard").glob("events.out.tfevents.*")
    check(sha256(events) == ORIGINAL_EVENTS, "original TensorBoard log")
    describe_reference(original, events)
    upstream = Path("sim2sim/yopo")
    for line in (upstream / "upstream.sha256").read_text().splitlines():
        expected, relative = line.split("  ", maxsplit=1)
        check(sha256(upstream / relative) == expected, relative)
    npz, pth = jax_dir / "policy.npz", jax_dir / "policy.pth"
    check(sha256(pth) != BASELINE_SHA, "candidate is the original model")
    params, stats = model.load(npz)
    exported = model.load(pth)
    for tree, restored in zip((params, stats), exported, strict=True):
        check(tree.keys() == restored.keys(), "mismatched parameters")
        for name in tree:
            np.testing.assert_array_equal(tree[name], restored[name], err_msg=name)

    stages = json.loads((jax_dir / "training.json").read_text())
    check(stages[0]["initial"] == "random", "initialization")
    check(stages[1]["initial"] == f"stage1/step-{stages[0]['selected_step']}.npz", "stage handoff")
    check(stages[-1]["selected_npz_sha256"] == sha256(npz), "final weights")
    for index, stage in enumerate(stages, 1):
        cfg = stage["config"]
        step = stage["selected_step"]
        check(step == cfg["updates"], "partial training stage")
        folder = jax_dir / "tensorboard" / f"stage{index}"
        (event,) = folder.glob("events.out.tfevents.*")
        check(sha256(event) == stage["event_sha256"], "training event digest")
        tb = event_accumulator.EventAccumulator(str(folder), size_guidance={"scalars": 0})
        tb.Reload()
        for tag in tb.Tags()["scalars"]:
            values = tb.Scalars(tag)
            check(values[-1].step == step and np.isfinite([v.value for v in values]).all(), tag)
            training = tag.startswith("Train/")
            interval = cfg["log_every" if training else "validate_every"]
            steps = range(interval if training else 0, step + 1, interval)
            check([v.step for v in values] == list(steps), f"incomplete {tag} history")
        print(f"Stage {index}: {step:,} updates, {step * cfg['batch_size']:,} samples")
    total = sum(stage["selected_step"] for stage in stages)
    for k, v in stats.items():
        if k.endswith("num_batches_tracked"):
            check(int(v) == total, "BatchNorm update count")
    print(f"{len(params) + len(stats)} identical tensors. BatchNorm updates: {total:,}")
    cfg = yaml.safe_load(Path("config/yopo.yaml").read_text())
    check(cfg == stages[0]["config"], "first training configuration")
    second = yaml.safe_load(Path("config/yopo-launch.yaml").read_text())
    check(second == stages[1]["config"], "second training configuration")
    validation = json.loads((ROOT / "evaluation/validation.json").read_text())
    check(validation["config"] == second, "validation configuration")
    check(validation["collection"] == stages[-1]["collection"], "validation collection")
    check(validation["held_out_seed"] == 617, "validation seed")
    reference, candidate = validation["results"]
    check(reference["sha256"] == BASELINE_SHA, "validation reference")
    check(candidate["sha256"] == sha256(npz), "validation candidate")
    for key, value in candidate["metrics"].items():
        check(np.isclose(value, tb.Scalars(f"Eval/{key}")[-1].value), f"validation {key}")
    recording = json.loads((ROOT / "media/mujoco.json").read_text())
    check(recording["models"]["policy"] == sha256(npz), "video checkpoint")
    for simulator, checkpoint in (("mujoco", npz), ("native", pth)):
        report = json.loads((ROOT / "evaluation" / f"{simulator}.json").read_text())
        check(report["models"]["policy"] == sha256(checkpoint), "wrong deployment in report")
        check(report["timeout_s"] == 25, "timeout")
        if simulator == "native":
            check(report["source"] == REFERENCE and report["maze_type"] == 5, "native source")
            check(report["episodes"] == 100 and report["rows"][0]["seed"] == 4001, "native seeds")
        else:
            check(report["episodes"] == 50 and report["rows"][0]["seed"] == 5001, "MuJoCo seeds")
        summary = paired(report)
        print(simulator, json.dumps(summary, indent=2))
        for metric in METRICS:
            check(summary[metric]["delta_pp"] >= -5.0, "success rate fell by >5 percentage points")
        times = summary["center"]["median_s_on_common_success"]
        check(all(t is not None for t in times.values()), "no common successful flights")
        check(times["policy"] <= 1.2 * times["original"], "median flight time increased by >20%")
    verify_replay(pth)
    verify_cave(pth)
    verify_epoch50()


if __name__ == "__main__":
    verify()
