"""Verify a bundled JAX / Torch deployment, its training curves and both flight reports."""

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


def verify_replay(checkpoint):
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


def verify():
    original = ROOT / "original/epoch50.pth"
    jax_dir = ROOT / "jax"
    check(sha256(original) == BASELINE_SHA, "original model hash")
    (events,) = (original.parent / "tensorboard").glob("events.out.tfevents.*")
    check(sha256(events) == ORIGINAL_EVENTS, "original TensorBoard log")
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


if __name__ == "__main__":
    verify()
