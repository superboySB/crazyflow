"""Verify deployed parameters, evidence pairing and standalone inference."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def main() -> None:
    """Check the deployed checkpoints against the evaluated files and the frozen head."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("outputs/jepa-adapt"))
    parser.add_argument("--demo", type=Path, default=Path("outputs/jepa-demo/report.json"))
    args = parser.parse_args()
    report = json.loads((args.models / "flight-0-8301.json").read_text())
    original = Path("assets/yopo/jax/policy.npz")
    with np.load(original) as matrix:
        teacher = dict(matrix)
    for key, digest in report["sha256"].items():
        file = original if key == "source" else args.models / f"{key}.npz"
        if hashlib.sha256(file.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Evaluated checkpoint mismatch for {key}")
        if key == "source":
            continue
        with np.load(file) as matrix:
            if set(matrix) != set(teacher):
                raise ValueError(f"Deployment parameter set changed for {key}")
            changed = {k for k in matrix if not np.array_equal(teacher[k], matrix[k])}
        if not changed:
            raise ValueError(f"No adaptation detected for {key}")
        if any(
            not k.startswith("image_backbone.") or not k.endswith((".weight", ".bias"))
            for k in changed
        ):
            raise ValueError(f"Frozen parameters changed for {key}")
        print(key, len(changed), "updated visual parameter tensors")
    scenes = {}
    for file in args.models.glob("flight-*.json"):
        other = json.loads(file.read_text())
        if other["sha256"] != report["sha256"]:
            raise ValueError(f"Different weights in {file}")
        if len(other["rows"]) != other["episodes"]:
            raise ValueError(f"Incomplete report in {file}")
        for row in other["rows"]:
            saved = scenes.setdefault(row["seed"], row["map_sha256"])
            if saved != row["map_sha256"]:
                raise ValueError(f"Different scenes for the same seed in {file}")
    if len(scenes) != len(set(scenes.values())):
        raise ValueError("Different scene seeds yielded duplicate geometry")
    demo = json.loads(args.demo.read_text())["rows"][0]["policy"]
    match = report["rows"][0]["results"]["jepa-3072"]
    if match["initial_sha256"] != demo["initial_sha256"] or match["center"] != demo["center"]:
        raise ValueError("Standalone initial observation or outcome differs")
    print("Same standalone trajectory SHA256", match["trace_sha256"] == demo["trace_sha256"])


if __name__ == "__main__":
    main()
