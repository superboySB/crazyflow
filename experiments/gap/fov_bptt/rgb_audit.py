"""Check native rollouts against archived RGB inputs and report paired differences."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .audit import compare, finite_median
from .pack import load_policy_rows

ARCHIVE = Path("experiments/gap/fov_native/d455/long87.npz")


def summarize(folder: Path, rgb: Path) -> dict:
    """Verify identities and first frames for every training arm on the same flights."""
    settings = json.loads((folder / "settings.json").read_text())
    seen = {}
    with np.load(ARCHIVE) as archive:
        n = len(load_policy_rows(rgb, "initial")["success"])
        result = {
            "episodes_per_seed": n,
            "seeds": settings["seeds"],
            "same_scene_archive": str(ARCHIVE),
        }
        for mode in ["wide", "raw", "v", "h", "vh"]:
            rows = archive["success"][archive["modes"] == mode, :n]
            result[f"archive_{mode}"] = rows.sum(1).tolist()
        for arm in ["initial", *settings["arms"]]:
            tags = (
                ["initial"] if arm == "initial" else [f"{seed}-{arm}" for seed in settings["seeds"]]
            )
            rows = []
            for tag in tags:
                file = Path("assets/comparison.npz") if arm == "initial" else folder / f"{tag}.npz"
                row = load_policy_rows(rgb, tag)
                assert row["sha256"] == hashlib.sha256(file.read_bytes()).hexdigest()
                for key, target in [
                    ("key", "keys"),
                    ("first", "first_87"),
                    ("q0", "q0_87"),
                    ("initial", "initial"),
                    ("roll", "roll"),
                ]:
                    np.testing.assert_array_equal(row[key], archive[target][:n])
                np.testing.assert_array_equal(row["index"], np.arange(n) % 16)
                np.testing.assert_array_equal(
                    row["success"], row["passed"] & ~row["collision"] & ~row["grounded"]
                )
                if arm == "initial":
                    np.testing.assert_array_equal(
                        row["success"], archive["success"][archive["modes"] == "raw", :n][0]
                    )
                rows.append(row)
            passed = np.stack([row["success"] for row in rows])
            seen[arm] = passed
            metrics = {
                "success": passed.sum(1).tolist(),
                "percent": float(100 * passed.mean()),
                "collision": [int(row["collision"].sum()) for row in rows],
                "grounded": [int(row["grounded"].sum()) for row in rows],
                "no_overlap": [int(np.isinf(row["margin"]).sum()) for row in rows],
                "median_clearance_mm": [finite_median(row["margin"] * 1000) for row in rows],
            }
            if arm != "initial":
                metrics["vs_initial"] = compare(seen["initial"], passed)
                if arm != "bptt":
                    metrics["vs_bptt"] = compare(seen["bptt"], passed)
            result[arm] = metrics
    return result


def main() -> None:
    """Summarize native evaluation without rendering any new frames."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("rgb", type=Path)
    args = p.parse_args()
    print(json.dumps(summarize(args.folder, args.rgb), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
