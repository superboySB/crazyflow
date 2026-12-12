"""Replay raw GUI camera samples offline with the NumPy RGB controller."""

import argparse
import json
from pathlib import Path

import numpy as np

from .deploy import RGBPolicy


def predict(
    policy: RGBPolicy, rgb: np.ndarray, roll_pitch: np.ndarray, decision: np.ndarray
) -> np.ndarray:
    """Recompute commands from consecutive exposures, resetting at each flight boundary."""
    if decision.ndim != 1 or decision.dtype.kind not in "iu" or not decision.size:
        raise ValueError("Expected a nonempty integer decision vector")
    if decision[0] or np.any((decision[1:] != 0) & (decision[1:] != decision[:-1] + 1)):
        raise ValueError("Each flight must start at decision 0 and advance one sample at a time")
    n = len(decision)
    if rgb.shape != (n, 480, 640, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB frames of shape (N, 480, 640, 3)")
    if roll_pitch.shape != (n, 2):
        raise ValueError("Expected roll_pitch of shape (N, 2) in radians")
    actions = np.empty((n, 4), np.float32)
    for i, step in enumerate(decision):
        if step == 0:
            policy.reset()
        actions[i] = policy.predict(rgb[i], *roll_pitch[i])
    return actions


def main() -> None:
    """Write optional per-frame predictions and print a JSON summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("assets/policy.npz"))
    parser.add_argument("--input", type=Path, required=True, help="Raw *-rgb.npz from ./gap play")
    parser.add_argument("--output", type=Path, help="Save control, decision and action to new NPZ")
    parser.add_argument("--check", action="store_true", help="Report errors vs recorded commands")
    args = parser.parse_args()
    try:
        policy = RGBPolicy(args.checkpoint)
        with np.load(args.input, allow_pickle=False) as samples:
            decision = samples["decision"]
            action = predict(policy, samples["rgb"], samples["roll_pitch"], decision)
            summary = {
                "control": policy.control,
                "episodes": int(np.count_nonzero(decision == 0)),
                "decisions": len(decision),
                "columns": ["p", "q", "r", "thrust"]
                if policy.rate
                else ["roll", "pitch", "r", "thrust"],
                "first_action": action[0].tolist(),
            }
            if args.check:
                if str(samples["control"]) != policy.control:
                    raise ValueError("Recording and checkpoint have different control types")
                recorded = samples["action"]
                if (
                    recorded.shape != action.shape
                    or recorded.dtype.kind not in "iuf"
                    or not np.isfinite(recorded).all()
                ):
                    raise ValueError("Expected finite recorded commands of shape (N, 4)")
                summary["max_abs_error"] = np.max(np.abs(action - recorded), axis=0).tolist()
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("xb") as stream:
                np.savez(stream, control=policy.control, decision=decision, action=action)
    except (KeyError, OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
