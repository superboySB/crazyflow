"""Load just the exported 65->64->64->4 tanh actor; no teacher or world model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from crazyflow.balloon.config import Config
from crazyflow.balloon.model import command, nominal_params
from crazyflow.balloon.policy import PolicyParams, apply_policy


def load(path: Path) -> tuple[PolicyParams, Config, dict]:
    """Refuse inconsistent observation, action, or model dimensions."""
    with np.load(path, allow_pickle=False) as f:
        meta = json.loads(str(f["metadata"]))
        params = [{key: jnp.asarray(f[f"{i}_{key}"]) for key in ("w", "b")} for i in range(3)]
    cfg = Config(**meta["config"])
    if meta["algorithm"] != "offline_behavior_cloning" or cfg.hidden != 64 or cfg.history != 5:
        raise ValueError("Unexpected student contract")
    for layer, shape in zip(params, ((65, 64), (64, 64), (64, 4)), strict=True):
        if layer["w"].shape != shape or layer["b"].shape != (shape[1],):
            raise ValueError("Unexpected layer shape")
        if not all(np.isfinite(w).all() for w in layer.values()):
            raise ValueError("Nonfinite weights")
    return params, cfg, meta


def main() -> None:
    """Map a JSON vector of the 65 native policy features to normalized and physical commands."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("features", type=Path)
    args = parser.parse_args()
    x = np.array(json.loads(args.features.read_text()), dtype=np.float32)
    if x.shape != (65,) or not np.isfinite(x).all():
        parser.error("Expected one finite 65-element observation")
    actor, cfg, _ = load(args.checkpoint)
    action = apply_policy(actor, jnp.asarray(x))
    physical = command(action, cfg, nominal_params(cfg))
    print(json.dumps({"action": action.tolist(), "roll_pitch_yaw_rad_thrust_N": physical.tolist()}))


if __name__ == "__main__":
    main()
