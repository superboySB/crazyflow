"""Compute the four raw means and physical targets from one real simulator reset observation."""

import argparse
import json
from pathlib import Path

import jax
import numpy as np
from data import config

from crazyflow.tof.env import ToFEnv
from crazyflow.tof.policy import act, load_policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--observation", type=Path, help="Optional one-dimensional raw 344-vector, .npy"
    )
    args = parser.parse_args()
    _, p = load_policy(args.checkpoint)
    if args.observation:
        x = np.load(args.observation, allow_pickle=False)
    else:
        env = ToFEnv(config(6711), 1024, jax.devices()[0].platform)
        x = np.asarray(env.reset(jax.random.key(87)).obs[0])
    if x.shape != (344,) or not np.isfinite(x).all():
        raise ValueError("expected a finite 344-vector before normalization")
    raw = np.asarray(act(p, x[None].astype(np.float32)))[0]
    q = np.tanh(raw)
    omega = 24000 * np.pi / 30
    # Native profile uses a double precision constructor constant, see ToFEnv.
    max_thrust = 1.358 * (9.96063125e-8 * omega**2 - 2.55003087e-5 * omega + 5.84422691e-3)
    print(
        json.dumps(
            dict(
                raw=raw.tolist(),
                roll_rad=float(q[0] * np.pi / 6),
                pitch_rad=float(q[1] * np.pi / 6),
                yaw_rate_rad_s=float(q[2] * np.pi / 1.5),
                thrust_N=float((1 + q[3]) * 0.5 * max_thrust),
            ),
            allow_nan=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
