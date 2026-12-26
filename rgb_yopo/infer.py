"""RGB-only, stateless and feature-cached planning in body coordinates."""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from crazyflow.paths import resource_root

from . import model, planner

DEFAULT = resource_root() / "assets/rgb_yopo/model/policy.npz"


def scale(ratio):
    return jnp.array([1, ratio, ratio**2])[:, None]


def decode(params, h, obs, ratio=1.0):
    """Physical state [B,3,3] has rows velocity, acceleration and goal offset."""
    x = obs / jnp.array([ratio, ratio**2, 1])[:, None]
    pred = model.predict(params["plan"], h, x)
    curve, cost, choice = planner.choose(pred, x)
    return dict(
        curve=curve,
        costs=cost,
        choice=choice,
        scores=jax.nn.sigmoid(pred[..., 9]),
        risk=jax.nn.softplus(pred[..., 10]),
        endpoints=curve[:, :, 3:] * scale(ratio),
    )


def cached(params, previous, current, pose, obs, ratio=1.0):
    return decode(params, model.fuse(params["rgb"], previous, current, pose), obs, ratio)


def infer(params, images, pose, obs, ratio=1.0):
    """images [B,2,48,80,3] RGB in [0,1], pose [B,7] xyzw followed by metres."""
    return decode(params, model.student(params["rgb"], images, pose), obs, ratio)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path, help="NPZ with images, pose, obs")
    p.add_argument("--model", type=Path, default=DEFAULT)
    p.add_argument("--speed", type=float, default=planner.SPEED)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    with np.load(args.input, allow_pickle=False) as z:
        images, pose, obs = [z[k].astype("f") for k in ("images", "pose", "obs")]
    n = len(images)
    if (
        not n
        or images.shape != (n, 2, 48, 80, 3)
        or pose.shape != (n, 7)
        or obs.shape != (n, 3, 3)
        or not all(np.isfinite(v).all() for v in (images, pose, obs))
        or images.min() < 0
        or images.max() > 1
        or not np.allclose(np.linalg.norm(pose[:, :4], axis=-1), 1, atol=1e-3)
        or not 0 < args.speed <= 10
    ):
        p.error(
            "Expected finite RGB [B,2,48,80,3] in [0,1], xyzw unit pose [B,7], obs [B,3,3], 0 < speed <= 10"
        )
    ratio = args.speed / planner.SPEED
    output = jax.jit(infer)(model.load(args.model, ("rgb", "plan")), images, pose, obs, ratio)
    output.pop("curve")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **output, duration=planner.DURATION / ratio)
    print("choice", output["choice"])


if __name__ == "__main__":
    main()
