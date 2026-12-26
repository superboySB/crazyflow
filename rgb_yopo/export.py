"""Export the RGB frame encoder and cached planner to StableHLO, verify split parity."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from . import infer, model, planner
from .evaluate import digest


def example(flight, frame):
    """Rebuild the exact two-frame RGB observation from a saved rollout."""
    with np.load(flight, allow_pickle=False) as data:
        if str(data["mode"]) != "rgb" or not 0 <= frame < len(data["time"]):
            raise ValueError("Choose a valid RGB flight and frame index")
        images = data["rgb"][[max(0, frame - 1), frame]].astype("f")[None] / 255
        return (
            dict(
                images=images,
                pose=data["pose"][frame : frame + 1],
                obs=data["obs"][frame : frame + 1],
            ),
            float(data["speed"]),
            int(data["choice"][frame]),
        )


def export(params, sample, speed, out):
    ratio = speed / planner.SPEED

    @jax.jit
    def encoder(x):
        return model.encode(params["rgb"], x)

    @jax.jit
    def controller(previous, current, pose, obs):
        # Explicit result order in the module ABI. All vectors use FLU axes.
        result = infer.cached(params, previous, current, pose, obs, ratio)
        return tuple(result[k] for k in ("endpoints", "scores", "risk", "costs", "choice"))

    images, pose, obs = [jnp.asarray(sample[k]) for k in ("images", "pose", "obs")]
    a, b = encoder(images[:, 0]), encoder(images[:, 1])
    args = a, b, pose, obs
    result = controller(*args)
    joint = jax.jit(infer.infer)(params, images, pose, obs, ratio)
    names = ["endpoints", "scores", "risk", "costs", "choice"]
    for name, value in zip(names, result):
        np.testing.assert_allclose(joint[name], value, atol=1e-4, rtol=2e-5)
    for name, fn, x in (("encoder", encoder, (images[:, 0],)), ("planner", controller, args)):
        (out / f"{name}.mlir").write_text(fn.lower(*x).as_text(dialect="stablehlo"))
    np.savez_compressed(
        out / "result.npz", **dict(zip(names, result)), duration=planner.DURATION / ratio
    )
    return int(result[-1][0])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("flight", type=Path)
    p.add_argument("--frame", type=int, default=1)
    p.add_argument("--model", type=Path, default=infer.DEFAULT)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    sample, speed, choice = example(args.flight, args.frame)
    args.out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.out / "input.npz", **sample)
    actual = export(model.load(args.model, ("rgb", "plan")), sample, speed, args.out)
    metadata = dict(
        model=digest(args.model),
        frame=args.frame,
        speed=speed,
        choice=actual,
        recorded=choice,
        jax=jax.__version__,
        platform=jax.default_backend(),
    )
    (args.out / "export.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(metadata)
    if actual != choice:
        raise ValueError(
            "Recorded choice differs. Check model, speed and floating point precision."
        )


if __name__ == "__main__":
    main()
