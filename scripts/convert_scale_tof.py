"""Verify and export the three frozen ScaleNav policies, or check the resulting JAX actions.

The export step runs inside PyTorch with the pinned scale-nav source on PYTHONPATH.
The check step runs inside the standard Crazyflow container. See docs/scale_tof.md.
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np

FILES = {
    "scale": (
        "transition-progress-static",
        "259948de7e43dbc204402dba02c365d886c95650951576e6aa0e00d70aba9506",
    ),
    "scale_jepa": (
        "transition-paired",
        "031e1567f60d8a8e910fb15158dadbe47c16c7550e7c809f084465ed3b4fa8be",
    ),
    "scale_bc": (
        "supervised-paired",
        "a5fbbd87b676bb72b77d3edb5a0319f50272e7508eb28af97e54d83ac870221f",
    ),
}


def export(source, out):
    import torch
    from scale_nav.tof import BODY_RAYS
    from scale_nav.tof_transition import TransitionPlanner
    from scale_nav.waypoint_tracking import track

    torch.set_num_threads(1)
    out.mkdir(exist_ok=False, parents=True)
    rng = np.random.default_rng(711)
    count = 2048
    ranges = rng.uniform(0.04, 4, (count, 4, 8, 8)).astype("f")
    ranges[:64] = 4
    point = rng.uniform(-4, 4, (count, 2)).astype("f")
    point[64:128] = 0
    prev = (rng.uniform(-1, 1, (count, 3)) * [0.14, 0.065, 0.23]).astype("f")
    prev[128:384] = [0.05, -0.064, -0.21]
    prev[384:640] = [0.05, +0.064, +0.21]
    base = np.array([track(v) for v in point], dtype="f")
    references = dict(ranges=ranges, point=point, prev=prev, base=base, rays=BODY_RAYS)
    args = [torch.from_numpy(v) for v in (ranges, point, base, prev)]
    for name, (filename, sha) in FILES.items():
        path = source / f"{filename}.pt"
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError(f"Unexpected input checkpoint {path}")
        net = TransitionPlanner(path).net
        with torch.inference_mode():
            references[name] = net.command(*args).numpy()
        weights = {
            k: v.numpy()
            for k, v in net.state_dict().items()
            if net.horizon is not None or not k.startswith("forward_head.")
        }
        for key in ("settings", "bypass", "horizon"):
            tensor = getattr(net, key)
            if tensor is not None:
                weights[key] = tensor[0].numpy()
        np.savez_compressed(out / f"{name}.npz", **weights)
    np.savez_compressed(out / "reference.npz", **references)


def check(out):
    import jax

    from rgb_yopo import scale_tof

    with np.load(out / "reference.npz") as ref:
        np.testing.assert_array_equal(ref["rays"].reshape(-1, 3), scale_tof.RAYS)
        np.testing.assert_allclose(ref["base"], scale_tof.track(ref["point"]), atol=1e-6)
        for name in FILES:
            filename = f"{name}.npz"
            params = scale_tof.load(scale_tof.WEIGHT.with_name(filename))
            with np.load(out / filename) as rebuilt:
                if set(rebuilt) != set(params):
                    raise ValueError(f"Unexpected tensors in {filename}")
                for key, value in params.items():
                    np.testing.assert_array_equal(value, rebuilt[key])
            actual = jax.jit(scale_tof.command)(params, ref["ranges"], ref["point"], ref["prev"])
            error = np.max(np.abs(actual - ref[name]))
            print(name, len(actual), "maximum absolute error", error)
            np.testing.assert_allclose(actual, ref[name], atol=1e-6, rtol=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Export Torch checkpoints in this directory")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.source:
        export(args.source, args.out)
    else:
        check(args.out)
