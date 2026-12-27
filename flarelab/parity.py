"""Compare JAX actor inference on the recorded 26-D states against the released RSL actor."""

from argparse import ArgumentParser
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import torch

from . import core


@jax.jit
def infer(weights, x):
    for i in (0, 2, 4):
        x = x @ weights[f"{i}.weight"].T + weights[f"{i}.bias"]
        if i != 4:
            x = jnp.tanh(x)
    return x


@jax.jit
def mixer(command, angular_velocity):
    """FLARE recreates its mixer every tick, then stores current errors before computing D."""
    clipped = jnp.clip(command, -1, 1)
    throttle = jnp.sqrt(0.5 * (1 + clipped[:, 0]))
    error = clipped[:, 1:] * jnp.array([15.0, 15.0, 5.0]) - angular_velocity
    # Only roll uses (err - last_err) / dt. Pitch and yaw subtract last_err / dt.
    r, p, y = (error * jnp.array([0.1005, 0.0906, 0.0906])).T
    motors = throttle[:, None] + jnp.stack(
        [-r - p - y, -r + p + y, r + p - y, r - p + y], axis=1
    )
    return jnp.clip(motors, 0.0, 1.0) * jnp.sqrt(3.5) * 14468.429183500699 * 4.71


def compare(weights, states, omega, rpm):
    from rsl_rl.modules import ActorCritic

    _, config = core.config()
    baseline = ActorCritic(26, 26, 4, **config["policy"])
    baseline.actor.load_state_dict(weights)
    transformed = {k: jnp.asarray(v.detach().cpu().numpy()) for k, v in weights.items()}
    values = states.reshape(-1, states.shape[-1])
    with torch.no_grad():
        x = torch.tensor(values)
        reference = baseline.act_inference(x).numpy()
        ours = core.actions(weights, x).numpy()
    reimplementation = np.asarray(infer(transformed, jnp.asarray(values)))
    np.testing.assert_allclose(reference, ours, atol=1e-6)
    difference = np.abs(reference - reimplementation)
    np.testing.assert_allclose(reference, reimplementation, atol=1e-4)
    predicted = np.asarray(mixer(reimplementation, omega.reshape(-1, 3)))
    rpm_error = np.abs(predicted - rpm.reshape(-1, 4))
    if not np.isfinite(rpm_error).all() or rpm_error.max() > 5.0:
        raise AssertionError(
            f"JAX and official propeller speeds differ by {rpm_error.max()} RPM"
        )
    return dict(
        states=len(values),
        max_abs=float(difference.max()),
        mae=float(difference.mean()),
        rpm_max_abs=float(rpm_error.max()),
        rpm_mae=float(rpm_error.mean()),
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("release"))
    parser.add_argument("--test", type=Path, default=Path("release/test"))
    parser.add_argument("--output", type=Path, default=Path("outputs/check"))
    args = parser.parse_args()
    reference = core.read(args.test / "metrics.json")
    result = {}
    with np.load(args.test / "states.npz", allow_pickle=False) as data:
        probes = data["observations"]
        omega = data["angular_velocity"]
        rpm = data["rpm"]
    for i, name in enumerate(reference["actors"]):
        path = core.OFFICIAL if name == "upstream" else args.source / name / "best.pt"
        if core.digest(path) != reference["weights"][name]:
            raise ValueError(f"Policy digest mismatch {name}")
        result[name] = compare(core.actor(path, "cpu"), probes[i], omega[i], rpm[i])
        print(name, result[name])
    args.output.mkdir(exist_ok=True, parents=True)
    core.write(args.output / "parity.json", result)


if __name__ == "__main__":
    main()
