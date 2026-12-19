"""Run the unmodified 500 Hz Flight step for many independent hover resets."""

import argparse
from multiprocessing.connection import Listener
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from scale_nav.flight import TICKS, Flight


class VectorFlight:
    def __init__(self, device):
        self.flight = Flight(device)
        self.advance = jax.jit(jax.vmap(self.flight._advance))

    def reset(self, start):
        self.flight.reset(start[0])
        init = self.flight.sim.data

        def one(x):
            angle = x[3] / 2
            quat = jnp.array([0.0, 0.0, jnp.sin(angle), jnp.cos(angle)])
            return init.replace(
                states=init.states.replace(pos=x[None, None, :3], quat=quat[None, None, :])
            )

        self.batch = jax.vmap(one)(jax.device_put(start, self.flight.sim.device))
        self.height = jax.device_put(start[:, 2], self.flight.sim.device)

    def step(self, actions):
        self.batch, trace = self.advance(
            self.batch, jax.device_put(actions, self.flight.sim.device), self.height
        )
        data = np.asarray(trace)
        if data.shape != (len(actions), TICKS, 4) or not np.isfinite(data).all():
            raise ValueError("Invalid batch trace")
        return data


def audit(device):
    batch = VectorFlight(device)
    start = np.array(
        [
            [0.0, 1.0, 0.35, 0.1],
            [2.0, 3.0, 0.35, -1.2],
            [3.0, 5.0, 0.33, 1.4],
            [1.0, 4.0, 0.37, 2.9],
        ],
        np.float32,
    )
    batch.reset(start)
    rng = np.random.default_rng(413)
    actions = rng.uniform(-1, 1, (10, 4, 3)).astype(np.float32) * np.array(
        [0.14, 0.065, 0.23], np.float32
    )
    trace = np.stack([batch.step(a) for a in actions])
    single = batch.flight
    errors = []
    for idx, p in enumerate(start):
        single.reset(p)
        baseline = np.stack([single.step(a[idx]) for a in actions])
        errors.append(np.abs(baseline - trace[:, idx]))
    err = np.stack(errors)
    print("steps", err.shape, "max", err.max(), "mean", err.mean(), flush=True)
    if err.max() > 0.001:
        raise ValueError("Flight controller mismatch")


def serve(path, device):
    batch = VectorFlight(device)
    with Listener(str(path), family="AF_UNIX") as listener:
        print("Ready", flush=True)
        with listener.accept() as conn:
            poses = np.frombuffer(conn.recv_bytes(), dtype="<f4").reshape(-1, 4)
            batch.reset(poses)
            for i in range(100):
                raw = conn.recv_bytes()
                if not raw:
                    break
                action = np.frombuffer(raw, dtype="<f4").reshape(len(poses), 3)
                trace = batch.step(action)
                conn.send_bytes(trace.astype("<f4", copy=False).tobytes())
                if i % 10 == 0:
                    print("step", i, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="gpu")
    p.add_argument("--socket", type=Path)
    args = p.parse_args()
    if args.socket:
        serve(args.socket, args.device)
    else:
        audit(args.device)
