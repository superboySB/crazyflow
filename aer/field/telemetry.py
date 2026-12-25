"""Replay issued ScaleNav commands through the pinned CF21B to recover flight instruments.

The extra outputs are observations of a second physics pass. Nothing is passed
back to the policy. Stop at the first contact recorded in the original flight.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
from scale_nav.flight import CONTROL_HZ, PHYSICS_HZ, POLICY_HZ, TICKS, UPDATES, Flight, _pose
from scipy.spatial.transform import Rotation, Slerp

from crazyflow.sim.functional import state_control

if TYPE_CHECKING:
    from crazyflow.sim.data import SimData

# Packed row: requested xyz Euler angles and total thrust, actual angles and
# rotor thrust, position and velocity (world), body rates, four rotor speeds.
# Degrees, N, m, m/s, deg/s, RPM. Positive absolute yaw is counterclockwise.
DIGITS = (3, 3, 3, 5, 3, 3, 3, 5, 4, 4, 4, 4, 4, 4, 2, 2, 2, 0, 0, 0, 0)


def _state(data: SimData) -> jax.Array:
    s = data.states
    return jnp.concatenate([x[0, 0] for x in (s.quat, s.pos, s.vel, s.ang_vel, s.rotor_vel)])


class Replay:
    """Run independent trajectories in parallel. No controller state crosses flights."""

    def __init__(self, device: str = "gpu", batch: int = 32):
        """Build the identical simulator, reset calibration and Mellinger cascade as Flight."""
        self.batch = batch
        flight = Flight(device=device)
        flight.reset([0.0, 0.0, 0.35, 0.0])
        template = flight.sim.data
        self.device = flight.sim.device
        self.hover = float(-template.params.mass[0] * template.params.gravity_vec[2])
        self.coeff = np.asarray(template.params.rpm2thrust).reshape(-1, 3)[0].astype(float)
        physics = flight.sim.build_step_fn()

        def start(pose: jax.Array) -> tuple:
            half = pose[3] / 2
            quat = jnp.array([0.0, 0.0, jnp.sin(half), jnp.cos(half)])
            states = template.states.replace(pos=pose[None, None, :3], quat=quat[None, None, :])
            data = template.replace(states=states)
            return data, _state(data)

        def tick(data: SimData, _: None) -> tuple:
            data = physics(data)
            return data, jnp.concatenate([data.controls.attitude.cmd[0, 0], _state(data)])

        def update(data: SimData, command: jax.Array) -> tuple:
            data = state_control(data, command[None, None, :])
            return jax.lax.scan(tick, data, length=PHYSICS_HZ // CONTROL_HZ)

        def advance(data: SimData, action: jax.Array, height: jax.Array) -> tuple:
            # Keep the setpoint construction in sync with scale_nav.flight._build_step
            # at 39ca5980. Only the scan outputs differ from the normal flight.
            x, y, _, yaw = _pose(data)
            fwd, right, cw = action
            c, s = jnp.cos(yaw), jnp.sin(yaw)
            delta = jnp.array([c * fwd + s * right, s * fwd - c * right, 0.0])
            velocity = delta * POLICY_HZ
            acceleration = -data.params.drag_matrix @ velocity / data.params.mass
            acceleration += 0.5 * POLICY_HZ * (velocity - data.states.vel[0, 0].at[2].set(0.0))
            phase = jnp.arange(UPDATES) / UPDATES
            pos = jnp.array([x, y, height]) + phase[:, None] * delta
            angle = (yaw - cw * (phase + 0.5 / UPDATES)) / 2
            cmd = jnp.zeros((UPDATES, 16), dtype=pos.dtype)
            cmd = cmd.at[:, :3].set(pos).at[:, 3:6].set(velocity).at[:, 6:9].set(acceleration)
            cmd = cmd.at[:, 11].set(jnp.sin(angle)).at[:, 12].set(jnp.cos(angle))
            cmd = cmd.at[:, 15].set(-cw * POLICY_HZ)
            data, trace = jax.lax.scan(update, data, cmd)
            return data, trace.reshape(TICKS, -1)

        self.start = jax.jit(jax.vmap(start))
        self.advance = jax.jit(jax.vmap(advance))

    def _sample(self, row: dict, initial: np.ndarray, ticks: np.ndarray, when: list | None) -> list:
        commands = row["commands"]
        n = len(commands)
        last = commands[-1]
        hit = last["collision_tick"]
        if (hit is not None) != (row["termination"] == "collision"):
            raise ValueError("Collision log disagreement")
        end = (n - 1) * TICKS + (hit if hit else TICKS)
        ticks = ticks[:end]
        states = np.vstack((initial, ticks[:, 4:])).astype(float)
        elapsed = end / PHYSICS_HZ
        if hit is not None:
            frac = last["collision_tick_fraction"]
            if not 0 <= frac <= 1:
                raise ValueError("Invalid impact time")
            elapsed = (end - 1 + frac) / PHYSICS_HZ
            rotations = Rotation.from_quat(states[-2:, :4])
            states[-1, :4] = Slerp([0.0, 1.0], rotations)(frac).as_quat()
            states[-1, 4:] = states[-2, 4:] + frac * (states[-1, 4:] - states[-2, 4:])
        if abs(elapsed - row["elapsed_s"]) > 1e-6:
            raise ValueError("Timeline drift")
        boundary = np.r_[np.arange(n) * TICKS, end]
        sample = (
            boundary.copy() if when is None else np.rint(np.asarray(when) * PHYSICS_HZ).astype(int)
        )
        if when is not None:
            if abs(when[-1] - elapsed) > 1e-6 or when[0] != 0:
                raise ValueError("Changed movie duration")
            sample[-1] = end
        rpy = Rotation.from_quat(states[boundary, :4]).as_euler("xyz")
        expected = np.asarray(row["poses"])
        error = np.c_[states[boundary, 4:7], rpy[:, 2]] - expected
        error[:, 3] = (error[:, 3] + np.pi) % (2 * np.pi) - np.pi
        if np.max(np.abs(error)) > 3e-4:
            raise ValueError(
                f"Pose drift {row['case_id']} {row['policy']} {np.max(np.abs(error), axis=0)}"
            )
        state = states[sample]
        # State i is the value before executing tick i. The active command for
        # [i,i+1) is read after committing that tick's controller buffers.
        cmd = ticks[np.minimum(sample, end - 1), :4]
        attitude = Rotation.from_quat(state[:, :4]).as_euler("xyz", degrees=True)
        rpm = state[:, 13:17]
        thrust = np.polynomial.polynomial.polyval(rpm, self.coeff).sum(1)
        values = np.c_[
            np.rad2deg(cmd[:, :3]),
            cmd[:, 3],
            attitude,
            thrust,
            state[:, 4:10],
            np.rad2deg(state[:, 10:13]),
            rpm,
        ]
        if not np.isfinite(values).all() or not np.isclose(thrust[0], self.hover, atol=1e-6):
            raise ValueError("Unphysical initial thrust or nonfinite state")
        return np.stack([v.round(d) for v, d in zip(values.T, DIGITS, strict=True)], 1).tolist()

    def read(self, rows: list[dict], times: list | None = None) -> list:
        """Return each original policy boundary or the exact sampled movie timeline."""
        if not 0 < len(rows) <= self.batch or any(not r["commands"] for r in rows):
            raise ValueError("Require at least one action and a nonempty batch")
        padded = rows + [rows[-1]] * (self.batch - len(rows))
        pose = jax.device_put(np.asarray([r["poses"][0] for r in padded], np.float32), self.device)
        data, initial = self.start(pose)
        height = pose[:, 2]
        length = max(len(r["commands"]) for r in rows)
        actions = np.zeros((length, self.batch, 3), np.float32)
        for i, row in enumerate(rows):
            cmds = row["commands"]
            actions[: len(cmds), i] = [c["issued_action3"] for c in cmds]
        # Padding after the real end of a shorter flight is never sampled.
        result = []
        for a in actions:
            data, ticks = self.advance(data, jax.device_put(a, self.device), height)
            result.append(ticks)
        raw = np.concatenate([np.asarray(t) for t in result], axis=1)
        return [
            self._sample(r, np.asarray(initial)[i], raw[i], None if times is None else times[i])
            for i, r in enumerate(rows)
        ]


def collect(replay: Replay, root: Path, panel: str) -> None:
    """Save one temporary trace per flight in the same order as its policy poses."""
    src = root / panel
    tasks = json.loads((src / "panel.json").read_bytes())["tasks"]
    policies = sorted(p.stem[7:] for p in src.glob("config-*.json"))
    paths = [src / f"{key}__{name}.json" for key in tasks for name in policies]
    rows = {p.stem: json.loads(p.read_bytes()) for p in paths}
    names = sorted(rows, key=lambda k: len(rows[k]["commands"]))
    result = {}
    for i in range(0, len(names), replay.batch):
        batch = names[i : i + replay.batch]
        samples = replay.read([rows[k] for k in batch])
        result.update(zip(batch, samples, strict=True))
        print(panel, len(result), "/", len(names), flush=True)
    target = root / "telemetry" / (panel + ".json")
    target.parent.mkdir(parents=True, exist_ok=True)
    data = dict(hover=replay.hover, rows=result)
    target.with_suffix(".tmp").write_text(json.dumps(data, separators=(",", ":"), allow_nan=False))
    target.with_suffix(".tmp").replace(target)


def main() -> None:
    """Produce the simulator states for the offline browser."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("/nav/runs/field"))
    p.add_argument(
        "--panels", nargs="+", choices=("blocked", "standard"), default=["blocked", "standard"]
    )
    p.add_argument("--device", default="gpu", choices=("cpu", "gpu"))
    a = p.parse_args()
    replay = Replay(a.device)
    for name in a.panels:
        collect(replay, a.root, name)


if __name__ == "__main__":
    main()
