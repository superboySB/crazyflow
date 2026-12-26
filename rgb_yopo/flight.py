"""Receding-horizon execution. Scene geometry never enters the RGB policy."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from crazyflow import physics as ph

from . import data, infer, model, pilot, planner, splat, world

SUBSTEPS = 5
PERIOD = SUBSTEPS * ph.DT


class Carry(NamedTuple):
    x: jax.Array
    ref: jax.Array
    yaw: jax.Array
    last_pos: jax.Array
    last_rot: jax.Array
    last_feature: jax.Array
    first: jax.Array


def reset(pos, goal):
    yaw = jnp.arctan2(goal[:, 1] - pos[:, 1], goal[:, 0] - pos[:, 0])
    x = pilot.initialize(pos, yaw)
    return Carry(
        x,
        jnp.stack((pos, 0 * pos, 0 * pos), 1),
        yaw,
        pos,
        ph.rotation(x),
        jnp.zeros((len(pos), 60, model.FRAME)),
        jnp.array(True),
    )


def make_step(speed, camera, mode):
    ratio = speed / planner.SPEED
    matrix = planner.weights(np.arange(1, SUBSTEPS * ph.TICKS + 1) * ph.H * ratio)

    def command(carry, target):
        x, yaw = carry
        x, ticks, u = pilot.step(x, target, yaw)
        return (x, yaw), (ticks, u)

    @jax.jit
    def plan(params, state, goal, scene):
        x, ref, yaw = state.x, state.ref, state.yaw
        pos, rot = x[:, :3], ph.rotation(x)
        renderer = {
            "ray": world.render,
            "shade": world.shade,
            "matte": world.untextured,
            "splat": splat.render,
        }[camera]
        image, depth = jax.vmap(renderer)(scene, pos, rot)
        # Match the stored camera frame exactly, including integer quantization.
        pixels = jnp.rint(255 * image).astype(jnp.uint8)
        pose = data.relative_pose(state.last_pos, state.last_rot, pos, rot)
        obs = jnp.stack((ref[:, 1], ref[:, 2], goal - ref[:, 0]), axis=1) @ rot
        if mode == "depth":
            current = state.last_feature
            h = model.teacher(params["depth"], depth)
            out = infer.decode(params, h, obs, ratio)
        else:
            current = model.encode(params["rgb"], pixels.astype(jnp.float32) / 255)
            previous = jnp.where(state.first, current, state.last_feature)
            if mode == "single":
                previous = current
                pose = jnp.zeros_like(pose).at[:, 3].set(1)
            out = infer.cached(params, previous, current, pose, obs, ratio)
        curve = out.pop("curve") @ rot[:, None].mT
        selected = curve[jnp.arange(len(x)), out["choice"]]
        targets = (matrix[:, None] @ selected) * infer.scale(ratio)
        targets = targets.at[:, :, 0].add(ref[None, :, 0])
        # Rate-limited heading: blend look-ahead velocity with direction to the goal.
        to_goal = goal - ref[:, 0]
        direction = to_goal / planner.norm(to_goal)[:, None] + 0.45 * ref[:, 1] / speed
        diff = jnp.arctan2(direction[:, 1], direction[:, 0]) - yaw
        yaw = yaw + jnp.clip(jnp.arctan2(jnp.sin(diff), jnp.cos(diff)), -0.12, 0.12)
        record = dict(
            rgb=pixels,
            paths=(planner.PATH @ curve) + ref[:, None, None, 0],
            state=x,
            pose=pose,
            obs=obs,
            reference=ref,
            **out,
        )
        return targets, yaw, current, rot, record

    @jax.jit
    def advance(x, yaw, targets, boxes, goal, tolerance):
        (new, _), (ticks, u) = jax.lax.scan(command, (x, yaw), targets[ph.TICKS - 1 :: ph.TICKS])
        ticks = ticks.transpose(2, 0, 1, 3).reshape(len(x), -1, 17)
        d = jax.vmap(world.clearance)(boxes, ticks[:, :, :3])
        arrived = planner.norm(goal[:, None] - ticks[:, :, :3]) <= tolerance
        event = jnp.where(d <= 0, 2, arrived.astype(jnp.int32))
        index = jnp.where(event.any(-1), (event > 0).argmax(-1), event.shape[1] - 1)
        rows = jnp.arange(len(x))
        return ticks[rows, index], ticks, u.swapaxes(0, 1), d, index, event[rows, index]

    return plan, advance


def rollout(steps, params, start, goal, boxes, scene, seconds, tolerance):
    """Return one time-aligned log per world including the first terminal 150 Hz tick."""
    plan, advance = steps
    state = reset(start, goal)
    n = len(start)
    logs = [[] for _ in range(n)]
    physical = [[] for _ in range(n)]
    actions = [[] for _ in range(n)]
    elapsed = np.zeros(n, "i")
    status = np.zeros(n, "i")
    clearance = np.asarray(jax.vmap(world.clearance)(boxes, start))
    if (clearance <= 0).any() or (np.linalg.norm(goal - start, axis=-1) <= tolerance).any():
        raise ValueError("Start in collision or already within the arrival radius")
    logged = np.zeros(n, bool)
    for t in range(round(seconds / PERIOD) + 1):
        targets, yaw, current, rot, record = plan(params, state, goal, scene)
        record.update(time=elapsed * ph.H, clearance=clearance)
        host = jax.device_get(record)
        for i in range(n):
            if not logged[i]:
                logs[i].append({k: v[i] for k, v in host.items()})
        logged = status != 0
        if np.all(status) or t == round(seconds / PERIOD):
            break
        new, ticks, u, d, idx, event = advance(state.x, yaw, targets, boxes, goal, tolerance)
        ticks, u, d, idx, event = jax.device_get((ticks, u, d, idx, event))
        for i in np.flatnonzero(status == 0):
            k = idx[i] + 1
            physical[i].append(np.column_stack((ticks[i, :k], d[i, :k])))
            actions[i].append(u[i, : (k + ph.TICKS - 1) // ph.TICKS])
            elapsed[i] += k
        clearance = d[np.arange(n), idx]
        status = np.where(status == 0, event, status)
        state = Carry(
            new, targets[idx, jnp.arange(n)], yaw, state.x[:, :3], rot, current, jnp.array(False)
        )
    for i in range(n):
        trace = {k: np.asarray([r[k] for r in logs[i]]) for k in logs[i][0]}
        yield dict(
            **trace,
            ticks=np.concatenate(physical[i]),
            ctbr=np.concatenate(actions[i]),
            goal=goal[i],
            result=("timeout", "success", "collision")[status[i]],
        )
