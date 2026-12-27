"""Per-decision adapter for closed-loop, software-in-the-loop controllers."""

import jax
import jax.numpy as j
import numpy as np

from . import official, plant
from .reference import eight


def external(
    step,
    seconds=18.0,
    hz=100,
    mass=1.0,
    response=1.0,
    physics=1000,
    native_state=None,
    *,
    period=6.0,
    radius=1.0,
    stop_on_failure=False,
):
    """Feed one independent controller 22 observations and apply four normalized outputs.

    Reset the external policy before calling. At high rates, the caller is
    responsible for committing GRU state only every hz/100 evaluations.
    Optional first-fault monitoring follows evaluate.fly at every physics tick.
    On failure only samples up to the triggering control interval are returned.
    """
    if not (0 < period < np.inf and 0 < radius < np.inf):
        raise ValueError("Expected positive finite period and radius.")
    if hz not in (50, 100, 200, 400, 500) or physics <= 0 or physics % hz:
        raise ValueError("Pass a supported control rate dividing physics.")
    p, _ = plant.load()
    zero = j.zeros((1, 3))
    x, _ = plant.initial(p, zero, zero)
    dynamics = plant.physical(p, j.array([[mass, 1.0, response, response]]))
    t = j.arange(round(seconds * hz), dtype=j.float32) / hz
    path = eight(t, period, radius)
    stride = physics // hz
    ratio = max(hz // 100, 1)

    @jax.jit
    def observe(body, ref, prev):
        return official.observation(
            body.pos, plant.attitude(body), body.vel, body.omega, ref[:3], ref[3:], 0.0, prev
        )[0]

    @jax.jit
    def advance(body, u):
        return plant.advance(dynamics, body, plant.rpm(p, u[None]), zero, physics // hz, physics)

    @jax.jit
    def monitored(body, u, start):
        cmd = plant.rpm(p, u[None])

        def substep(x, offset):
            ref = eight((start + offset) / float(physics), period, radius)
            y = plant.substep(dynamics, x, cmd, zero, 1 / physics)
            # Check geometry on the entering state and finiteness after
            # integration, just as in the paired batched evaluator.
            code = (
                (j.sum((x.pos[0] - ref[:3]) ** 2) >= 1.0).astype(j.int32)
                + 2 * (x.pos[0, 2] <= 0.08)
                + 4 * (j.sum(x.omega[0] ** 2) >= 900)
                + 8 * (j.sum(x.quat[0, :2] ** 2) >= 0.8)
                + 16 * ~j.isfinite(j.sum(j.concatenate(y, axis=-1)) + j.sum(cmd))
            )
            return y, code

        return jax.lax.scan(substep, body, j.arange(stride))

    stop_tick = len(t) * stride
    failure = 0
    data = []
    history = np.zeros(4, np.float32)
    previous = history.copy()
    count = 0
    for i, ref in enumerate(np.asarray(path)):
        history = (count * history + previous) / (count + 1)
        obs = np.asarray(observe(x, j.asarray(ref), j.asarray(history)))
        output = (
            step(obs)
            if native_state is None
            else native_state(*(np.asarray(field[0]) for field in x[:4]), ref)
        )
        raw = np.asarray(output, dtype=np.float32).reshape(4)
        if not np.isfinite(raw).all():
            raise FloatingPointError(i)
        data.append((x.pos[0], x.quat[0], x.rpm[0], obs, raw, x.vel[0], x.omega[0]))
        count = 0 if i % ratio == 0 else count + 1
        previous = np.clip(raw, -1, 1)
        if stop_on_failure:
            x, codes = monitored(x, j.asarray(previous), i * stride)
            codes = np.asarray(codes)
            bad = np.flatnonzero(codes)
            if bad.size:
                stop_tick = int(i * stride + bad[0])
                failure = int(codes[bad[0]])
                break
        else:
            x = advance(x, j.asarray(previous))
    names = ("pos", "quat", "rpm", "obs", "action", "vel", "omega")
    arrays = {k: np.stack(v) for k, v in zip(names, zip(*data, strict=True), strict=True)}
    n = len(data)
    if stop_on_failure:
        arrays.update(
            stop_tick=np.array(stop_tick),
            failure_code=np.array(failure),
            valid=np.arange(n) * stride < stop_tick,
        )
    return dict(time=np.asarray(t[:n]), target=np.asarray(path[:n, :3]), **arrays)
