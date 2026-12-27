"""All metrics use a fixed horizon, including flights that terminate early."""

import jax
import jax.numpy as j

from . import loop, net, task


def fly(model, s, actor, method, record=False, buffer=3, predict=None):
    initial = loop.start(model, s, buffer)

    def step(carry, _):
        state, alive = carry
        obs, base = (
            loop.compensated(model, state, s, method, predict)
            if predict is not None
            else loop.inputs(state, s, method)
        )
        raw = net.predict(actor, obs) if actor is not None else j.zeros_like(base)
        act = loop.command(model, method, base, raw)
        nxt, r, d, fail = loop.transition(model, state, s, act, method)
        ok = alive & ~fail & j.isfinite(d)
        err = j.where(ok, d, task.ERROR)
        smooth = j.linalg.norm(act - state.history[:, 0], axis=-1)
        metrics = (err, j.where(ok, r, 0.0), j.where(ok, smooth, 0.0), ok)
        if record:
            metrics += (nxt.x.pos, nxt.x.quat, act)
        return (loop.reset_if(ok, nxt, state), ok), metrics

    _, events = jax.lax.scan(step, (initial, j.ones(len(s.start), bool)), None, length=task.LENGTH)
    d, r, delta, ok = events[:4]
    metrics = dict(
        error=d.mean(0),
        rms=j.sqrt((d * d).mean(0)),
        peak=d.max(0),
        reward=r.mean(0),
        smooth=delta.sum(0) / j.maximum(1, ok.sum(0)),
        success=ok[-1].astype(float),
        fraction=ok.mean(0),
    )
    if not record:
        return metrics
    return metrics, dict(
        error=d,
        alive=ok,
        pos=events[4],
        quat=events[5],
        action=events[6],
        target=s.ref[:, 1 : task.LENGTH + 1, :3].swapaxes(0, 1),
    )


def validate(model, s, actor, method):
    metrics = fly(model, s, actor, method)
    return {k: v.mean() for k, v in metrics.items()}
