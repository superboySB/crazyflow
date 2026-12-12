"""Trajectory constraints, nominal inverse dynamics and real-plant controls."""

import jax
import jax.numpy as jnp
import numpy as np

from zuanfeng import physics as ph
from zuanfeng import policy, reference, task


def test_gate_constraints() -> None:
    p = jnp.array([[-1.65, 0.18, -0.13], [-1.5, 0, 0], [-1.35, -0.18, 0.13]])
    v = jnp.array([[1.8, -0.15, 0.15], [2.0, 0, 0], [2.2, 0.15, -0.15]])
    roll = jnp.deg2rad(jnp.array([-30.0, 0, 30.0]))
    path = jax.jit(reference.plan)(p, v, roll)
    assert path.shape == (33, 3, 10)
    np.testing.assert_allclose(path[0, :, :6], jnp.concatenate([p, v], -1), atol=1e-6)
    np.testing.assert_allclose(path[20, :, :3], 0, atol=1e-6)
    assert (jnp.diff(path[..., 0], axis=0) > 0).all()
    assert (path[-1, :, 0] > 0.25).all()
    local_v = (task.frame(roll) @ path[20, :, 3:6, None])[..., 0]
    np.testing.assert_allclose(local_v[:, 2], 0, atol=1e-6)
    np.testing.assert_allclose(path[19:22, :, 6], jnp.tile(roll, (3, 1)), atol=1e-6)
    np.testing.assert_allclose(path[19:22, :, 7:9], 0, atol=1e-6)
    commands = jax.jit(reference.feedforward)(path)
    assert commands.shape == (33, 3, 4)
    assert (jnp.abs(commands) <= 1).all() and (commands[..., 3] > 0).all()
    # A lead must hold its endpoint, not read another trajectory or wrap to t=0.
    np.testing.assert_allclose(commands[-1], path[-1, :, 6:] / policy.LIMIT, atol=1e-6)

    def objective(x: jax.Array) -> jax.Array:
        return jnp.sum(reference.plan(x, v, roll)[..., 6:] ** 2)

    assert jnp.isfinite(jax.jit(jax.grad(objective))(p)).all()


def test_flatness_inverse() -> None:
    path = np.asarray(task.sample(jax.random.key(2), 256).ref)
    p, v = path[..., :3], path[..., 3:6]
    roll, pitch = path[..., 6], path[..., 7]
    axis = np.stack([np.sin(pitch) * np.cos(roll), -np.sin(roll), np.cos(pitch) * np.cos(roll)], -1)
    lift = path[..., 9:10] * reference.MAX_THRUST / reference.MASS
    lift -= (reference.DRAG_Z - reference.DRAG) * np.sum(v * axis, axis=-1, keepdims=True)
    u = lift * axis - np.array([0, 0, reference.G])
    # Integral of dv/dt + beta*dp/dt = u is exact for piecewise-linear u.
    actual = np.diff(v, axis=0) + reference.DRAG * np.diff(p, axis=0)
    np.testing.assert_allclose(actual, (u[1:] + u[:-1]) * ph.DT / 2, atol=1e-6)


@jax.jit
def _controls(scene: task.Scene, mode: int) -> jax.Array:
    batch = scene.initial.shape[0]

    def body(carry: tuple, t: jax.Array) -> tuple:
        x, prev, memory = carry
        ref, ff = scene.ref[t], scene.ff[t]
        _, base = policy.observation(x, prev, ref, ff, scene.roll, t)
        pd = policy.command(base, jnp.zeros_like(prev))
        observed, memory = reference.observer_action(x, memory, ref, ff, scene.roll)
        action = jnp.stack([ref[..., 6:], ff, pd, observed])[mode]
        out, ticks = ph.step(x, prev, action, scene.disturbances[t])
        return (out, action, memory), ticks

    initial = (scene.initial, jnp.broadcast_to(ph.NEUTRAL, (batch, 4)), jnp.zeros((batch, 9)))
    _, ticks = jax.lax.scan(body, initial, jnp.arange(task.N))
    metrics = task.assess(ticks, scene)
    # Interpolate the first true x=0 crossing for timing. Collision is still
    # judged using all substeps and support distances, not the center alone.
    x = ticks.reshape(-1, batch, 17)
    i = jnp.argmax(x[..., 0] >= 0, axis=0)
    left, right = x[i - 1, jnp.arange(batch)], x[i, jnp.arange(batch)]
    frac = -left[:, 0] / (right[:, 0] - left[:, 0])
    center = left[:, :3] + frac[:, None] * (right[:, :3] - left[:, :3])
    short = (task.frame(scene.roll) @ center[..., None])[:, 2, 0]
    return jnp.stack([metrics["success"], metrics["margin"], (i + frac) * ph.H, short], -1)


def test_physics_baselines() -> None:
    """Print the untrained ablations from docs/reference.md with pytest -s."""
    sample = jax.jit(lambda domain: task.sample(jax.random.key(12317), 2048, domain=domain))
    for domain in (0.0, 1.0):
        scene = sample(domain)
        for mode, name in enumerate(("direct", "feedforward", "PD", "observer")):
            data = np.asarray(_controls(scene, mode))
            success, margin, time, short = data.T
            assert np.isfinite(data).all() and (time > 0).all()
            print(
                f"{domain=} {name} {int(success.sum())}/{len(data)} "
                f"margin={margin.mean() * 1000:.2f}mm time={time.mean():.5f}s "
                f"short_mae={np.abs(short).mean() * 1000:.2f}mm"
            )
            if name == "observer":
                assert success.mean() > 0.98 and np.abs(short).mean() < 0.008
                assert abs(time.mean() - reference.CROSSING_TIME) < 0.02
