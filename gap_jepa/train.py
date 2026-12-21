"""On-policy latent transition modeling through the Crazyflow plant."""

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax import Array

from flight import actor, camera, sim
from zuanfeng import physics as ph
from zuanfeng import policy, task, vision

from . import filters, spatial

sg = jax.lax.stop_gradient
type _Pair = tuple[Array, Array]
type _Plans = dict[str, Array]
type _Batch = tuple[_Plans, _Pair | None]
type _TrainState = tuple[policy.Params, optax.OptState, policy.Params]


def delta(p: policy.Params, h: Array) -> _Pair:
    """Project the causal GRU state and estimate the desired local tangent."""
    z = h @ p["project.weight"].T + p["project.bias"]
    a = jax.nn.gelu(sg(z) @ p["intent.0.weight"].T + p["intent.0.bias"], approximate=False)
    m = a @ p["intent.2.weight"].T + p["intent.2.bias"]
    return z, m


def shift(p: policy.Params, z: Array, a: Array) -> Array:
    """Predict one latent change from state and normalized physical command."""
    h = jnp.concatenate([z, a], -1) @ p["forward.in"]
    return jax.nn.silu(h) @ p["forward.out"]


def alignment(p: policy.Params, h: Array, u: Array) -> _Pair:
    """Apply forward JEPA and tangent matching on the policy's own trajectories."""
    z, m = delta(p, h)
    a = sg((u[:-1] - p["center"]) / p["scale"])
    next_delta = z[1:] - z[:-1]
    y = sg(next_delta)
    pred = shift(p, z[:-1], a)
    fwd = jnp.mean((pred - y) ** 2)
    shuffled = jnp.mean((shift(p, z[:-1], jnp.roll(a, 1, axis=1)) - y) ** 2)

    def norm(x: Array) -> Array:
        return jnp.sqrt((x * x).sum(-1) + 1e-6)

    m = m[:-1]
    cos = (m * y).sum(-1) / (norm(m) * norm(y))
    tangent = 1.0 - cos.mean() + 2 * jnp.abs(m - y).mean() + jnp.abs(norm(m) - norm(y)).mean()

    def flat(v: Array) -> Array:
        return v.reshape((-1, 64)) - v.mean((0, 1))

    mm = flat(m)
    yy = flat(y)

    def sq(x: Array) -> Array:
        return (x * x).sum()

    cka = sq(mm.T @ yy) / jnp.sqrt(1e-6 + sq(mm.T @ mm) * sq(yy.T @ yy))
    return fwd * 30 + tangent + 0.6 * (1 - cka), jnp.stack(
        [cos.mean(), cka, fwd, shuffled, jnp.mean(y * y)]
    )


def fly(
    p: policy.Params,
    key: Array,
    plans: _Plans,
    core: _Pair | None,
    *,
    cfg: argparse.Namespace,
    training: bool,
) -> _Pair | dict[str, Array]:
    """Use the whole opening for mixed glass shapes and legacy cores for old curricula."""
    b = len(plans["pos"])
    if training and core is not None and cfg.mix:
        v, n = core
        fill = plans["vertices"].shape[1] - v.shape[1]
        padded = jnp.concatenate((v, jnp.repeat(v[:, :1], fill, axis=1)), axis=1)
        mix = jax.random.uniform(jax.random.fold_in(key, 193), (b,)) < cfg.mix
        plans = {
            **plans,
            "vertices": jnp.where(mix[:, None, None], padded, plans["vertices"]),
            "nverts": jnp.where(mix, n, plans["nverts"]),
        }
    domain = cfg.domain
    randomized = training and cfg.randomize
    if randomized:
        domain = jax.random.uniform(jax.random.fold_in(key, 188), (b, 1), minval=0.25, maxval=1.2)
    s, o, kinds = sim.setup(key, b, plans, domain)
    if core is None:
        core = o
    else:
        core = sim.polygon_outline(*core)

    def sense(x: Array, prev: Array, h: Array, i: Array) -> _Pair:
        # Same pixels as the inference path, including uint8 rounding. Freeze the
        # backward camera path at the singularity of the near clipping plane.
        c = jnp.where(x[:, 0:1] < -0.30, x, sg(x))
        rgb = camera.render_led(
            c[:, :3],
            ph.rotation(c),
            s.roll,
            o[2],
            s.sensor_keys[i],
            o[3],
            plans.get("disc"),
            plans.get("to_gate"),
        )
        if training and cfg.exposure:
            gain = jax.random.uniform(
                jax.random.fold_in(key, 200 + i),
                (b, 1, 1, 1),
                minval=1 - cfg.exposure,
                maxval=1 + cfg.exposure,
            )
            rgb = jnp.clip(rgb * gain, 0.0, 1.0)
        q = vision.features(rgb)
        obs = policy._inputs(q, ph.angles(x), prev)
        if "image.weight" in p:
            th = camera.thumbnail(rgb).reshape((b, -1)) / 255
            if training and cfg.straight:
                smooth = (
                    rgb[:, 14:46, 20:60].reshape(b, 16, 2, 20, 2, 3).mean((2, 4)).reshape(b, -1)
                )
                th = smooth + sg(th - smooth)
            obs = jnp.concatenate([obs, th], -1)
        if spatial.enabled(p):
            obs = jnp.concatenate(
                [
                    obs,
                    spatial.features(
                        rgb, ph.angles(x), body=spatial.has_body(p), bank=filters.enabled(p)
                    ),
                ],
                -1,
            )
        return actor.predict(p, obs, h)

    see = jax.checkpoint(sense, prevent_cse=False) if training else sense

    def tick(
        c: tuple[Array, Array, Array], i: Array
    ) -> tuple[tuple[Array, Array, Array], tuple[Array, Array, Array]]:
        x, last, h = c
        a, h = see(x, last, h, i)
        if randomized:
            latency = jax.random.randint(jax.random.fold_in(key, 700 + i), (b, 1), 3, 6)

            def substep(state: Array, pair: _Pair) -> _Pair:
                j, disturbance = pair
                out = ph.tick(state, jnp.where(j < latency, last, a), disturbance)
                return out, out

            x, ticks = jax.lax.scan(substep, x, (jnp.arange(ph.TICKS), s.disturbances[i]))
        else:
            x, ticks = ph.step(x, last, a, s.disturbances[i])
        return (x, a, h), (ticks, h, a)

    init = (s.initial, jnp.broadcast_to(ph.NEUTRAL, (b, 4)), jnp.zeros((b, 64)))
    ticks, h, u = jax.lax.scan(tick, init, jnp.arange(task.N))[1]
    x = ticks.reshape(-1, b, 17)
    if "disc" in plans:
        from flight import shapes

        overlap, margin = shapes.boundary(x, s.roll, o, plans["disc"], plans.get("to_gate"))
    else:
        overlap, margin = camera.boundary(x, s.roll, core)
    clearance = jnp.where(overlap, margin, jnp.inf).min(0)
    ground = (x[..., 2] <= -1.5 + jnp.abs(ph.rotation(x)[..., 2, :]) @ task.BOX).any(0)
    coords = x[..., :3] if "to_gate" not in plans else (plans["to_gate"] @ x[..., :3, None])[..., 0]
    passed = overlap.any(0) & (coords[-1, :, 0] > 0.25)
    valid = jnp.isfinite(x).all((0, 2))
    success = (clearance > 0) & passed & valid & ~ground
    if not training:
        return dict(
            success=success,
            clearance=clearance,
            passed=passed,
            grounded=ground,
            valid=valid,
            kind=kinds,
        )
    # Smooth supervision at all six physics ticks per camera observation. The
    # time weights are detached so the policy cannot win by avoiding the pass.
    weights = sg(jax.nn.softmax(-0.5 * (coords[..., 0] / 0.055) ** 2, axis=0))
    rates = (x[..., 10:12] ** 2).sum(-1)
    near = (
        weights
        * (
            125 * ((coords[..., 1:3] - plans.get("safe_center", 0.0)) ** 2).sum(-1)
            + 0.025 * (x[..., 8:10] ** 2).sum(-1)
            + 0.005 * rates
            + 0.12 * (x[..., 7] - 2.0) ** 2
        )
    ).sum(0)
    deficit = (cfg.reserve - margin) / 0.02
    soft = sg(jax.nn.softmax(jnp.where(overlap, deficit, -500.0) * 5.0, axis=0))
    impact = (soft * jax.nn.softplus(deficit * 2.0) ** 2 * 0.25).sum(0)
    floor = jax.nn.relu(-1.20 - x[..., 2]).max(0)
    missed = jax.nn.relu(0.45 - coords[-1, :, 0])
    smooth = ((u[1:] - u[:-1]) ** 2).sum(-1).mean(0)
    cost = near + cfg.clearance * impact + 0.03 * smooth + 5 * floor**2 + 50 * missed**2
    if randomized:
        cost += 0.055 * smooth + 0.16 * (ph.angles(x[-1]) ** 2).sum(-1) + 0.002 * rates[-1]
    if getattr(cfg, "approach", 0.0):
        from . import transit

        cost += cfg.approach * transit.approach(x, core[0])
    loss = jnp.log1p(cost).mean()
    align, aux = alignment(p, h, u)
    if getattr(cfg, "intercept", 0.0):
        from . import intercept

        states = jnp.concatenate((s.initial[None], ticks[:-1, -1]), 0)
        extra, stats = intercept.loss(p, *delta(p, h), u, states, core[0])
        loss += cfg.intercept * extra
        aux = jnp.concatenate((aux, stats))
    if getattr(cfg, "transit", 0.0):
        from . import transit

        states = jnp.concatenate((s.initial[None], ticks[:-1, -1]), 0)
        extra, stats = transit.loss(p, *delta(p, h), u, states, core[0])
        loss += cfg.transit * extra
        aux = jnp.concatenate((aux, stats))
    if getattr(cfg, "kinematics", 0.0):
        from gap_jepa import motion

        # h[t] encodes the pose before u[t] is applied. Align pose and observation.
        poses = jnp.concatenate((s.initial[None], ticks[:-1, -1]), 0)
        if "to_gate" in plans:
            poses = poses.at[..., :3].set((plans["to_gate"] @ poses[..., :3, None])[..., 0])
        if "disc" in plans:
            poses = poses.at[..., 1:3].add(-plans["safe_center"])
        more, errors = motion.loss(p, delta(p, h)[0], u, poses)
        loss += cfg.kinematics * more
        aux = jnp.concatenate((aux, errors))
    if getattr(cfg, "clearance_transition", 0.0):
        from gap_jepa import clearance as forecast

        poses = jnp.concatenate((s.initial[None], ticks[:-1, -1]), axis=0)
        m0 = camera.boundary(s.initial, s.roll, core)[1]
        margins = jnp.concatenate((m0[None], margin.reshape(task.N, ph.TICKS, b)[:-1, -1]), axis=0)
        extra, stats = forecast.loss(p, delta(p, h)[0], u, poses, margins, core[0], core[3])
        loss += cfg.clearance_transition * extra
        aux = jnp.concatenate((aux, stats))
    return loss + cfg.aux * align, jnp.concatenate(
        [jnp.array([loss, success.mean(), jnp.median(clearance), align]), aux]
    )


def load_plans(path: Path) -> _Batch:
    """Load scene initial conditions and perimeters only, excluding teacher actions."""
    with np.load(path) as f:
        data = {k: f[k] for k in ("pos", "vel", "vertices", "nverts")}
        if "disc" in f:
            if "core_vertices" in f:
                raise ValueError("The full glass outline is required")
            data.update(disc=f["disc"], safe_center=f["safe_center"])
            if "to_gate" in f:
                data["to_gate"] = f["to_gate"]
        core = (f["core_vertices"], f["core_nverts"]) if "core_vertices" in f else None
    return jax.tree.map(jnp.asarray, (data, core))


def save(p: policy.Params, out: Path, check: np.ndarray) -> None:
    """Export an inference-only actor and retain the training predictor separately."""
    out.parent.mkdir(exist_ok=True, parents=True)
    deploy = {k: a for k, a in p.items() if not k.startswith("forward.")}
    np.savez_compressed(
        out,
        **jax.device_get(deploy),
        check_x=check,
        check_u=np.asarray(actor.replay(deploy, check)),
    )
    np.savez_compressed(out.with_suffix(".model.npz"), **jax.device_get(p))


def train(cfg: argparse.Namespace) -> None:
    """Optimize one seed and select strictly on the pilot split."""
    cfg.out.mkdir(exist_ok=True, parents=True)
    name = cfg.out / cfg.name
    with np.load(cfg.init) as f:
        check = f["check_x"]
    p = actor.load(cfg.init)
    assert np.abs(np.asarray(p["action.weight"])).max() == 0.0
    key = jax.random.key(cfg.seed)
    a, b = jax.random.split(key)
    p["forward.in"] = jax.random.normal(a, (68, 128)) * 0.12
    p["forward.out"] = jax.random.normal(b, (128, 64)) * 0.01
    if cfg.resume_predictor:
        with np.load(cfg.init.with_suffix(".model.npz")) as ck:
            for k in p:
                if k.startswith("forward."):
                    p[k] = jnp.asarray(ck[k])
                else:
                    np.testing.assert_array_equal(ck[k], np.asarray(p[k]))
    if getattr(cfg, "kinematics", 0.0):
        from gap_jepa import motion

        motion.initialize(p, key)
    if getattr(cfg, "spatial", False):
        check = spatial.extend(p, check)
    if getattr(cfg, "body", False):
        check = spatial.extend_body(p, check)
    if getattr(cfg, "bank", False):
        check = filters.expand(p, check)
    if getattr(cfg, "clearance_transition", 0.0):
        from gap_jepa import clearance

        clearance.initialize(p, key)
    if getattr(cfg, "transit", 0.0):
        from . import transit

        transit.initialize(p, key)
    if getattr(cfg, "intercept", 0.0):
        from . import intercept

        intercept.initialize(p, key)
    tx = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adam(optax.cosine_decay_schedule(cfg.lr, cfg.steps, alpha=0.10)),
    )
    train = load_plans(cfg.train)
    pilot = load_plans(cfg.pilot)
    if getattr(cfg, "clearance_transition", 0.0):
        if train[1] is None or not np.isin(np.asarray(train[1][1]), [4, 12]).all():
            raise ValueError("Use the pocket curriculum with rectangular and elliptical cores")
    if getattr(cfg, "transit", 0.0) or getattr(cfg, "approach", 0.0):
        if train[1] is None or not np.all(np.asarray(train[1][1]) == 4):
            raise ValueError("Expected a rectangular inner target")
    print(jax.devices(), cfg, flush=True)

    @jax.jit
    def update(carry: _TrainState, i: Array) -> tuple[_TrainState, Array]:
        p, state, ema = carry
        k1, k2 = jax.random.split(jax.random.fold_in(key, i))
        ids = jax.random.randint(k1, (cfg.batch,), 0, len(train[0]["pos"]))
        batch = jax.tree.map(lambda x: x[ids], train)

        def target(net: policy.Params) -> _Pair:
            return fly(net, k2, *batch, cfg=cfg, training=True)

        (v, stats), grad = jax.value_and_grad(target, has_aux=True)(p)
        for param in ("center", "scale", "action.weight"):
            grad[param] = jnp.zeros_like(grad[param])
        updates, state = tx.update(grad, state, p)
        new = optax.apply_updates(p, updates)
        ema = jax.tree.map(lambda a, b: a + 0.10 * (b - a), ema, new)
        return (new, state, ema), jnp.concatenate((stats, jnp.array([v, optax.global_norm(grad)])))

    @jax.jit
    def validate(p: policy.Params, key: Array, batch: _Batch) -> dict[str, Array]:
        return fly(p, key, *batch, cfg=cfg, training=False)

    def evaluate(p: policy.Params) -> tuple[int, float]:
        rows = []
        for i in range(0, len(pilot[0]["pos"]), 256):
            batch = jax.tree.map(lambda x: x[i : i + 256], pilot)
            rows.append(
                jax.device_get(validate(p, jax.random.fold_in(jax.random.key(402), i), batch))
            )
        full = jax.tree.map(lambda *xs: np.concatenate(xs), *rows)
        return int(full["success"].sum()), float(np.median(full["clearance"]))

    start = time.monotonic()
    best = (-1, -np.inf)
    carry = (p, tx.init(p), p)
    records = []
    metrics = []
    for i in range(cfg.steps + 1):
        if i:
            carry, stats = update(carry, jnp.int32(i))
            metrics.append(stats)
        if i in (0, 1, 10) or i % cfg.interval == 0 or i == cfg.steps:
            summary = np.asarray(jnp.stack(metrics).mean(0)).tolist() if metrics else []
            metrics = []
            if not np.all(np.isfinite(summary)):
                raise ValueError(f"nonfinite gradients {summary}")
            ev = evaluate(carry[2])
            rec = dict(
                step=i,
                pilot=ev[0],
                clearance=ev[1],
                train=summary,
                seconds=round(time.monotonic() - start, 2),
            )
            print(rec, flush=True)
            records.append(rec)
            if cfg.randomize and i == 80:
                save(carry[2], cfg.out / "low" / (cfg.name + ".npz"), check)
            if ev > best:
                best = ev
                save(carry[2], name.with_suffix(".npz"), check)
            name.with_suffix(".json").write_text(
                json.dumps(
                    dict(args=vars(cfg), history=records), default=str, indent=2, allow_nan=False
                )
                + "\n"
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", type=Path, default=Path("trajectory/data/flights.npz"))
    p.add_argument("--pilot", type=Path, default=Path("trajectory/data/pilot.npz"))
    p.add_argument("--init", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--seed", type=int, default=61)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--interval", type=int, default=100)
    p.add_argument("--lr", type=float, default=0.00025)
    p.add_argument("--aux", type=float, default=0.02)
    p.add_argument(
        "--kinematics",
        type=float,
        default=0.0,
        help="Weight of 160 ms motion prediction, training only",
    )
    p.add_argument(
        "--clearance-transition",
        type=float,
        default=0.0,
        help="Extra three-step transition loss on pocket curriculum only",
    )
    p.add_argument("--domain", type=float, default=0.25)
    p.add_argument("--reserve", type=float, default=0.017)
    p.add_argument("--clearance", type=float, default=1.0)
    p.add_argument("--straight", action="store_true")
    p.add_argument(
        "--spatial",
        action="store_true",
        help="Add roll-corrected aperture and line-support channels",
    )
    p.add_argument("--approach", type=float, default=0.0)
    p.add_argument("--intercept", type=float, default=0.0)
    p.add_argument("--transit", type=float, default=0.0)
    p.add_argument("--bank", action="store_true")
    p.add_argument("--body", action="store_true")
    p.add_argument("--exposure", type=float, default=0.0)
    p.add_argument("--resume-predictor", action="store_true")
    p.add_argument(
        "--randomize",
        action="store_true",
        help="Randomize torque, thrust, wind and latency. Penalize terminal attitude and slew.",
    )
    p.add_argument(
        "--mix",
        type=float,
        default=0.0,
        help="Probability of observing the convex core during nonconvex refinement",
    )
    train(p.parse_args())
