"""Next-step prediction on native paired views with matched gradient and action controls."""

import argparse
import json
from collections.abc import Callable
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from experiments.gap.followup import run
from experiments.gap.fov import native_fit, study
from experiments.gap.run import STOP, Head, predict
from zuanfeng import policy

# Current visual coefficient, prediction gradient to corrector, head sees current action.
MODES = {
    "ctrl": (1.0, 0.0, 1.0),
    "vf": (1.0, 10.0, 1.0),
    "nof": (1.0, 10.0, 0.0),
    "f": (0.0, 10.0, 1.0),
}


def dataset(actor: policy.Params, path: Path) -> tuple[jax.Array, ...]:
    """Pair triggered narrow views with current and next full-view teacher states."""
    with np.load(path) as file:
        full, crop, angles = [jnp.asarray(file[key][:21]) for key in ("full", "crop", "angles")]
        gate = file["gate"][:20].copy()
    gate[0] = False
    x, y, h, u = native_fit.replay(actor, full, crop, angles)
    last = policy._act(actor, policy._inputs(full[20], angles[20], u[19]), h[19])[1]
    future = jnp.concatenate((h[1:], last[None]), 0)
    return tuple(jnp.asarray(np.asarray(item)[gate]) for item in (x, y, h, u, future))


def head_init(seed: int) -> Head:
    """Initialize the residual predictor for a GRU state and a four-component action."""
    k, k2 = jax.random.split(jax.random.key(seed + 10000))
    return (
        jax.random.normal(k, (100, 96)) * 0.1,
        jnp.zeros(96),
        0.01 * jax.random.normal(k2, (96, 96)) / 96**0.5,
        jnp.zeros(96),
    )


def loss(
    trainable: tuple[dict[str, jax.Array], Head],
    fixed: dict[str, jax.Array],
    actor: policy.Params,
    rows: tuple[jax.Array, ...],
    coef: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Compute the training objective and five diagnostics for one prediction mode."""
    p, head = trainable
    x, y, h, u, future = rows
    side = jnp.concatenate([x[:, 112:114], x[:, 116:120]], -1)
    q = x[:, 120:] + study.forward({**p, **fixed}, x)
    cmd, z = policy._act(actor, jnp.concatenate([q, side], -1), x[:, :96])
    action = jnp.mean(((cmd - u) / policy.ACRO_SCALE) ** 2)
    visual = jnp.mean((q - y) ** 2)
    current = jnp.mean((z - h) ** 2)
    src = STOP(z) + coef[1] * (z - STOP(z))
    a = jnp.where(coef[2] > 0, STOP(cmd), policy.OFFSET)
    pred = predict(head, src, a)
    err = jnp.mean((pred - future) ** 2)
    return action + coef[0] * visual + err, jnp.stack(
        (action, visual, current, err, jnp.mean((z - future) ** 2))
    )


def trainer(steps: int, batch: int) -> Callable[..., tuple[dict[str, jax.Array], Head, jax.Array]]:
    """Compile a parallel fit that shares minibatch indices across prediction modes."""
    tx = optax.adam(optax.cosine_decay_schedule(0.002, steps, alpha=0.05))

    def fit(
        start: dict[str, jax.Array],
        head: Head,
        actor: policy.Params,
        rows: tuple[jax.Array, ...],
        key: jax.Array,
        coef: jax.Array,
    ) -> tuple[dict[str, jax.Array], Head, jax.Array]:
        fixed = {k: start[k] for k in ("mean", "scale")}
        p = {k: v for k, v in start.items() if k not in fixed}

        def step(
            carry: tuple[tuple[dict[str, jax.Array], Head], optax.OptState], i: jax.Array
        ) -> tuple[tuple[tuple[dict[str, jax.Array], Head], optax.OptState], jax.Array]:
            params, m = carry
            idx = jax.random.randint(jax.random.fold_in(key, i), (batch,), 0, len(rows[0]))
            sample = tuple(x[idx] for x in rows)
            (_, metrics), g = jax.value_and_grad(loss, has_aux=True)(
                params, fixed, actor, sample, coef
            )
            update, m = tx.update(g, m, params)
            return (optax.apply_updates(params, update), m), metrics

        start = (p, head)
        ((p, head), _), stats = jax.lax.scan(step, (start, tx.init(start)), jnp.arange(steps))
        return {**fixed, **p}, head, stats[-100:].mean(0)

    return jax.jit(jax.vmap(fit, in_axes=(None, None, None, None, None, 0)))


def main() -> None:
    """Train each prediction mode and save its weights and held-out diagnostics."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("outputs/roi-native-pred"))
    ap.add_argument("--train", type=Path, default=Path("outputs/roi-native-train.npz"))
    ap.add_argument("--probe", type=Path, default=Path("outputs/roi-native-probe.npz"))
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(351, 357)))
    ap.add_argument("--steps", type=int, default=16000)
    ap.add_argument("--batch", type=int, default=512)
    args = ap.parse_args()
    args.out.mkdir(parents=True)
    actor = run.teacher()
    rows = dataset(actor, args.train)
    held = dataset(actor, args.probe)
    cfg = dict(**vars(args), train_windows=len(rows[0]), probe_windows=len(held[0]), modes=MODES)
    (args.out / "config.json").write_text(json.dumps(cfg, indent=2, default=str) + "\n")
    print(cfg)
    fit = trainer(args.steps, args.batch)
    results = []
    metrics = jax.jit(lambda p, head, coef: loss((p, head), {}, actor, held, coef)[1])
    for seed in args.seeds:
        init = study.initialize(seed, rows[0].mean(0), jnp.maximum(0.02, rows[0].std(0)))
        params, heads, trace = fit(
            init,
            head_init(seed),
            actor,
            rows,
            jax.random.key(seed + 9300),
            jnp.array(list(MODES.values())),
        )
        for i, (mode, coef) in enumerate(MODES.items()):
            tag = f"seed{seed}-{mode}"
            p, head = jax.tree.map(lambda x: x[i], (params, heads))
            probe = np.asarray(metrics(p, head, jnp.array(coef)))
            assert np.isfinite(probe).all()
            np.savez_compressed(args.out / (tag + ".npz"), **jax.device_get(p))
            np.savez_compressed(args.out / (tag + "-head.npz"), *jax.device_get(head))
            row = dict(model=tag, train=np.asarray(trace[i]).tolist(), probe=probe.tolist())
            print(row)
            results.append(row)
            (args.out / "results.json").write_text(
                json.dumps(results, indent=2, allow_nan=False) + "\n"
            )


if __name__ == "__main__":
    main()
