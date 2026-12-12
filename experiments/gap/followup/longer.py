"""Action-only scale checks, image-only target, and multi-step action supervision."""

import json
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

from zuanfeng import physics, policy

from . import controls, run


def trainer(steps, batch):
    opt = optax.adam(optax.cosine_decay_schedule(0.002, steps, alpha=0.05))

    def loss(p, actor, norm, sample, mode):
        h, prev, older, side, u, target, visual, history, commands, valid = sample
        estimated = run.estimate(p, norm, h, prev, older, side)
        out, latent = policy._act(actor, jnp.concatenate([estimated, side], -1), h)
        imitation = jnp.mean(((out - u) / policy.ACRO_SCALE) ** 2)
        pred = jnp.mean((latent - target) ** 2)
        image = jnp.mean((estimated - visual) ** 2)
        # Future images & angles are supervised replay inputs for the subsequent
        # three frozen teacher steps, never an input to the correction module.
        additional = 0.0
        for j in range(3):
            next_obs = jnp.concatenate([history[:, j], 3 * (out - physics.NEUTRAL)], axis=1)
            out, latent = policy._act(actor, next_obs, latent)
            error = jnp.mean(((out - commands[:, j]) / policy.ACRO_SCALE) ** 2, axis=-1)
            additional += jnp.mean(jnp.where(valid[:, j], error, 0.0))
        scale = jax.lax.stop_gradient(1 + 10 * pred / jnp.maximum(1e-8, imitation))
        values = jnp.array(
            [
                imitation * 10,
                imitation * scale,
                image,
                imitation + additional,
                imitation + additional + 10 * pred,
                imitation + additional + image,
            ]
        )
        return values[mode], jnp.array([imitation, pred, image, additional, scale])

    @jax.jit
    def fit(p, actor, norm, data, key, mode):
        def step(carry, i):
            p, state = carry
            index = jax.random.randint(jax.random.fold_in(key, i), (batch,), 0, len(data[0]))
            subset = jax.tree.map(lambda x: x[index], data)
            (_, value), grad = jax.value_and_grad(loss, has_aux=True)(p, actor, norm, subset, mode)
            updates, state = opt.update(grad, state, p)
            return (optax.apply_updates(p, updates), state), value

        (p, _), trace = jax.lax.scan(step, (p, opt.init(p)), jnp.arange(steps))
        return p, trace[-100:].mean(0)

    return fit


MODES = ["scale10", "adaptive", "imageonly", "bc4", "bc4hidden", "bc4image"]


def main():
    parser = run.parser()
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--reference", required=True, type=run.Path)
    args = parser.parse_args()
    actor = run.teacher()
    if not run.start(args, actor):
        return
    t0 = time.monotonic()
    fit = trainer(args.steps, args.batch)
    rows, records = [], {}
    cfg = json.loads((args.reference / "config.json").read_text())
    for name in (
        "steps",
        "batch",
        "train_batches",
        "eval_batches",
        "eval_seed",
        "probe_seed",
        "seeds",
    ):
        assert vars(args)[name] == cfg[name]
    reference = np.load(args.reference / "episodes.npz")
    for seed in args.seeds:
        data, norm = run.prepare(actor, seed, args.train_batches)
        targets = [
            controls.images(actor, jax.random.fold_in(jax.random.key(seed), i))
            for i in range(args.train_batches)
        ]
        visual = jnp.concatenate(targets, 1).reshape(-1, 14)
        np.testing.assert_array_equal(visual[:, 8:], data[3])
        indices = jnp.arange(len(visual))[:, None] + jnp.arange(1, 4)[None] * (
            128 * args.train_batches
        )
        valid = indices < len(visual)
        indices = jnp.minimum(indices, len(visual) - 1)
        data = (*data, visual[:, :8], visual[indices, :10], data[4][indices], valid)
        for mode in args.modes:
            p, trace = fit(
                run.initial(seed),
                actor,
                norm,
                data,
                jax.random.key(seed + 20000),
                jnp.int32(MODES.index(mode)),
            )
            tag = f"seed{seed}-{mode}"
            run.save(args.output / f"{tag}.npz", p, norm)
            flags, margins, row = run.assess(actor, p, norm, args)
            records[tag] = flags
            records[tag + "-mm"] = margins * 1000
            ref = reference[f"seed{seed}-weight10"]
            row.update(
                seed=seed,
                mode=mode,
                wins_vs_jepa=int((flags & ~ref).sum()),
                losses_vs_jepa=int((~flags & ref).sum()),
                final_metrics=np.asarray(trace).tolist(),
            )
            print(round(time.monotonic() - t0, 2), json.dumps(row))
            rows.append(row)
            (args.output / "results.json").write_text(
                json.dumps(rows, allow_nan=False, indent=2) + "\n"
            )
            np.savez_compressed(args.output / "episodes.npz", **records)


if __name__ == "__main__":
    main()
