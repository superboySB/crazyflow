"""Stronger controls using the same samples, initialization, and deployed corrector."""

import json
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

from zuanfeng import policy

from . import run as mainrun


@jax.jit
def images(actor, key):
    s = mainrun.scene(key, 128, True)
    _, obs, _ = mainrun.record(actor, s)
    return obs[1:]


def trainer(steps, batch):
    opt = optax.adam(optax.cosine_decay_schedule(0.002, steps, alpha=0.05))

    def loss(p, actor, norm, sample, mask, terms, shuffled):
        h, prev, older, side, u, target, visual = sample
        p = dict(p, w0=p["w0"] * mask[:, None])
        estimated = mainrun.estimate(p, norm, h, prev, older, side)
        out, latent = policy._act(actor, jnp.concatenate([estimated, side], -1), h)
        imitation = jnp.mean(((out - u) / policy.ACRO_SCALE) ** 2)
        pred = jnp.mean((latent - jnp.where(shuffled, jnp.roll(target, 1, axis=0), target)) ** 2)
        raw_loss = jnp.mean((estimated - visual) ** 2)
        scores = jnp.array([imitation, pred, raw_loss])
        return jnp.sum(terms * scores), scores

    @jax.jit
    def fit(p, actor, norm, data, key, mask, terms, shuffled):
        def step(carry, i):
            p, state = carry
            index = jax.random.randint(jax.random.fold_in(key, i), (batch,), 0, len(data[0]))
            subset = jax.tree.map(lambda x: x[index], data)
            (_, value), grad = jax.value_and_grad(loss, has_aux=True)(
                p, actor, norm, subset, mask, terms, shuffled
            )
            updates, state = opt.update(grad, state, p)
            return (optax.apply_updates(p, updates), state), value

        (p, _), trace = jax.lax.scan(step, (p, opt.init(p)), jnp.arange(steps))
        return dict(p, w0=p["w0"] * mask[:, None]), trace[-100:].mean(0)

    return fit


TERMS = {
    "combined1": (1.0, 1.0, 1.0),
    "combined10": (1.0, 10.0, 1.0),
    "image03": (1.0, 0.0, 0.3),
    "image3": (1.0, 0.0, 3.0),
    "image1": (1.0, 0.0, 1.0),
    "image10": (1.0, 0.0, 10.0),
    "latent": (0.0, 1.0, 0.0),
    "noaction": (1.0, 10.0, 0.0),
    "nomemory": (1.0, 10.0, 0.0),
    "shuffle": (1.0, 10.0, 0.0),
}


def main():
    parser = mainrun.parser()
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=TERMS,
        default=["image1", "image10", "latent", "noaction", "nomemory", "shuffle"],
    )
    parser.add_argument("--reference", required=True, type=mainrun.Path)
    args = parser.parse_args()
    actor = mainrun.teacher()
    if not mainrun.start(args, actor):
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
        data, norm = mainrun.prepare(actor, seed, args.train_batches)
        targets = [
            images(actor, jax.random.fold_in(jax.random.key(seed), i))
            for i in range(args.train_batches)
        ]
        visual = jnp.concatenate(targets, 1).reshape(-1, 14)
        np.testing.assert_array_equal(visual[:, 8:], data[3])
        data = (*data, visual[:, :8])
        for mode in args.modes:
            mask = np.ones(120, dtype=np.float32)
            if mode == "noaction":
                mask[-4:] = 0.0
            if mode == "nomemory":
                mask[:96] = 0.0
            p, trace = fit(
                mainrun.initial(seed),
                actor,
                norm,
                data,
                jax.random.key(seed + 20000),
                jnp.asarray(mask),
                jnp.array(TERMS[mode]),
                jnp.bool_(mode == "shuffle"),
            )
            tag = f"seed{seed}-{mode}"
            mainrun.save(args.output / f"{tag}.npz", p, norm)
            flags, margins, row = mainrun.assess(actor, p, norm, args)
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
