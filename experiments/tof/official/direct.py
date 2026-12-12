"""First-action Direct and matched controls in the native JAX simulator."""

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import config, teacher_params
from eval import make_evaluator

from crazyflow.tof.env import ToFEnv


def read(path):
    with np.load(path, allow_pickle=False) as w:
        return {
            k: jnp.asarray(w[k])
            for k in w.files
            if "num_batches_tracked" not in k
            and not k.startswith(("model.predictor.", "model.pred_proj."))
        }


def dense(p, name, x):
    return x @ p[name + ".weight"].T + p[name + ".bias"]


def encode(p, x):
    for i in (0, 2, 4):
        x = jax.nn.elu(dense(p, f"model.encoder.net.{i}", x))
    return x


def project(p, h):
    n = "model.projector.net."
    y = dense(p, n + "0", h)
    y = (y - p[n + "1.running_mean"]) * jax.lax.rsqrt(p[n + "1.running_var"] + 1e-5)
    y = y * p[n + "1.weight"] + p[n + "1.bias"]
    return dense(p, n + "3", jax.nn.gelu(y, approximate=False))


def command(p, x, prev, mode):
    h = encode(p, x)
    z = project(p, h)
    goal = dense(p, "guide.4", jax.nn.elu(dense(p, "guide.2", jax.nn.elu(dense(p, "guide.0", x)))))
    displacement = project(p, encode(p, goal)) - z
    m = jnp.where(mode == 1, 0.0, displacement)
    key = "model.action_encoder."
    pa = prev @ p[key + "patch_embed.weight"][:, :, 0].T + p[key + "patch_embed.bias"]
    emb = dense(p, key + "embed.2", jax.nn.silu(dense(p, key + "embed.0", pa)))
    y = jnp.concatenate([z, m, z * m, emb], -1)
    n = "model.intent_actor.net."
    for i in (0, 4, 8):
        a = dense(p, n + str(i), y)
        a = a - a.mean(-1, keepdims=True)
        a = a * jax.lax.rsqrt((a * a).mean(-1, keepdims=True) + 1e-5)
        y = jax.nn.gelu(
            a * p[n + str(i + 1) + ".weight"] + p[n + str(i + 1) + ".bias"], approximate=False
        )
    action = dense(p, n + "11", y)[:, :4]
    return jnp.where(mode == 0, jnp.tanh(dense(p, "head", h)), action)


def mask(keep):
    v = np.ones(344, np.float32)
    if not keep:
        v[:280].reshape(10, 28)[:, 20:24] = 0.0
    return jnp.array(v)


def policy(payload, state):
    p, mean, std, feature_mask, mode = payload
    x = ((state.obs - mean) / std) * feature_mask
    a = state.last_action
    prev = jnp.where(state.steps[:, None] > 0, a.at[:, 3].set(2 * a[:, 3] - 1), 0.0)
    u = command(p, x, prev, mode)
    return jnp.arctanh(jnp.clip(u, -0.999999, 0.999999))


def probe_data(teacher, split, worlds):
    with np.load(f"outputs/teacher/{teacher}-{split}.npz") as f:
        x, y, done, u = [f[k][:, :worlds] for k in ("x", "labels", "done", "u")]
    ok = ~np.logical_or.reduce([done[i : len(done) - 7 + i] for i in range(7)])
    previous = np.zeros_like(u)
    previous[1:] = np.where(done[:-1, :, None], 0.0, u[:-1])
    return x[:-7][ok], y[6:-1][ok], u[:-7][ok], previous[:-7][ok]


@jax.jit
def features(p, x, feature_mask):
    return encode(p, x * feature_mask)


def probe(p, data, feature_mask):
    (x, y, _, _), (test, truth, _, _) = data
    h = np.asarray(features(p, x, feature_mask), dtype=float)
    z = np.asarray(features(p, test, feature_mask), dtype=float)
    h_mean = h.mean(0)
    h -= h_mean
    y = y.astype(float)
    gram = h.T @ h / len(h)
    coeff = np.linalg.solve(gram + 1e-4 * np.eye(32), h.T @ (y - y.mean(0)) / len(h))
    residual = (z - h_mean) @ coeff + y.mean(0) - truth
    r = 1 - (residual**2).mean(0) / truth.astype(float).var(0)
    target = np.arctanh(np.clip(data[0][2].astype(float), -0.999999, 0.999999))
    avg = target.mean(0)
    coef = np.linalg.solve(gram + 1e-4 * np.eye(32), h.T @ (target - avg) / len(x))
    fitted = {
        **p,
        "head.weight": jnp.asarray(coef.T, dtype=jnp.float32),
        "head.bias": jnp.asarray(avg - h_mean @ coef, dtype=jnp.float32),
    }
    return fitted, dict(
        v_r2=r[:3].mean(),
        clearance_r2=r[3],
        distance_r2=r[4],
        fit_windows=len(x),
        test_windows=len(test),
    )


def modes(variant, extra):
    if variant == "plain":
        return [("plain", 0)]
    if variant == "actor":
        return [("actor", 1)]
    return [(variant, 2)] + ([(variant + "-zero", 1)] if extra else [])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inputs", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--map", type=int, default=9413)
    ap.add_argument("--seed", type=int, default=111)
    ap.add_argument("--worlds", type=int, default=1024)
    ap.add_argument("--extra", action="store_true")
    ap.add_argument(
        "--packet",
        type=Path,
        help="One npz with raw obs[344] and previous[4], or no file for closed loop",
    )
    ap.add_argument("--readout", action="store_true")
    ap.add_argument(
        "--plan",
        choices=("confirm", "keep"),
        help="Enumerate expected training runs and wait for unfinished exports",
    )
    args = ap.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    paths = [p for directory in args.inputs for p in sorted(directory.glob("*.npz"))]
    if args.plan:
        sets = (
            zip(args.inputs, ["ppo", "appo"], strict=True)
            if args.plan == "confirm"
            else [(args.inputs[0], "ppo")]
        )
        seeds = range(81, 87 if args.plan == "confirm" else 84)
        pairs = list(sets)
        paths = [
            d / f"{name}-{seed}-{mode}.npz"
            for seed in seeds
            for d, name in pairs
            for mode in ("plain", "actor", "control", "intact", "sadl")
        ]
    assert paths
    run = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    (args.out / "settings.json").write_text(json.dumps(run, default=str, indent=2))
    env = (
        ToFEnv(config(args.map), args.worlds, jax.devices()[0].platform)
        if not args.packet
        else None
    )
    call = jax.jit(command)
    if env:
        initial = env.reset(jax.random.key(args.seed))
        evaluate = make_evaluator(env, True, state_policy=policy)
        np.savez_compressed(
            args.out / "initial.npz",
            maps=np.asarray(initial.map_id),
            goals=np.asarray(initial.goal),
            xyz=np.asarray(initial.sim.states.pos),
        )
    current = None
    datasets = {}
    with (args.out / "results.csv").open("w") as fh:
        writer = None
        for path in paths:
            until = time.monotonic() + 1800
            while args.plan and not path.with_suffix(".json").exists() and time.monotonic() < until:
                time.sleep(2)
            meta = json.loads(path.with_suffix(".json").read_text())
            p = read(path)
            mask_x = mask(meta["keep"])
            name = meta["teacher"]
            if current != name:
                current = name
                teacher = teacher_params(name)
                mu = teacher["obs_mean"]
                std = jnp.sqrt(teacher["obs_var"]) + 0.01
                if env:
                    if name not in datasets:
                        datasets[name] = (
                            probe_data(name, "train", meta["worlds"]),
                            probe_data(name, "probe", None),
                        )
                    data = datasets[name]
            if args.packet:
                with np.load(args.packet) as d:
                    x, previous = d["obs"], d["previous"]
                assert x.shape == (344,) and previous.shape == (4,)
                mode = 0 if meta.get("aux") is not None else modes(meta["variant"], False)[0][1]
                u = call(p, (x[None] - mu) / std * mask_x, previous[None], mode)
                print(path.stem, "tanh command", np.asarray(u).clip(-0.999999, 0.999999).tolist())
                continue
            fitted, stats = probe(p, data, mask_x)
            test, _, u, prev = data[1]
            todo = (
                [(meta["variant"], 0)]
                if meta.get("aux") is not None
                else modes(meta["variant"], args.extra)
            )
            if args.readout:
                todo.append((meta["variant"] + "-linear", 0))
            for variant, mode in todo:
                if variant.endswith("-linear"):
                    p = fitted
                predicted = call(p, jnp.asarray(test) * mask_x, prev, mode)
                mse = float(jnp.mean((jnp.clip(predicted, -0.999999, 0.999999) - u) ** 2))
                score, steps, outcome = jax.device_get(
                    evaluate((p, mu, std, mask_x, mode), initial)
                )
                assert np.isfinite(score).all() and (steps > 0).all()
                model = f"{name}-{meta['seed']}-{variant}"
                np.savez_compressed(
                    args.out / f"{model}.npz", outcome=outcome, steps=steps, score=score
                )
                counts = dict(
                    zip(
                        ["timeout", "success", "collision", "unstable", "invalid"],
                        np.bincount(outcome, minlength=5),
                    )
                )
                row = dict(
                    teacher=name,
                    seed=meta["seed"],
                    model=variant,
                    worlds=len(score),
                    **counts,
                    mean_return=score.mean(),
                    command_mse=mse,
                    **stats,
                    checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                )
                if writer is None:
                    writer = csv.DictWriter(fh, fieldnames=list(row), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                fh.flush()
                print(model, counts["success"], mse, stats["v_r2"], flush=True)


if __name__ == "__main__":
    main()
