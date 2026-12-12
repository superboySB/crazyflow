"""PPO probe only. Check whether a true next-frame action slot makes inversion easy."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import expit, ndtr

# In a 10 x 28 history, a_t is the newest command at t+1 and six slots older at t+7.
LOCAL = slice(9 * 28 + 20, 9 * 28 + 24)
FINAL = slice(3 * 28 + 20, 3 * 28 + 24)
HISTORY = (28 * np.arange(10)[:, None] + np.arange(20, 24)).ravel()


def elu(v):
    return np.maximum(v, 0) + np.expm1(np.minimum(v, 0))


def gelu(v):
    return v * ndtr(v)


def errors(p, x, local, final, target, previous, keep, mean, std):
    """Reimplement the first action independently of JAX and PyTorch."""

    def dense(name, v):
        return v @ p[name + ".weight"].T + p[name + ".bias"]

    def latent(v):
        for i in (0, 2, 4):
            v = elu(dense(f"model.encoder.net.{i}", v))
        key = "model.projector.net."
        v = dense(key + "0", v)
        v = (v - p[key + "1.running_mean"]) / np.sqrt(p[key + "1.running_var"] + 1e-5)
        return dense(key + "3", gelu(v * p[key + "1.weight"] + p[key + "1.bias"]))

    if not keep:
        for obs in (x, local, final):
            obs[:, HISTORY] = 0
    z = latent(x)
    goal = dense("guide.4", elu(dense("guide.2", elu(dense("guide.0", x)))))
    key = "model.action_encoder."
    emb = previous @ p[key + "patch_embed.weight"][:, :, 0].T + p[key + "patch_embed.bias"]
    emb = dense(key + "embed.0", emb)
    emb = dense(key + "embed.2", emb * expit(emb))

    def squared_error(goal_z):
        displacement = goal_z - z
        v = np.concatenate([z, displacement, z * displacement, emb], axis=-1)
        prefix = "model.intent_actor.net."
        for i in (0, 4, 8):
            v = dense(prefix + str(i), v)
            v = v - v.mean(axis=-1, keepdims=True)
            v = v / np.sqrt(np.mean(v * v, axis=-1, keepdims=True) + 1e-5)
            norm = prefix + str(i + 1)
            v = gelu(v * p[norm + ".weight"] + p[norm + ".bias"])
        command = np.clip(dense(prefix + "11", v)[:, :4], -0.999999, 0.999999)
        return np.sum((command - target) ** 2, dtype=np.float64)

    deploy = squared_error(latent(goal))
    one_step = squared_error(latent(local))
    if keep:
        # Change exactly four inputs. Undo t+7 normalization and apply t+1 normalization.
        raw = goal[:, FINAL] * std[FINAL] + mean[FINAL]
        local[:, LOCAL] = (raw - mean[LOCAL]) / std[LOCAL]
    else:
        # The ablated slots stay zero. Also test residuals of the forecast head.
        goal[:, HISTORY] = 0
    return dict(
        deploy=deploy,
        zero=squared_error(z),
        true7=squared_error(latent(final)),
        true1=one_step,
        swap1=squared_error(latent(local)) if keep else one_step,
        guide_remasked=deploy if keep else squared_error(latent(goal)),
    )


def evaluate(path, keep, data, mean, std):
    x, actions, prev, starts, worlds = data
    with np.load(path) as weights:
        p = dict(weights)
    sums = {}
    for offset in range(0, len(starts), 4096):
        t = starts[offset : offset + 4096]
        w = worlds[offset : offset + 4096]
        batch = errors(
            p, x[t, w], x[t + 1, w], x[t + 7, w], actions[t, w], prev[t, w], keep, mean, std
        )
        for key, value in batch.items():
            sums[key] = sums.get(key, 0.0) + value
    if not all(np.isfinite(list(sums.values()))):
        raise ValueError(f"Nonfinite prediction for {path}")
    return {key: value / (len(starts) * 4) for key, value in sums.items()}


def verify_deploy(args, data):
    """Compare the CSV with direct.py on this very probe and these checkpoints."""
    import jax
    from direct import command, mask, read

    x, actions, previous, t, w = data
    run = jax.jit(command)
    differences = []
    with args.verify.open() as handle:
        for row in csv.DictReader(handle):
            keep = row["history"] == "keep"
            folder = args.keep if keep else args.confirm
            path = folder / f"ppo-{row['seed']}-{row['model']}.npz"
            if hashlib.sha256(path.read_bytes()).hexdigest() != row["checkpoint_sha256"]:
                raise ValueError(f"Different checkpoint for {path}")
            out = run(read(path), x[t, w] * mask(keep), previous[t, w], 2)
            pred = np.clip(np.asarray(out), -0.999999, 0.999999)
            mse = np.mean((pred - actions[t, w]) ** 2, dtype=np.float64)
            differences.append(abs(mse - float(row["deploy"])))
    if len(differences) != 18 or not np.all(np.array(differences) < 1e-7):
        raise ValueError(f"Check deploy MSEs: {differences}")
    print(f"Verified 18 checkpoints. Max absolute deploy MSE difference {max(differences):.3g}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--keep", type=Path, default=Path("outputs/official-keep"))
    ap.add_argument("--confirm", type=Path, default=Path("outputs/official-confirm"))
    ap.add_argument("--probe", type=Path, default=Path("outputs/teacher/ppo-probe.npz"))
    ap.add_argument("--verify", type=Path, help="Verify a previously generated CSV with JAX")
    args = ap.parse_args()
    with np.load("assets/trained_policies/crazyflow/policy.npz") as teacher:
        mean = teacher["obs_mean"].reshape(-1)
        std = np.sqrt(teacher["obs_var"].reshape(-1)) + 0.01
    with np.load(args.probe) as probe:
        x, actions, done = probe["x"], probe["u"], probe["done"]
    prev = np.zeros_like(actions)
    prev[1:] = np.where(done[:-1, :, None], 0.0, actions[:-1])
    valid = ~np.logical_or.reduce([done[i : len(done) - 7 + i] for i in range(7)])
    t, w = np.nonzero(valid)
    data = x, actions, prev, t, w
    slot_error = {}
    for lag, slot in [(1, LOCAL), (7, FINAL)]:
        recovered = (x[t + lag, w, slot] * std[slot] + mean[slot]) / 127
        recovered[:, 3] = 2 * recovered[:, 3] - 1
        np.testing.assert_allclose(recovered, actions[t, w], atol=1e-6, rtol=0)
        slot_error[f"slot{lag}_max_abs"] = np.abs(recovered - actions[t, w]).max()
    if args.verify:
        return verify_deploy(args, data)
    writer = None
    for keep, folder in [(True, args.keep), (False, args.confirm)]:
        for seed in (81, 82, 83):
            for variant in ("control", "intact", "sadl"):
                path = folder / f"ppo-{seed}-{variant}.npz"
                meta = json.loads(path.with_suffix(".json").read_text())
                expected = dict(teacher="ppo", seed=seed, variant=variant, keep=keep, steps=1000)
                if any(meta[k] != value for k, value in expected.items()):
                    raise ValueError(f"Unexpected checkpoint metadata for {path}")
                result = evaluate(path, keep, data, mean, std)
                row = dict(
                    history="keep" if keep else "clear",
                    model=variant,
                    seed=seed,
                    windows=len(t),
                    **slot_error,
                    **result,
                    checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                )
                if writer is None:
                    writer = csv.DictWriter(sys.stdout, fieldnames=list(row), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                sys.stdout.flush()


if __name__ == "__main__":
    main()
