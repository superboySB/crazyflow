"""Export the complete local controller for the original unmodified fly.py interface."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import tensorflow as tf

from . import policy, source
from .control import geometric

OPS = SimpleNamespace(
    sqrt=tf.sqrt,
    sum=tf.reduce_sum,
    mean=tf.reduce_mean,
    stack=tf.stack,
    ones_like=tf.ones_like,
    zeros_like=tf.zeros_like,
    where=tf.where,
    minimum=tf.minimum,
    clip=tf.clip_by_value,
    transpose=tf.transpose,
    concatenate=tf.concat,
    array=tf.constant,
    asarray=tf.constant,
)


def compile_actor(actor, mode, dim):
    scale = policy.SCALE
    gains = None
    if mode == "tuned":
        actor, calibration = actor
        gains = [float(v) for v in calibration[:12]]
        scale = [float(v) for v in calibration[12:]]
        mode = "residual"

    class Controller(tf.Module):
        @tf.function(
            input_signature=[tf.TensorSpec([None, dim], tf.float32, name="observation")],
            autograph=False,
        )
        def act(self, x):
            x = policy.aligned(x, mode, xp=OPS)
            z = policy.features(x, xp=OPS) if mode in ("residual", "free") else x
            for i, (w, b) in enumerate(actor):
                z = tf.linalg.matmul(z, tf.constant(np.asarray(w))) + tf.constant(np.asarray(b))
                if i != len(actor) - 1 or mode in ("residual", "free"):
                    z = tf.tanh(z)
            if mode in ("residual", "free"):
                delta = tf.linalg.matmul(z * tf.constant(scale), tf.constant(policy.MIX))
                z = geometric(x, gains, j=OPS) + delta
            return tf.clip_by_value(z, -1.0, 1.0)

    net = Controller()
    converter = tf.lite.TFLiteConverter.from_concrete_functions(
        [net.act.get_concrete_function()], net
    )
    return converter.convert()


def check(path, actor, mode, dim):
    source.start()
    from crazymarl.experiments.fly import load_model

    m = load_model(str(path))
    errors = {}
    rng = np.random.default_rng(4379)
    for n in [1, 16, 257, 1024]:
        x = rng.uniform(-1.0, 1.0, size=(n, dim)).astype(np.float32)
        x[:, :6] *= 0.5
        ii = m.get_input_details()[0]["index"]
        m.resize_tensor_input(ii, list(x.shape))
        m.allocate_tensors()
        m.set_tensor(ii, x)
        m.invoke()
        y = m.get_tensor(m.get_output_details()[0]["index"])
        expected = np.asarray(policy.act(actor, x, mode))
        errors[str(n)] = float(np.abs(y - expected).max())
        np.testing.assert_allclose(y, expected, atol=1.0e-5)
    return errors


def winner(root):
    """Choose the best primary policy with only validation metrics."""
    candidates = []
    for seed in (11, 29, 47):
        folder = Path(root) / "tuned" / str(seed)
        record = json.loads(source.resolve(folder / "selection.json").read_text())
        # Iteration zero re-evaluates the frozen actor in the same graph as its tuned version.
        candidates.append(
            (record["history"][0]["quality"], Path(root) / "residual" / str(seed) / "best.npz")
        )
    for seed in (11, 29, 47):
        folder = Path(root) / "tuned" / str(seed)
        record = json.loads(source.resolve(folder / "selection.json").read_text())
        candidates.append((record["best"]["quality"], folder / "best.npz"))
    return str(max(candidates, key=lambda x: x[0])[1])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    model = p.add_mutually_exclusive_group()
    model.add_argument("--model")
    model.add_argument("--winner", default="release", help="Root with residual and tuned seeds")
    p.add_argument("--out", default="outputs/actor.tflite")
    args = p.parse_args()
    args.model = args.model or winner(args.winner)
    actor, step, mode, n = policy.load(source.resolve(args.model))
    path = source.resolve(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    dim = 28 + 3 * (n - 1)
    path.write_bytes(compile_actor(actor, mode, dim))
    report = dict(
        source=args.model,
        step=step,
        mode=mode,
        quads=n,
        dimension=dim,
        max_absolute_error=check(path, actor, mode, dim),
    )
    path.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(path, report)


if __name__ == "__main__":
    main()
