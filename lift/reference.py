"""Use the official TFLite rollout and the exact generalizationhelper.py success rule."""

import argparse
import hashlib
import json
import time

import numpy as np

from . import source


def roll(model, out, count, steps, cable_length=None):
    source.start()
    from crazymarl.experiments.plots import generalizationhelper as ref

    cfg = ref.default_env_config.copy()
    seed = cfg.pop("seed")
    cfg["episode_length"] = steps
    if cable_length is not None:
        cfg["cable_length"] = cable_length
    env = ref.jaxmarl.make("multiquad_ix4", **cfg)
    interpreter = ref.load_model(str(model))
    start = time.monotonic()
    _, _, _, done, positions, _ = ref.run_batched_rollout(interpreter, env, count, cfg, seed=seed)
    first = np.argmax(done, axis=0)
    complete = np.where(first > first.shape[0] - 1)[0]
    assert done[-1].all(), "The Brax wrapper should terminate at the episode duration"
    until_timeout = first == steps - 1
    d = np.linalg.norm(positions - np.array([0.0, 0.0, 1.5]), axis=-1)
    late = d[-250:].mean(0)
    valid = until_timeout & (late < 0.2)
    record = dict(
        source=source.REV,
        seed=seed,
        episode=cfg,
        number=count,
        model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
        first_done_after_batch=len(complete),
        no_early_done=int(until_timeout.sum()),
        recovery=int(valid.sum()),
        wall_s=time.monotonic() - start,
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "reference.json").write_text(json.dumps(record, indent=2) + "\n")
    np.savez_compressed(
        out / "reference.npz", first=first, late=np.where(until_timeout, late, np.nan)
    )
    print(record)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="release/actor.tflite")
    p.add_argument("--out", default="outputs/reference")
    p.add_argument("--count", type=int, default=1000)
    p.add_argument("--steps", type=int, default=2500)
    p.add_argument("--cable-length", type=float, help="Optional sensitivity test in meters")
    a = p.parse_args()
    if not (0 < a.count < a.steps and a.steps >= 250):
        p.error("Expected 0 < count < steps and at least 250 steps")
    if a.cable_length is not None and a.cable_length <= 0:
        p.error("Cable length must be positive")
    roll(source.resolve(a.model), source.resolve(a.out), a.count, a.steps, a.cable_length)


if __name__ == "__main__":
    main()
