"""Compare the compact carry to an unmodified JaxMARL single-agent dictionary API."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np
from PIL import Image

from . import source
from .world import World, pack, training


def run(seed, n, steps, out, unladen=False):
    source.start()
    import jaxmarl

    cfg = training(n, unladen)
    original = jaxmarl.make("multiquad_ix4", auto_reset=False, **cfg)
    w = World(n, free=unladen)
    key = jax.random.PRNGKey(seed)
    obs, full = original.reset(key)
    packed = jax.jit(w.reset)(key)
    compare = jax.jit(w.step)
    random = jax.random.uniform(key, (steps, n, 4), minval=0.25, maxval=0.68)
    peak = {}

    def diff(label, a, b):
        x = np.asarray(a, dtype=np.float64)
        y = np.asarray(b, dtype=np.float64)
        np.testing.assert_allclose(
            x, y, atol=0.003 if label == "warm" else 5.0e-5, rtol=1.0e-5, err_msg=label
        )
        peak[label] = max(peak.get(label, 0.0), float(np.abs(x - y).max()))

    def verify(obs, full, packed):
        reference = pack(full)
        for k in packed._fields:
            if k == "metrics":
                for field, a in reference.metrics.items():
                    diff("metrics/" + field, a, packed.metrics[field])
            else:
                diff(k, getattr(reference, k), getattr(packed, k))
        diff("observation", j.stack([obs[k] for k in original.agents]), w.observe(packed))

    verify(obs, full, packed)
    frame = original.render([full], camera="track", width=960, height=540)[0]
    out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(frame).save(out / "initial.png")
    result = dict(
        commit=source.REV,
        seed=seed,
        quads=n,
        payload=not unladen,
        steps=steps,
        device=jax.devices()[0].device_kind,
        jax=jax.__version__,
        initial_qpos=np.asarray(full.pipeline_state.qpos).tolist(),
    )
    free = packed
    drift = []
    for u in random:
        reference = pack(full)
        action = dict(zip(original.agents, u, strict=True))
        obs, full, r, done, _ = original.step_env(key, full, action)
        packed, rew, end = compare(reference, u)
        free, _, _ = compare(free, u)
        drift.append(float(np.max(np.abs(np.asarray(free.qpos) - np.asarray(packed.qpos)))))
        verify(obs, full, packed)
        diff("reward", r["__all__"], rew)
        diff("done", done["__all__"], end)
    result.update(
        free_rollout_qpos_max=max(drift),
        max_abs_error=peak,
        final_qpos=np.asarray(packed.qpos).tolist(),
    )
    (out / "parity.json").write_text(json.dumps(result, indent=2) + "\n")
    print(peak)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--quads", type=int, default=2)
    p.add_argument("--free", action="store_true")
    p.add_argument("--steps", type=int, default=128)
    p.add_argument("--out", type=Path, default=Path("outputs/parity"))
    args = p.parse_args()
    run(args.seed, args.quads, args.steps, source.resolve(args.out), args.free)


if __name__ == "__main__":
    main()
