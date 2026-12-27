"""Paired evaluation of frozen controllers in the original flight configurations."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np
import yaml

from . import policy, source
from .control import DEFAULT, geometric
from .world import World, figure

SUITES = ("recovery", "figure_eight", "recovery-heavy", "recovery-noisy")
ALL = (*SUITES, "recovery-no-payload")
KEY = 7463021
HOLD = 250


def scene(name, n=2, length=None):
    folder = source.SRC / "crazymarl/experiments/configs"

    def read(file):
        return yaml.safe_load((folder / (file + ".yaml")).read_text())["flights"]

    options = {**read("default"), **read(name), **read("num_quads/" + str(n))}
    options.pop("num_envs")
    options.pop("auto_reset")
    options.pop("num_quads")
    kind = options.pop("trajectory_type", None)
    steps = length or options["episode_length"]
    options["episode_length"] = steps
    if kind == "figure_eight":
        options["trajectory"] = figure(steps)
    elif kind == "recovery":
        options["trajectory"] = [0.0, 0.0, 1.5]
    if name == "recovery-no-payload":
        options.update(payload_mass=0.0, cable_length=0.0)
    return options


def evaluator(w, steps, keep, mode):
    # Record the pre-integration pose (the official movie samples the same state).
    ids = j.array(w.ids["quad_body_ids"])

    @jax.jit
    def assess(state, actor):
        def step(s, _):
            obs = w.observe(s)
            if mode == "geometric":
                action = geometric(policy.aligned(obs, "free" if not w.env.cfg.payload else mode))
            else:
                action = policy.act(actor, obs, mode)
            nxt, r, terminal = w.advance(s, action)
            pos = nxt.xpos[:, 1, :]
            goal = nxt.metrics["target_position"]
            err = j.linalg.norm(pos - goal, axis=-1)
            finite = j.isfinite(err) & j.isfinite(r) & j.all(j.isfinite(nxt.obs), axis=-1)
            q = nxt.xpos[:, ids, :]
            if w.n > 1:
                sep = j.linalg.norm(q[:, :, None, :] - q[:, None, :, :], axis=-1)
                sep = j.min(sep + j.eye(w.n) * 100.0, axis=(-2, -1))
            else:
                sep = j.full_like(err, 100.0)
            low = j.any(q[..., 2] < 0.05, axis=-1) | (pos[:, 2] < 0.03)
            ground = low & ((nxt.metrics["time"] > 3) | (nxt.cvel[:, 1, 2] < -3.0))
            if not w.env.cfg.payload:
                ground = low & (nxt.metrics["time"] > 1)
            cause = j.where(
                ~finite,
                5,
                j.where(
                    sep < 0.15,
                    1,
                    j.where(
                        j.any(q[..., 2] < pos[:, None, 2] - 0.15, axis=-1), 2, j.where(ground, 3, 4)
                    ),
                ),
            )
            report = dict(
                error=j.where(finite, err, j.inf),
                separation=sep,
                failure=j.where(terminal | (~finite), cause, 0).astype(j.int8),
            )
            trace = dict(
                qpos=s.qpos[:keep],
                goal=goal[:keep],
                payload=pos[:keep],
                act=action[:keep],
                reward=r[:keep],
            )
            return nxt, (report, trace)

        _, (reports, traces) = jax.lax.scan(step, state, None, length=steps)
        return reports, traces

    return assess


def statistics(data, tracking):
    failure = data["failure"]
    steps, n = failure.shape
    died = (failure != 0).any(0)
    first = np.where(died, np.argmax(failure != 0, axis=0), steps)
    reason = failure[first.clip(max=steps - 1), np.arange(n)]
    error = data["error"]
    valid = np.arange(steps)[:, None] < first
    penalty = np.where(valid, np.minimum(error, 3.0), 3.0)
    settled = error[min(500, steps - HOLD) :]
    final = np.where(died, np.nan, error[-HOLD:].mean(0))
    rms = np.where(died, np.nan, np.sqrt((settled**2).mean(0)))
    closest = np.min(np.where(valid, data["separation"], np.inf), 0)
    closest = np.where((first > 0) & (closest < 100.0), closest, np.nan)
    score = rms if tracking else final
    return dict(
        success=score < (0.35 if tracking else 0.2),
        strict=score < 0.1,
        survived=~died,
        first_failure=first,
        code=reason,
        final=final,
        rmse=rms,
        closest=closest,
        penalized=penalty.mean(0),
    )


def summary(rows):
    def mean(field):
        x = rows[field]
        return float(np.nanmean(x)) if np.isfinite(x).any() else None

    return dict(
        count=len(rows["success"]),
        **{k: mean(k) for k in ("success", "strict", "survived", "final", "rmse", "penalized")},
        failures=np.bincount(rows["code"].astype(int), minlength=6)[1:].tolist(),
    )


def policies(args):
    for m in args.methods:
        if m == "geometric":
            yield m, (), m, 0
            continue
        for seed in args.seeds[:1] if m in args.single else args.seeds:
            folder = "residual" if m == "transfer" else m
            path = source.resolve(args.root) / folder / str(seed) / "best.npz"
            actor, step, mode, n = policy.load(path)
            if m == "transfer":
                if n != 2 or mode != "residual" or args.quads not in (1, 3):
                    raise ValueError(
                        "Transfer requires a dual residual checkpoint and 1 or 3 aircraft"
                    )
                if "recovery-no-payload" in args.suites:
                    mode = "free"
            elif n != args.quads:
                raise ValueError(f"Expected {args.quads} quads, got {n} in {path}")
            if (mode == "free") != ("recovery-no-payload" in args.suites):
                raise ValueError(f"{path} and requested scenarios disagree on payload")
            # Use the same compiled graph as CEM for all residual policies.
            if mode == "residual":
                actor = (actor, j.asarray((*DEFAULT, *policy.SCALE), dtype=j.float32))
                mode = "tuned"
            yield f"{m}_{seed}", actor, mode, step


def collect(args):
    out = source.resolve(args.out)
    out.mkdir(exist_ok=False, parents=True)
    data = dict(
        source=source.REV,
        jax=jax.__version__,
        device=jax.devices()[0].device_kind,
        key=args.key,
        count=args.count,
        keep=args.keep,
        seeds=args.seeds,
        quads=args.quads,
        methods=args.methods,
        single=args.single,
        selected={},
        inference_mode={},
        scenarios={},
        results={},
    )
    outcomes = {}
    for name in args.suites:
        config = scene(name, args.quads, args.length)
        w = World(args.quads, flight=True, **config)
        steps = config["episode_length"]
        if steps < HOLD:
            raise ValueError("At least 250 steps required")
        rng = jax.random.PRNGKey(args.key)
        state = jax.jit(lambda k: w.batch(k, args.count))(rng)
        initial = np.asarray(state.qpos)
        fingerprint = hashlib.sha256(initial.tobytes()).hexdigest()
        data["scenarios"][name] = {
            **config,
            "trajectory": name if config["trajectory"] is not None else None,
            "initial_sha256": fingerprint,
        }
        max_thrust = np.asarray(state.metrics["max_thrust"]).reshape(args.count, w.n, 4)
        outcomes[name + "__initial__qpos"] = initial
        outcomes[name + "__initial__height"] = initial[:, 2]
        outcomes[name + "__initial__motor_alpha"] = np.asarray(state.metrics["motor_alpha"])
        outcomes[name + "__initial__thrust"] = max_thrust
        data["results"][name] = {}
        outputs = out / name
        outputs.mkdir()
        funcs = {}
        for tag, actor, mode, step in policies(args):
            if mode not in funcs:
                funcs[mode] = evaluator(w, steps, args.keep, mode)
            start = time.monotonic()
            reports, traces = jax.device_get(funcs[mode](state, actor))
            rows = statistics(reports, name == "figure_eight")
            data["selected"][tag] = step
            data["inference_mode"][tag] = mode
            stats = summary(rows)
            data["results"][name][tag] = stats
            print(name, tag, round(time.monotonic() - start, 2), "s", stats)
            outcomes.update({f"{name}__{tag}__{k}": v for k, v in rows.items()})
            if args.keep:
                traces["failure"] = reports["failure"][:, : args.keep]
                np.savez_compressed(outputs / (tag + ".npz"), **traces)
            (out / "scores.json").write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
    np.savez_compressed(out / "outcomes.npz", **outcomes)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("release"))
    p.add_argument("--methods", nargs="+", default=["geometric", "residual"])
    p.add_argument("--seeds", nargs="+", type=int, default=[11, 29, 47])
    p.add_argument("--single", nargs="*", default=["ippo", "compact"])
    p.add_argument("--quads", type=int, default=2)
    p.add_argument("--suites", nargs="+", choices=ALL, default=list(SUITES))
    p.add_argument("--length", type=int)
    p.add_argument("--count", type=int, default=512)
    p.add_argument("--key", type=int, default=KEY)
    p.add_argument("--keep", type=int)
    p.add_argument("--out", default="outputs/test")
    args = p.parse_args()
    if "recovery-no-payload" in args.suites and (args.quads != 1 or len(args.suites) != 1):
        p.error("Use --quads 1 --suites recovery-no-payload in a separate run.")
    if args.keep is None:
        args.keep = min(16, args.count)
    if not (0 <= args.keep <= args.count and args.count > 0):
        p.error("Require 0 <= keep <= count and count > 0")
    collect(args)


if __name__ == "__main__":
    main()
