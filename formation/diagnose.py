"""Audit real and imagined trajectories under common learned policies on independent worlds."""

import json

import jax
import jax.numpy as jnp
import numpy as np
import yaml

from crazyflow.control.transform import motor_force2rotor_vel

from . import episode, imagine, log, policy, report, task, world


def diagnose(args, tables):
    """Measure model drift and rerun selection under a model-inclusive budget."""
    folder = args.root / "world"
    model, meta = log.read(folder / "best.npz")
    cfg = yaml.safe_load(open("config/mabptt.yaml"))
    tables = meta["tables"]
    shape = cfg["shape"]
    target = task.slots(shape)
    physical = tables[0]
    upper = motor_force2rotor_vel(
        jnp.asarray(physical["thrust_max"]), jnp.asarray(physical["rpm2thrust"])
    )
    scene = report.test_scene("wind", args.count)

    @jax.jit
    def audit(actor, scene):
        real, records = episode.rollout(actor, tables, jax.random.key(0), scene, shape, "diagnose")
        labels = tuple(x.reshape(task.H, -1, x.shape[-1]) for x in records)
        drift = world.errors(model, (*labels, world.domain(scene).reshape(-1, 6)))
        start = imagine.initial(scene, tables)
        noise = jnp.zeros((task.H, len(scene.initial), len(target), policy.K))
        _, _, bad = imagine.rollout(
            actor, model, scene, start, target, upper, noise, cfg["bptt"], cfg["sensor"], cfg["aux"]
        )
        prediction = ~bad
        return dict(
            **drift,
            clean_real=real["clean"].mean(),
            clean_predicted=prediction.mean(),
            optimistic=(prediction & ~real["clean"]).mean(),
            pessimistic=(~prediction & real["clean"]).mean(),
        )

    mixed = report.test_scene("mixed", args.count)

    @jax.jit
    def verify(actor, scene):
        return episode.rollout(actor, tables, jax.random.key(0), scene, shape)[0]

    bounded = []
    rows = []
    for name in ("full", "mabptt"):
        for seed in args.seeds:
            actor, params, sensor, _, metadata = report.load_run(args.root, name, seed, tables)
            if sensor != "full" or list(params) != list(tables):
                raise ValueError("Expected the same plant and sensor model")
            if name == "mabptt":
                directory = args.root / name / str(seed)
                history = report.table(directory / "validation.csv")
                extra = metadata["timing"]["world"]["frames"]
                if metadata["timing"]["world"]["sha256"] != report.digest(folder / "best.npz"):
                    raise ValueError("Wrong frozen world model")
                budget = metadata["timing"]["frames"]
                batch = budget // int(history[-1]["step"])
                allowed = [r for r in history if r["step"] * batch + extra <= budget]
                selected = max(allowed, key=lambda x: x["score"])
                file = directory / (
                    "best.npz" if selected["step"] == metadata["step"] else "capped.npz"
                )
                with np.load(file, allow_pickle=False) as z:
                    if z["step"] != selected["step"] or z["result"] != selected["score"]:
                        raise ValueError("Wrong checkpoint under acquisition-inclusive limit")
                actual = jax.device_get(verify(log.read(file)[0], mixed))
                bounded.append(
                    dict(
                        seed=seed,
                        allowed=int(allowed[-1]["step"]),
                        step=int(selected["step"]),
                        frames=int(allowed[-1]["step"] * batch + extra),
                        sha256=report.digest(file),
                        episodes=args.count,
                        success=int(actual["success"].sum()),
                    )
                )
            values = jax.device_get(audit(actor, scene))
            info = {k: float(v) for k, v in values.items()}
            if not np.isfinite(list(info.values())).all():
                raise FloatingPointError(info)
            rows.append(dict(name=name, seed=seed, actor=metadata["sha256"], **info))
            print(name, seed, info, flush=True)
    result = dict(
        rows=rows,
        inclusive_mixed=bounded,
        world=report.digest(folder / "best.npz"),
        suite="wind",
        count=args.count,
        test_seed=report.SEED,
    )
    args.output.mkdir(exist_ok=True, parents=True)
    (args.output / "drift.json").write_text(json.dumps(result, indent=2) + "\n")
