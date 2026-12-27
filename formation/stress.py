"""Post-hoc robustness curves. No training, selection or new random worlds."""

import json

import jax

from . import episode, report, task

METHODS = ("full", "mabptt", "stencil", "potential")
# Scale the same dense test scenes, one factor at a time.
CASES = {
    "base": (0, 1.0, 1.0),
    "lag20": (1, 1.0, 1.0),
    "lag60": (3, 1.0, 1.0),
    "lag100": (5, 1.0, 1.0),
    "lag200": (10, 1.0, 1.0),
    "twice": (0, 2.0, 1.0),
    "triple": (0, 3.0, 1.0),
    "faster": (0, 1.0, 1.5),
    "fastest": (0, 1.0, 2.0),
}


def perturb(scene, amplitude, speed):
    """Scale physical deviations about nominal values without drawing new noise."""
    target = task.slots("triangle")
    return scene._replace(
        initial=target + amplitude * (scene.initial - target),
        rpy=scene.rpy * amplitude,
        variation=1 + (scene.variation - 1) * amplitude,
        wind=scene.wind * amplitude,
        velocity=scene.velocity * speed,
    )


def run_method(args, tables, name, scenes):
    """Replay the same dense worlds at each delay or disturbance setting."""
    trials = []
    seeds = [0] if name in report.BASELINES else args.seeds
    for i, seed in enumerate(seeds):
        actor, plant, sensor, method, metadata = report.load_run(args.root, name, seed, tables)
        if i == 0:
            fixed = plant

            @jax.jit
            def run(net, scene, lag):
                return episode.rollout(
                    net,
                    fixed,
                    jax.random.key(0),
                    scene,
                    "triangle",
                    sensor=sensor,
                    method=method,
                    lag_ticks=lag,
                )[0]
        elif plant != fixed:
            raise ValueError("Expected all seeds to share a physical model")
        row = dict(seed=seed, step=metadata["step"], cases={})
        for case, (lag, _, _) in CASES.items():
            metrics = jax.device_get(run(actor, scenes[case], lag))
            values = report.aggregate(metrics)
            row["cases"][case] = {
                k: values[k]
                for k in (
                    "success",
                    "clean",
                    "slot_error",
                    "column",
                    "ball",
                    "crash",
                    "pair",
                    "min_y",
                )
            }
            print(name, seed, case, values["success"], values["crash"], flush=True)
        trials.append(row)
    output = dict(
        name=name, suite="dense", count=args.count, seed=report.SEED, conditions=CASES, rows=trials
    )
    (args.output / f"stress-{name}.json").write_text(json.dumps(output, indent=2) + "\n")


def stress(args, tables):
    """Run one-factor stress sweeps on the published policies and fixed rule."""
    world = report.test_scene("dense", args.count)
    scenes = {
        case: world if a == b == 1.0 else perturb(world, a, b) for case, (_, a, b) in CASES.items()
    }
    args.output.mkdir(exist_ok=True, parents=True)
    for name in METHODS:
        if name in args.groups:
            run_method(args, tables, name, scenes)
