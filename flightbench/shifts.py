"""Frozen controller sensitivity to delay, drag and inertia on paired gust trials."""

import argparse
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np

from . import env, evaluate, fast, maps, mpc, net, plant, student, train
from .explore import LABELS

KEY = int(maps.SHA256[24:32], 16)
# Command latency (milliseconds), drag matrix scale, inertia matrix scale
PROFILES = {
    "base": (0, 1.0, 1.0),
    "lag10": (10, 1.0, 1.0),
    "lag20": (20, 1.0, 1.0),
    "lag40": (40, 1.0, 1.0),
    "lag60": (60, 1.0, 1.0),
    "lag80": (80, 1.0, 1.0),
    "lag80pred": (80, 1.0, 1.0),
    "drag75": (0, 0.75, 1.0),
    "drag125": (0, 1.25, 1.0),
    "J75": (0, 1.0, 0.75),
    "J125": (0, 1.0, 1.25),
    "mixed": (20, 1.25, 1.25),
}
DEFAULT = ("mpc", "bend", "route", "robust", "vision")


def perturb(model, drag, inertia):
    p, c = model
    return {
        **p,
        "drag_matrix": p["drag_matrix"] * drag,
        "J": p["J"] * inertia,
        "J_inv": p["J_inv"] / inertia,
    }, c


def schedule(old, new, delay):
    return j.where(j.arange(plant.TICKS)[:, None, None] * 2 < delay, old, new)


def predict(bank, model, weights, f, mode, last):
    """Predict one queued period without using the unknown wind or mass."""
    body, _ = plant.advance(model, f.body, last, j.ones_like(f.mass), j.zeros_like(f.wind))
    state = f._replace(body=body, age=f.age + 1)
    if mode == "vision":
        # The depth rays and gate index are still the current observation.
        # There is no access to a depth map at the forecasted pose.
        obs = j.column_stack((student.observe(bank, state, "imu"), env.rays(bank, f)))
        return j.zeros_like(f.previous), student.decode(model, body, student.predict(weights, obs))
    if mode != "mpc":
        state = state._replace(progress=env.project(bank, f.scene, f.progress, body.pos))
    return evaluate.policy(bank, model, weights, state, mode)


def simulator(model, mode, compensate):
    @jax.jit
    def fly(bank, f, weights, profile):
        delay, drag, inertia = profile
        physical = perturb(model, drag, inertia)
        prev = j.zeros_like(f.previous).at[:, 2].set(bank["yaw"][f.scene])
        prev = prev.at[:, 3].set(9.81 * model[0]["mass"])

        def step(carry, _):
            f, last = carry
            if compensate:
                a, cmd = predict(bank, model, weights, f, mode, last)
            else:
                a, cmd = evaluate.policy(bank, model, weights, f, mode)
            applied = schedule(last, cmd, delay)
            g, (_, trace, _) = env.transition(bank, physical, f, a, record=True, explicit=applied)
            pose = j.concatenate([part[4::5] for part in trace], axis=-1)
            return (g, cmd), (trace[0], pose)

        _, trace = jax.lax.scan(step, (f, prev), None, length=env.LIMIT)
        return tuple(j.moveaxis(x.reshape(-1, *x.shape[2:]), 1, 0) for x in trace)

    return fly


def table(out, groups, data):
    lines = [
        "# 控制延迟与机体偏差",
        "",
        "以同一批阵风起点、质量和风向重放全部工况。表中为逐门成功率，单位为百分数。"
        "lag 表示高层命令的额外毫秒延迟，drag 和 J 的数字表示机体阻力矩阵与惯量矩阵"
        "相对标称值的百分数。mixed 同时加 20 ms 延迟，把阻力和惯量放大至 125%。",
        "",
        "lag80pred 让控制器用标称机体和已经排队的命令预测 80 ms 后的状态。"
        "预测不知道实际风、质量或未来深度，仿真中可用当前电机转速和控制器历史。",
        "",
        "工况 | " + " | ".join(LABELS.get(k, k) for k in groups),
        "--- | " + " | ".join("---:" for _ in groups),
    ]
    for profile in PROFILES:
        row = [profile]
        for tags in groups.values():
            rate = np.mean([data["results"][tag][profile]["success"] for tag in tags])
            row.append(f"{rate * 100:.2f}")
        lines.append(" | ".join(row))
    (out / "shift.md").write_text("\n".join(lines) + "\n")


def main(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--maps", default=maps.DEFAULT)
    p.add_argument("--root", type=Path, default=Path("release"))
    p.add_argument("--policies", nargs="+", default=DEFAULT, choices=DEFAULT)
    p.add_argument("--out", type=Path, default=Path("outputs/shifts"))
    p.add_argument("--seeds", type=int, nargs="+", default=[11, 29, 47])
    p.add_argument("--repeats", type=int, default=32)
    args = p.parse_args(argv)
    if args.repeats < 1:
        p.error("Expected positive repeats")
    args.out.mkdir(parents=True, exist_ok=False)
    config = plant.tables()
    model = plant.setup(config)
    bank = env.load(args.maps)
    checker = evaluate.Checker(args.maps)
    if "mpc" in args.policies:
        bank["spline"], _ = fast.prepare(args.maps, checker)
        mpc.prepare(bank)
    n = 8 * args.repeats
    noise = np.random.default_rng(KEY).uniform(-1, 1, (n, 14)).astype(np.float32)
    f = env.reset(bank, model, j.arange(n) % 8, j.asarray(noise), "gust")
    starts = jax.device_get(f.body)
    counts = dict.fromkeys(PROFILES, args.repeats)
    data = dict(test_key=KEY, seeds=args.seeds, counts=counts, profiles=PROFILES, results={})
    outcomes = {}
    groups = {}
    sims = {}
    for name in args.policies:
        baseline = name in ("mpc", "bend")
        groups[name] = []
        for seed in [None] if baseline else args.seeds:
            tag = name if baseline else f"{name}_{seed}"
            groups[name].append(tag)
            if baseline:
                weights, mode = (), name
            else:
                weights, mode, tables, _ = net.load(args.root / name / str(seed) / "best.npz")
                if tables != config:
                    p.error("This experiment assumes nominal calibration")
            report = {}
            examples = {}
            rows = []
            for label, profile in PROFILES.items():
                key = mode, label == "lag80pred"
                if key not in sims:
                    sims[key] = simulator(model, *key)
                pos, trace = jax.device_get(sims[key](bank, f, weights, j.asarray(profile)))
                block = [checker.score(pos[i], trace[i], i % 8, starts.pos[i]) for i in range(n)]
                report[label] = evaluate.metrics(block)
                rows.extend(block)
                if seed in (None, args.seeds[0]):
                    for i in range(8):
                        end = block[i]["stop"] // 5 + 1
                        initial = np.r_[starts.pos[i], starts.quat[i], np.zeros(6)]
                        examples[f"{label}_{i}"] = np.vstack([initial, trace[i, :end]]).astype(
                            np.float32
                        )
            if examples:
                np.savez_compressed(args.out / f"{tag}.npz", **examples)
            for k in rows[0]:
                outcomes[f"{tag}__{k}"] = np.asarray([r[k] for r in rows]).reshape(-1, 8)
            data["results"][tag] = report
            print(tag, np.round([v["success"] for v in report.values()], 3), flush=True)
            train.write(args.out / "scores.json", data)
    np.savez_compressed(args.out / "outcomes.npz", **outcomes)
    table(args.out, groups, data)
