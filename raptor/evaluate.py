"""Compare four controllers on a single deterministic multirate plant clock."""

import argparse
import csv
import json
import time
from dataclasses import asdict
from functools import partial
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np

from . import official, plant
from .cases import VIDEOS, Case, plan
from .official.weights import tensor_digest
from .reference import eight

PHYSICS = 2000
HISTORY = 81
FRAMES = 1800


def inputs(cases):
    def get(*keys):
        return j.array([[getattr(case, k) for k in keys] for case in cases], dtype=j.float32)

    delay = get("obs", "vel", "send").astype(j.int32)
    delay = delay.at[:, 1].set(j.where(delay[:, 1] < 0, delay[:, 0], delay[:, 1]))
    if int(delay.max()) > 40 or int(delay.min()) < 0:
        raise ValueError("Delay outside [0,40] ms")
    hz = get("hz")[:, 0].astype(j.int32)
    return dict(
        factors=get("mass", "drag", "up", "down"),
        wind=get("wind_x", "wind_y", "wind_z"),
        wind_phase=get("phase"),
        init=get("offset", "roll"),
        path=get("period", "radius"),
        drop=get("drop")[:, 0].astype(j.int32),
        stride=PHYSICS // hz,
        ratio=j.where(get("naive")[:, 0] > 0, 1, j.maximum(1, hz // 100)),
        delay=delay * (PHYSICS // 1000),
    )


def select(mask, new, old):
    return jax.tree.map(
        lambda a, b: j.where(mask.reshape(mask.shape + (1,) * (a.ndim - 1)), a, b), new, old
    )


@partial(jax.jit, static_argnames=("ctbr", "frames", "native_min"))
def fly(p, c, s, w, ctbr=False, frames=FRAMES, gains=None, native_min=False):
    n = len(s["stride"])
    args = plant.physical(p, s["factors"])
    dx, roll = s["init"].T
    offset = j.stack((dx, -0.5 * dx, 0.3 * dx), -1)
    x, rate = plant.initial(p, offset, j.stack((roll, -0.3 * roll, 1.2 * roll), -1))
    state = official.reset(w, n)

    def pack(x):
        return j.concatenate(x[:4], -1)

    def buffer(value):
        return j.broadcast_to(value, (HISTORY,) + value.shape)

    start = (
        x,
        state,
        rate,
        rate.command,
        x.rpm,
        buffer(pack(x)),
        buffer(x.rpm),
        j.ones(n, bool),
        j.zeros_like(x.rpm),
        j.zeros_like(x.rpm),
        j.full(n, frames * (PHYSICS // 100), dtype=j.int32),
    )
    rows = j.arange(n)
    lower, upper = plant.limits(p)
    if native_min:
        if not ctbr:
            raise ValueError("Only the CTBR mixer has a separate minimum-speed ablation")
        lower = 0.0

    def tick(carry, i):
        x, state, rate, request, last, obs_queue, cmd_queue, alive, change, sat, stop = carry
        t = i / float(PHYSICS)
        ref = eight(t, *s["path"].T)
        ok = (
            (j.sum((x.pos - ref[:, :3]) ** 2, -1) < 1.0)
            & (x.pos[:, 2] > 0.08)
            & (j.sum(x.omega**2, -1) < 900)
            & (j.sum(x.quat[:, :2] ** 2, -1) < 0.8)
        )
        alive = alive & ok
        slot = i % HISTORY
        obs_queue = obs_queue.at[slot].set(pack(x))
        sense, vel, send = ((i - s["delay"]) % HISTORY).T
        measured = obs_queue[sense, rows]
        perceived = plant.Body(
            measured[:, :3], measured[:, 3:7], obs_queue[vel, rows, 7:10], measured[:, 10:], x.rpm
        )
        cycle = i // s["stride"]
        drop = (s["drop"] > 0) & ((cycle + 1) % j.maximum(1, s["drop"]) == 0)
        decide = (i % s["stride"] == 0) & ~drop
        if ctbr:
            request = select(decide, plant.ctbr(p, perceived, ref, gains), request)

            def inner(_):
                return plant.mix(c, rate, perceived, request, 500)

            cmd, rate = jax.lax.cond(i % (PHYSICS // 500) == 0, inner, lambda _: (last, rate), None)
        else:

            def neural(_):
                new, raw = official.step(
                    w,
                    state,
                    perceived.pos,
                    plant.attitude(perceived),
                    perceived.vel,
                    perceived.omega,
                    ref[:, :3],
                    ref[:, 3:],
                    0.0,
                    s["ratio"],
                )
                if "intermediate" in s:
                    # Diagnostic only. Leave every native GRU commit unchanged.
                    alpha = s["intermediate"][:, None]
                    filtered = state.previous_action + alpha * (
                        new.previous_action - state.previous_action
                    )
                    raw = j.where(
                        (state.phase == 0)[:, None] | (alpha == 1), new.previous_action, filtered
                    )
                    new = new._replace(previous_action=raw)
                return select(decide, new, state), select(decide, plant.rpm(p, raw), last)

            state, cmd = jax.lax.cond(j.any(decide), neural, lambda _: (state, last), None)
        cmd = j.clip(cmd, lower, upper)
        cmd_queue = cmd_queue.at[slot].set(cmd)
        applied = cmd_queue[send, rows]
        wind = s["wind"] * (0.65 + 0.35 * j.sin(t * j.array([1.7, 2.3, 2.9]) + s["wind_phase"]))
        y = plant.substep(args, x, applied, wind, 1.0 / PHYSICS)
        alive = alive & j.isfinite(j.sum(pack(y), -1) + j.sum(y.rpm, -1) + j.sum(cmd, -1))
        stop = j.where(alive, stop, j.minimum(i, stop))
        # Absorbing termination. Store the last finite body and command for replay.
        y = select(alive, y, x)
        cmd = select(alive, cmd, last)
        change = change + j.where(i >= 6 * PHYSICS, j.abs(cmd - last) / (upper - lower), 0.0)
        sat = sat + j.where(
            i >= 6 * PHYSICS, ((cmd <= lower + 0.1) | (cmd >= upper - 0.1)).astype(j.float32), 0.0
        )
        return (y, state, rate, request, cmd, obs_queue, cmd_queue, alive, change, sat, stop)

    ticks = PHYSICS // 100

    def frame(carry, k):
        idx = ticks * k
        x = carry[0]
        after = tick(carry, idx)
        frame = (x.pos, x.quat, x.rpm, after[4], after[7], eight(k * 0.01, *s["path"].T)[:, :3])
        end = jax.lax.fori_loop(idx + 1, idx + ticks, lambda i, a: tick(a, i), after)
        return end, (*frame, j.mean(end[8], axis=-1))

    final, (pos, quat, rpm, cmd, valid, target, tv_acc) = jax.lax.scan(
        frame, start, j.arange(frames)
    )
    return dict(
        pos=pos,
        quat=quat,
        rpm=rpm,
        cmd_rpm=cmd,
        valid=valid,
        target=target,
        tv_acc=tv_acc,
        completed=final[7],
        change=final[8],
        sat=final[9],
        stop=final[10],
    )


def metrics(data, i):
    d = data["pos"][600:, i] - data["target"][600:, i]
    valid = data["valid"][600:, i]
    sq = np.sum(d.astype(float) ** 2, -1)
    passed = bool(data["completed"][i])
    # Failures accrue one metre of squared tracking cost per missing time step.
    penalized = np.sqrt(np.mean(np.where(valid, sq, 1.0)))
    axes = np.sqrt(np.mean(d.astype(float) ** 2, axis=0))
    z = np.ptp(d[:, 2])
    result = dict(
        complete=int(passed),
        penalty_cm=100 * penalized,
        first_failure_s=float(data["stop"][i]) / PHYSICS
        if "stop" in data
        else np.count_nonzero(data["valid"][:, i]) * 0.01,
        first_missing_sample_s=np.count_nonzero(data["valid"][:, i]) * 0.01,
    )
    fields = dict(
        rmse_cm=100 * np.linalg.norm(axes),
        x_cm=100 * axes[0],
        y_cm=100 * axes[1],
        z_cm=100 * axes[2],
        z_pp_cm=100 * z,
        saturation=np.mean(data["sat"][i]) / (12 * PHYSICS),
    )
    for k, val in enumerate(data["change"][i] / 12):
        fields[f"tv{k + 1}_s"] = val
    result.update({k: float(v) if passed else "" for k, v in fields.items()})
    return result


def read(path):
    with np.load(path, allow_pickle=False) as archive:
        weights = dict(archive)
    tensor_digest(weights)
    return {k: j.asarray(v) for k, v in weights.items()}


def evaluate(out, models, cases, p, c, gains, demos=VIDEOS):
    s = inputs(cases)
    out.mkdir(parents=True, exist_ok=True)
    traces = {k: [] for k in ("pos", "quat", "rpm", "cmd_rpm", "valid", "tv_acc")}
    count = len(demos)
    rows = []
    for name, (weights, ctbr) in models.items():
        start = time.perf_counter()
        data = jax.device_get(
            fly(p, c, s, weights, ctbr, gains=gains if name == "CTBR tuned" else None)
        )
        for k, v in traces.items():
            v.append(data[k][:, :count].swapaxes(0, 1))
        summary = [
            dict(method=name, **asdict(case), **metrics(data, i)) for i, case in enumerate(cases)
        ]
        rows.extend(summary)
        print(
            name,
            round(time.perf_counter() - start, 2),
            "s",
            sum(v["complete"] for v in summary),
            "completed",
            [(v["name"], round(float(v["penalty_cm"]), 2)) for v in summary[:count]],
            flush=True,
        )
    traces = {k: np.stack(v, axis=1) for k, v in traces.items()}
    traces.update(
        time=np.arange(FRAMES) / 100,
        score=np.broadcast_to(np.arange(FRAMES) >= 600, (count, FRAMES)),
        target=data["target"][:, :count].swapaxes(0, 1),
        names=[case.name for case, _ in demos],
        titles=[title for _, title in demos],
        methods=list(models),
        rpm_max=np.full(count, float(plant.limits(p)[1])),
    )
    np.savez_compressed(out / "traces.npz", **traces)
    with (out / "metrics.csv").open("w") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    # Re-run both CTBR gain sets with Crazyflow Sim's native 0 RPM lower bound.
    # Reporting is separate because both the actuator range and TV denominator change.
    if any(ctbr for _, ctbr in models.values()):
        with (out / "native-ctbr.csv").open("w") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            for name, (w, ctbr) in models.items():
                if ctbr:
                    d = jax.device_get(
                        fly(
                            p,
                            c,
                            s,
                            w,
                            True,
                            gains=gains if name == "CTBR tuned" else None,
                            native_min=True,
                        )
                    )
                    writer.writerows(
                        dict(method=name, **asdict(case), **metrics(d, i))
                        for i, case in enumerate(cases)
                    )
    provenance = dict(
        device=str(jax.devices()[0]),
        jax=jax.__version__,
        worlds_per_method=len(cases),
        physics=PHYSICS,
        tuned_gains=np.asarray(gains).tolist(),
        models={
            name: None if ctbr else tensor_digest(jax.device_get(w))
            for name, (w, ctbr) in models.items()
        },
    )
    (out / "evaluation.json").write_text(json.dumps(provenance, indent=2) + "\n")


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument("--out", type=Path, default=Path("outputs/evaluation"))
    arg.add_argument("--model", type=Path, default=Path("release/selected.npz"))
    arg.add_argument(
        "--weights", type=Path, default=Path("release"), help="Selected training suite directory"
    )
    arg.add_argument("--hf", type=Path, default=Path("release/stability/actor.npz"))
    arg.add_argument("--gains", type=Path, default=Path("release/ctbr/best.json"))
    arg.add_argument("--model-params", type=Path, default=Path("config/vehicle.toml"))
    arg.add_argument("--controller-params", type=Path, default=Path("config/controller.toml"))
    arg.add_argument("--demos", action="store_true")
    arg.add_argument(
        "--agile", action="store_true", help="Three laps in 12 seconds, comparing three policies"
    )
    arg.add_argument("--count", type=int, default=64)
    a = arg.parse_args()
    from .tune import load_gains

    p, c = plant.load(a.model_params, a.controller_params)
    released = official.load_weights()
    models = {
        "RAPTOR": (released, False),
        "CTBR": (released, True),
        "JAX BPTT": (read(a.model), False),
        "CTBR tuned": (released, True),
    }
    if a.agile:
        demos = [(Case("rapid", period=4.0, radius=1.28), "100 Hz  /  three laps at 1.28 m")]
        subset = {k: models[k] for k in ("RAPTOR", "JAX BPTT")}
        subset["Lag BPTT"] = (read(a.weights / "lag.npz"), False)
        evaluate(a.out, subset, [demos[0][0]], p, c, load_gains(a.gains), demos)
        return
    family = json.loads((a.weights / "selection.json").read_text())["winners"]["selected"]["family"]
    for key, name in {
        "finetune": "Fine-tune",
        "random": "Scratch",
        "fresh": "Distill",
        "lag": "Lag BPTT",
        "rate": "Rate BPTT",
    }.items():
        if key != family:
            models[name] = (read(a.weights / (key + ".npz")), False)
    models["HF BPTT"] = (read(a.hf), False)
    cases = [case for case, _ in VIDEOS]
    if not a.demos:
        cases.extend(plan(a.count))
    evaluate(a.out, models, cases, p, c, load_gains(a.gains))


if __name__ == "__main__":
    main()
