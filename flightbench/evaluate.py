"""Paired held-out trials, exact 2 ms point-cloud checks and 100 Hz motion scores."""

import argparse
import time
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np
from scipy.spatial import cKDTree

from . import env, fast, maps, mpc, net, plant, student, train

# Freeze test draws independently of all training, validation and development runs.
TEST_KEY = int(maps.SHA256[:8], 16)
GUARD_KEY = int(maps.SHA256[32:40], 16)
GUARDS = ("guard", "center", "center_guard")
DOMAINS = ("nominal", "launch", "gust", "storm")
TICK = 0.002


def planner(bank, f, mode):
    if mode == "bend":
        # Classical curvature-constrained reference speed with a braking envelope.
        look = j.arange(0.0, 6.1, 0.25)[:, None]
        curve = env.guide(bank, f.scene, f.progress + look)[..., 6:9]
        vmax_sq = 3.35 / j.maximum(0.01, env.norm(curve)) + 5.0 * j.maximum(look - 1.0, 0.0)
        v = j.clip(j.sqrt(vmax_sq.min(0)), 1.15, 6.5)
    else:
        v = float(mode.removeprefix("fixed"))
    return j.zeros_like(f.previous).at[:, 0].set((v - 3.5) / 3.0)


def policy(bank, model, weights, f, mode):
    if mode == "mpc":
        return j.zeros_like(f.previous), mpc.command(bank, model, f)
    if mode == "fast":
        return j.zeros_like(f.previous), fast.command(bank, model, f)
    if mode in ("vision", "imu", "vision_rl", "imu_rl"):
        return j.zeros_like(f.previous), student.command(bank, model, f, weights, mode)
    if mode == "bend" or mode.startswith("fixed"):
        a = planner(bank, f, mode)
    else:
        layout = "route" if mode in GUARDS else mode
        a = j.tanh(net.mean(weights, env.observe(bank, f, layout)))
        if mode in GUARDS and mode.endswith("guard"):
            # Switch velocity cap and lateral/vertical centering independently.
            limit = planner(bank, f, "bend")[:, 0]
            a = a.at[:, 0].set(j.minimum(a[:, 0], limit))
        if mode in GUARDS and mode.startswith("center"):
            a = a.at[:, 1:3].set(0.0)
    return a, env.command(bank, model, f, a)


def simulator(model, mode):
    @jax.jit
    def fly(bank, f, weights):
        def step(f, _):
            a, cmd = policy(bank, model, weights, f, mode)
            g, (_, trace, _) = env.transition(bank, model, f, a, record=True, explicit=cmd)
            p, q, v, acc = trace
            pose = j.concatenate([p[4::5], q[4::5], v[4::5], acc[4::5]], axis=-1)
            return g, (p, pose)

        _, trace = jax.lax.scan(step, f, None, length=env.LIMIT)
        return tuple(j.moveaxis(x.reshape(-1, *x.shape[2:]), 1, 0) for x in trace)

    return fly


def initial(bank, model, counts, key=TEST_KEY):
    rng = np.random.default_rng(key)
    parts = []
    for name, count in zip(DOMAINS, counts, strict=True):
        n = 8 * count
        noise = rng.uniform(-1, 1, (n, 14)).astype(np.float32)
        parts.append(env.reset(bank, model, j.arange(n) % 8, j.asarray(noise), name))
    return jax.tree.map(lambda *xs: j.concatenate(xs), *parts)


def first(x):
    return int(np.argmax(x)) if np.any(x) else len(x)


def squared(delta):
    return np.einsum("...i,...i->...", delta, delta)


class Checker:
    """A conservative grid rejection bound followed by exact raw-point queries."""

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as a:
            self.data = {
                k: a[k] for k in ("field", "bounds", "sid", "gates", "goal", "n_gates", "length")
            }
            self.trees = [cKDTree(maps.cloud(a, i)) for i in range(5)]

    def collision(self, p, scene):
        sid = self.data["sid"][scene]
        lo, hi = self.data["bounds"][sid]
        oob = first(((p < lo + env.RADIUS) | (p > hi - env.RADIUS)).any(-1))
        ijk = np.rint((p[:oob] - lo) * 10.0).astype(np.int32)
        # Nearest 10 cm lattice vertex is < 8.7 cm away. The stored distance
        # has < 0.6 cm rounding/coordinate error. Far samples cannot be hits.
        coarse = self.data["field"][sid, ijk[:, 0], ijk[:, 1], ijk[:, 2]]
        close = np.flatnonzero(coarse <= 25)
        hit = len(p)
        if close.size:
            distances = self.trees[sid].query(p[close], distance_upper_bound=env.RADIUS)[0]
            m = first(distances < env.RADIUS)
            if m < len(close):
                hit = int(close[m])
        return hit, oob

    def score(self, p, trace, scene, launch):
        data = self.data
        if not np.isfinite(p).all():
            raise ArithmeticError("Non-finite flight")
        tlen = len(p)
        start = first(squared(p[:, :2] - launch[:2]) > 0.30**2)
        target = first(squared(p - data["goal"][scene]) < 1.5**2)
        pointer = 0
        times = []
        for gate in data["gates"][scene, : data["n_gates"][scene]]:
            pointer += first(squared(p[pointer:] - gate) < env.GATE**2)
            times.append(pointer)
        end = times[-1]
        # Stop counting after both evaluation endpoints, not on travel after arrival.
        upto = min(max(target, end) + 1, tlen)
        hit, boundary = self.collision(p[:upto], scene)
        stop = min(hit, boundary)
        win = end < stop and end < tlen
        benchmark = start < target < stop and target < tlen
        gates = sum(t < stop for t in times)
        cutoff = min(stop, end, tlen - 1)
        result = dict(
            success=win,
            benchmark=benchmark,
            hit=hit <= cutoff,
            bounds=boundary <= cutoff,
            passed=gates,
            stop=cutoff,
            start=start,
            finish=target,
            seconds=(cutoff + 1) * TICK,
            progress_speed=(data["length"][scene] - 0.4) / ((end + 1) * TICK) if win else 0.0,
        )
        for i, tick in enumerate(times):
            result[f"gate{i + 1}"] = (tick + 1) if tick < stop else -1
        # Rectangular arrays for trials with different waypoint counts.
        for i in range(len(times), 4):
            result[f"gate{i + 1}"] = -1
        if benchmark:
            result.update(motion(trace, start, target))
        else:
            result.update(dict.fromkeys(("length", "speed", "curvature", "acc", "jerk"), np.nan))
        return result


def motion(trace, start, end):
    """Port bag_parser's open timing interval, arc weighting and 5-point jerk."""
    begin = max(2, (start + 1) // 5)
    stop = end // 5
    p = trace[:, :3].astype(np.float64)
    a = trace[:, 10:13].astype(np.float64)
    delta = np.diff(p, axis=0)
    x, y = delta[begin - 2 : stop - 2], delta[begin - 1 : stop - 1]
    ds = np.linalg.norm(y, axis=-1)
    length = ds.sum()
    if length <= 0:
        raise ArithmeticError("Invalid flight length")
    denom = np.sqrt(squared(x) * squared(y) * squared(x + y))
    curve = 2 * np.linalg.norm(np.cross(x, y), axis=-1) / np.maximum(denom, 1e-15)
    # The upstream script divides the window duration by 5, even though the
    # five samples span four intervals. Preserve that convention for this score.
    h = 0.04 / 5
    k = slice(begin, min(stop, len(a) - 2))
    b = np.arange(len(a))[k]
    jerk = (-a[b + 2] + 8 * a[b + 1] - 8 * a[b - 1] + a[b - 2]) / (12 * h)
    return dict(
        length=length,
        speed=length / ((end - start) * TICK),
        curvature=(curve * ds).sum() / length,
        acc=0.01 * squared(a[begin:stop]).sum() / length,
        jerk=h * squared(jerk).sum() / length,
    )


def metrics(rows):
    out = {}
    for k in (
        "success",
        "benchmark",
        "hit",
        "bounds",
        "seconds",
        "progress_speed",
        "length",
        "speed",
        "curvature",
        "acc",
        "jerk",
    ):
        x = np.asarray([r[k] for r in rows], np.float64)
        x = x[np.isfinite(x)]
        out[k] = None if not len(x) else float(x.mean())
    return out


def report(rows, counts):
    offset = 0
    groups = {}
    for d, n in zip(DOMAINS, counts, strict=True):
        sub = rows[offset : offset + 8 * n]
        groups[d] = {
            "total": metrics(sub),
            "cases": {name: metrics(sub[i::8]) for i, name in enumerate(maps.NAMES)},
        }
        offset += 8 * n
    return groups


def bench(bank, model, weights, mode, f):
    plan = jax.jit(lambda bank, f, w: policy(bank, model, w, f, mode)[1])
    single = jax.tree.map(lambda x: x[:1], f)
    for _ in range(5):
        plan(bank, single, weights).block_until_ready()
    vals = []
    for _ in range(100):
        t = time.perf_counter()
        plan(bank, single, weights).block_until_ready()
        vals.append((time.perf_counter() - t) * 1000)
    return dict(
        mean_ms=float(np.mean(vals)),
        median_ms=float(np.median(vals)),
        p95_ms=float(np.percentile(vals, 95)),
    )


def process(run, args, scenario, model, weights, sim, mode, out, save):
    bank, checker, f, counts = scenario
    rows = []
    examples = {}
    n = len(f.scene)
    for index in range(0, n, args.batch):
        size = min(args.batch, n - index)
        loc = j.arange(index, index + args.batch) % n
        subset = jax.tree.map(lambda x: x[loc], f)
        pos, trace = jax.device_get(sim(bank, subset, weights))
        launches = jax.device_get(subset.body)
        for k in range(size):
            scene = (index + k) % 8
            result = checker.score(pos[k], trace[k], scene, launches.pos[k])
            rows.append(result)
            if save:
                for domain, base in zip(DOMAINS, np.cumsum([0, *counts[:-1]]) * 8, strict=True):
                    if index + k == base + scene:
                        end = min(result["stop"] // 5 + 1, len(trace[k]))
                        launch = np.r_[launches.pos[k], launches.quat[k], np.zeros(6)]
                        examples[f"{domain}_{scene}"] = np.vstack([launch, trace[k, :end]]).astype(
                            np.float32
                        )
    if examples:
        np.savez_compressed(out / (run + ".npz"), **examples)
    arrays = {f"{run}__{k}": np.asarray([r[k] for r in rows]).reshape(-1, 8) for k in rows[0]}
    return arrays, report(rows, counts)


def main(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--maps", default=maps.DEFAULT)
    p.add_argument("--root", default="release")
    p.add_argument("--out")
    p.add_argument(
        "--guard-test",
        action="store_true",
        help="Run a separate, fresh-sample transfer speed cap diagnostic",
    )
    p.add_argument(
        "--policies",
        nargs="+",
        default=[
            "fixed3",
            "fixed5",
            "bend",
            "fast",
            "mpc",
            "route",
            "robust",
            "depth",
            "small",
            "bc_vision",
            "vision",
            "bc_imu",
            "imu",
            "transfer",
            "vision_rl",
            "imu_rl",
        ],
    )
    p.add_argument("--seeds", type=int, nargs="+", default=[11, 29, 47])
    p.add_argument("--repeats", type=int, default=64)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--no-benchmark", action="store_true")
    args = p.parse_args(argv)
    counts = [1, 10, args.repeats, args.repeats]
    if min(counts + [args.batch]) < 1:
        p.error("Expected positive evaluation counts")
    if args.guard_test:
        args.policies = ["bend", "transfer", *GUARDS]
    test_key = GUARD_KEY if args.guard_test else TEST_KEY
    out = Path(args.out or ("outputs/guard" if args.guard_test else "outputs/test"))
    out.mkdir(parents=True, exist_ok=False)
    bank = env.load(args.maps)
    checker = Checker(args.maps)
    sims = {}
    allrows = {}
    data = dict(
        counts=dict(zip(DOMAINS, counts, strict=True)),
        test_key=test_key,
        seeds=args.seeds,
        device=jax.devices()[0].device_kind,
        results={},
        policy={},
    )
    if "fast" in args.policies or "mpc" in args.policies:
        bank["spline"], data["fast"] = fast.prepare(args.maps, checker)
    if "mpc" in args.policies:
        data["mpc_prepare_s"] = mpc.prepare(bank)
    main_tables = None
    for name in args.policies:
        baseline = name.startswith("fixed") or name in ("bend", "fast", "mpc")
        for seed in [None] if baseline else args.seeds:
            run = name if baseline else f"{name}_{seed}"
            if baseline:
                weights, mode, tables, step = (), name, plant.tables(), 0
            else:
                variant = "transfer" if name in GUARDS else name.removeprefix("bc_")
                ckpt = "bc.npz" if name.startswith("bc_") else "best.npz"
                weights, mode, tables, step = net.load(Path(args.root) / variant / str(seed) / ckpt)
                if name in GUARDS:
                    mode = name
            if main_tables is None:
                main_tables = tables
                model = plant.setup(tables)
                f = initial(bank, model, counts, test_key)
            if tables != main_tables:
                p.error("Evaluate one physical calibration per comparison")
            if mode not in sims:
                sims[mode] = simulator(model, mode)
            start = time.monotonic()
            timing = {} if args.no_benchmark else bench(bank, model, weights, mode, f)
            data["policy"][run] = dict(mode=mode, seed=seed, step=step, **timing)
            arrays, result = process(
                run,
                args,
                (bank, checker, f, counts),
                model,
                weights,
                sims[mode],
                mode,
                out,
                seed in (None, args.seeds[0]),
            )
            allrows.update(arrays)
            data["results"][run] = result
            print(
                run,
                "s",
                round(time.monotonic() - start, 2),
                "success",
                *[round(result[k]["total"]["success"], 4) for k in DOMAINS],
                "speed",
                result["gust"]["total"]["speed"],
                flush=True,
            )
            train.write(out / "scores.json", data)
    np.savez_compressed(out / "outcomes.npz", **allrows)
