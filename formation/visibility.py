"""When could a controller identify the column involved in its first contact?"""

import json

import jax
import numpy as np

from . import episode, policy, report, task

LABELS = ("0", "<200", "200–380", "400–580", "≥600")
FIELDS = ("grid", "estimate", "relative")


def visibility(initial, positions, columns, failure):
    """Compare what each sensor would see at the SAME pre-action positions.

    All future positions are used only to label the first column contact.
    """
    n, k = columns.shape[0], positions.shape[2]
    b = np.arange(n)
    # First find the implicated drone, column and time in 50 Hz post-step records.
    first = np.full(n, task.STEPS + 1)
    drone = np.zeros(n, int)
    index = np.zeros(n, int)
    for t in range(0, len(positions), task.PER_ACTION):
        dx = positions[t : t + task.PER_ACTION, :, :, None, :2] - columns[None, :, None, :, :]
        d2 = np.square(dx).sum(-1)
        contact = d2.reshape(task.PER_ACTION, n, -1).min(-1) < task.RADIUS**2
        new = contact.any(0) & (first > task.STEPS)
        ids = contact.argmax(0)
        hit = d2[ids, b].reshape(n, -1).argmin(-1)
        first[new] = t + ids[new] + 1
        drone[new] = hit[new] // columns.shape[1]
        index[new] = hit[new] % columns.shape[1]
    np.testing.assert_array_equal(first <= task.STEPS, failure)
    if not failure.any():
        raise ValueError("No column contacts for timing analysis")
    cases = np.flatnonzero(failure)
    picked = drone[cases]
    origin = np.vstack([initial[None], positions[task.PER_ACTION - 1 : -1 : task.PER_ACTION]])[
        :, cases, picked, :2
    ]
    stamps = np.arange(len(origin))[:, None] * task.PER_ACTION
    assert len(origin) == task.H and k == 3
    delta = columns[cases, index[cases]][None] - origin
    relative = (delta[..., 1] > -0.06) & (delta[..., 1] < 5) & (np.abs(delta[..., 0]) < 2.5)
    grid = np.asarray([[i * 0.1, j * 0.1] for i in range(-1, 2) for j in range(-1, 2)], np.float32)
    involved = np.linalg.norm(delta[:, :, None, :] - grid, axis=-1)
    d = np.asarray(policy.stencil(origin.transpose(1, 0, 2), columns[cases])).transpose(1, 0, 2)
    contributes = np.any(involved <= d + 1e-5, axis=-1)
    approx = (
        np.stack((d[..., 1] ** 2 - d[..., 7] ** 2, d[..., 3] ** 2 - d[..., 5] ** 2), axis=-1) / 0.4
    )
    resolved = (np.linalg.norm(approx - delta, axis=-1) < 0.05) & relative
    lead = first[cases][None] - stamps

    def earliest(active):
        frames = np.where((lead > 0) & (lead <= 100) & active, lead, 0).max(0)
        return frames * 20

    return dict(
        episode=cases.tolist(),
        tick=first[cases].tolist(),
        vehicle=picked.tolist(),
        column=index[cases].tolist(),
        grid=earliest(contributes).tolist(),
        estimate=earliest(resolved).tolist(),
        relative=earliest(relative).tolist(),
    )


def bins(rows, field):
    """Bin the first usable detection lead times in milliseconds."""
    values = np.asarray([v for row in rows for v in row[field]])
    return np.histogram(values, [0, 1, 200, 400, 600, 2001])[0]


def audit(args, tables):
    """Measure first-contact visibility on held-out stencil-policy flights."""
    seeds = args.seeds
    selected = []
    for seed in seeds:
        actor, plant, sensor, _, meta = report.load_run(args.root, "stencil", seed, tables)
        if not selected:
            fixed = plant
        if plant != fixed or sensor != "stencil":
            raise ValueError("Expected the same stencil calibration")
        selected.append((seed, actor, meta["step"]))

    @jax.jit
    def run(net, scene):
        metrics, series = episode.rollout(
            net, fixed, jax.random.key(0), scene, "triangle", "video", "stencil"
        )
        return series["pos"], metrics["column"]

    results = {}
    for name in ["mixed", "dense"]:
        suite = report.test_scene(name, args.count)
        rows = []
        for seed, actor, step in selected:
            p, f = jax.device_get(run(actor, suite))
            values = visibility(np.asarray(suite.initial), p, np.asarray(suite.columns), f)
            rows.append(dict(seed=seed, step=step, **values))
        stats = {field: bins(rows, field).tolist() for field in FIELDS}
        print(name, stats, flush=True)
        results[name] = dict(stats=stats, rows=rows)
    args.output.mkdir(exist_ok=True, parents=True)
    (args.output / "visibility.json").write_text(
        json.dumps(dict(labels=LABELS, results=results), separators=(",", ":")) + "\n"
    )
