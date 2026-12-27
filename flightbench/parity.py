"""Run the original FlightBench bag parser on in-memory Crazyflow telemetry."""

import argparse
import ast
import copy
import hashlib
import io
import math
import urllib.request
from collections import deque
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace as Record

import jax
import numpy as np
from scipy.spatial.transform import Rotation

from . import env, evaluate, maps, net, plant, train

REVISION = "af88801836c4a21c3e80f8a3e2182961afcb73a1"
SHA = "e35648e927bceea9c8f63b4f220460c68689ab0f771ffa977c4a44e8e40ac0c9"
URL = f"https://raw.githubusercontent.com/thu-uav/FlightBench/{REVISION}/flightbench/script/bag_parser.py"
FIELDS = {"speed": 1, "length": 2, "curvature": 4, "acc": 7, "jerk": 8}


class Tick(int):
    def __sub__(self, b):
        return Tick(int(self) - int(b))

    def to_sec(self):
        return int(self) * evaluate.TICK


def vector(x):
    return Record(**dict(zip("xyzw"[: len(x)], x, strict=True)))


class Bag:
    """Provide only messages read by the original score computation."""

    def __init__(self, p, trace, launch, goal, collision):
        self.start = np.linalg.norm(p[:, :2] - launch[:2], axis=1)
        self.finish = np.linalg.norm(p - goal, axis=1)
        self.hit = collision
        self.trace = trace.astype(np.float64)

    def read_messages(self, topics):
        topic = topics[0]
        end = topic.rsplit("/", 1)[1]
        if end in ("if_start", "if_end"):
            values = self.start if end == "if_start" else self.finish
            for i, x in enumerate(values):
                yield topic, Record(data=x), Tick(i + 1)
        elif end == "if_collision":
            yield topic, Record(data=self.hit < len(self.start)), Tick(self.hit + 1)
        elif end == "feedback":
            for i, row in enumerate(self.trace):
                pose = Record(pose=Record(position=vector(row[:3])))
                twist = Record(twist=Record(linear=vector(row[7:10])))
                yield (
                    topic,
                    Record(state_estimate=Record(pose=pose, twist=twist)),
                    Tick(5 * (i + 1)),
                )
        elif end == "imu":
            rot = Rotation.from_quat(self.trace[:, 3:7])
            # Use the parser's own gravity offset for the simulated accelerometer.
            accel = rot.inv().apply(self.trace[:, 10:13] + [0.0, 0.0, 9.8])
            for i, (q, a) in enumerate(zip(rot.as_quat(), accel, strict=True)):
                t = Tick(5 * (i + 1))
                yield (
                    topic,
                    Record(
                        header=Record(stamp=t), orientation=vector(q), linear_acceleration=vector(a)
                    ),
                    t,
                )


def original(source):
    if source:
        blob = source.read_bytes()
    else:
        with urllib.request.urlopen(URL, timeout=45) as response:
            blob = response.read()
    if hashlib.sha256(blob).hexdigest() != SHA:
        raise ValueError("The parser differs from the reviewed upstream commit")
    tree = ast.parse(blob)
    allowed = {"cal_sphere", "quaternion_to_rotation_matrix", "parse_one_bag"}
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in allowed]
    bindings = dict(
        math=math, np=np, copy=copy, rosbag=Record(Bag=lambda x: x), quad_name="air", deque=deque
    )
    exec(compile(tree, "bag_parser.py", "exec"), bindings)
    return bindings["parse_one_bag"]


def compare(parse, bank, checker, mode, weights, model):
    first = evaluate.initial(bank, model, [1, 10, 64, 64])
    ids = np.concatenate([np.arange(8) + k for k in (0, 8, 88, 600)])
    init = jax.tree.map(lambda a: a[ids], first)
    pos, traces = jax.device_get(evaluate.simulator(model, mode)(bank, init, weights))
    diffs = []
    singular = []
    for i, (p, trace, launch) in enumerate(
        zip(pos, traces, np.asarray(init.body.pos), strict=True)
    ):
        scene = i % 8
        port = checker.score(p, trace, scene, launch)
        collision = min(checker.collision(p, scene))
        adapter = Bag(p, trace, launch, checker.data["goal"][scene], collision)
        with redirect_stdout(io.StringIO()), np.errstate(invalid="ignore", divide="ignore"):
            ref = parse(adapter)
        if ref[5] != port["benchmark"]:
            raise AssertionError((mode, i, "finish", ref[5], port["benchmark"]))
        if ref[5]:
            if not np.isfinite(ref[4]):
                # The original circumcenter determinant is zero for collinear
                # triples. Report these explicitly, and verify the triple exists.
                delta = np.diff(trace[:, :3].astype(float), axis=0)
                start = max(2, (port["start"] + 1) // 5)
                end = port["finish"] // 5
                cross = np.cross(delta[start - 2 : end - 2], delta[start - 1 : end - 1])
                n = int((np.linalg.norm(cross, axis=-1) == 0.0).sum())
                if not n or not np.isfinite(port["curvature"]):
                    raise AssertionError((mode, i, "unexpected non-finite curvature"))
                singular.append(
                    dict(
                        domain=evaluate.DOMAINS[i // 8],
                        course=maps.NAMES[scene],
                        collinear=n,
                        port_curvature=float(port["curvature"]),
                    )
                )
            diffs.append([abs(ref[k] - port[name]) for name, k in FIELDS.items()])
    counts = np.isnan(diffs).sum(axis=0)
    if counts.tolist() != [0, 0, len(singular), 0, 0]:
        raise AssertionError((mode, "unexpected invalid metrics", counts))
    worst = np.nanmax(diffs, axis=0)
    if not np.isfinite(worst).all() or np.max(worst) > 1.0e-5:
        raise AssertionError((mode, worst))
    return dict(
        trials=len(ids),
        finishers=len(diffs),
        finish_mismatches=0,
        upstream_undefined_curvature=singular,
        max_abs_error=dict(zip(FIELDS, worst.tolist(), strict=True)),
    )


def main(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--maps", default=maps.DEFAULT)
    p.add_argument("--source", type=Path, help="Local copy of the pinned bag_parser.py")
    p.add_argument("--actor", type=Path, default=Path("release/route/11/best.npz"))
    p.add_argument("--out", type=Path, default=Path("outputs/parity.json"))
    args = p.parse_args(argv)
    parse = original(args.source)
    bank = env.load(args.maps)
    checker = evaluate.Checker(args.maps)
    weights, mode, tables, step = net.load(args.actor)
    model = plant.setup(tables)
    report = dict(source=URL, sha256=SHA, test_key=evaluate.TEST_KEY, step=step)
    for key, w in ((mode, weights), ("fixed5", ())):
        report[key] = compare(parse, bank, checker, key, w, model)
        print(key, report[key], flush=True)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    train.write(args.out, report)
