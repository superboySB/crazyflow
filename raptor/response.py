"""Measure actual rotor step times in Crazyflow at the evaluation physics rate."""

import argparse
import csv
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np

from . import plant
from .cases import plan
from .evaluate import PHYSICS


def measure():
    cases = [item for item in plan(0) if item.hz == 100 and item.group == "motor"]
    p, _ = plant.load()
    zero = j.zeros((2 * len(cases), 3))
    init, _ = plant.initial(p, zero, zero)
    delta = j.repeat(j.array([2000.0, -2000.0]), len(cases))[:, None]
    target = init.rpm + delta
    assert j.all((target > plant.limits(p)[0]) & (target < plant.limits(p)[1]))
    args = plant.physical(p, j.array([[1.0, 1.0, c.up, c.down] for c in cases] * 2))

    def step(x, _):
        y = plant.substep(args, x, target, zero, 1.0 / PHYSICS)
        return y, (y.rpm[:, 0] - init.rpm[:, 0]) / delta[:, 0]

    _, fraction = jax.lax.scan(step, init, None, length=PHYSICS // 2)
    fraction = np.asarray(fraction)
    assert np.all(fraction[-1] > 0.9)
    report = []
    for i, case in enumerate(cases):
        row = dict(up=case.up, down=case.down, start_rpm=float(init.rpm[i, 0]), delta_rpm=2000)
        for jdx, direction in enumerate(("up", "down")):
            x = fraction[:, i + jdx * len(cases)]
            for name, level in (("t63", 1.0 - np.exp(-1)), ("t90", 0.90)):
                row[direction + "_" + name + "_ms"] = float(
                    (np.argmax(x >= level) + 1) * 1000 / PHYSICS
                )
        report.append(row)
    return report


def run(out):
    rows = measure()
    out.parent.mkdir(exist_ok=True, parents=True)
    with out.open("w") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(out.read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs/motors.csv"))
    run(parser.parse_args().out)
