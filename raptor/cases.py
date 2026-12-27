"""Paired flight plans. Time delays are in ms, motor bandwidths are multipliers."""

from dataclasses import dataclass, replace
from itertools import product

import numpy as np

FREQUENCIES = (50, 100, 200, 400, 500)
OBSERVE = (0, 5, 10, 20, 30, 40)
SEND = (0, 5, 10, 20, 30)


@dataclass(frozen=True)
class Case:
    name: str = "nominal"
    group: str = "demo"
    hz: int = 100
    obs: int = 0
    send: int = 0
    vel: int = -1
    up: float = 1.0
    down: float = 1.0
    mass: float = 1.0
    drag: float = 1.0
    wind_x: float = 0.0
    wind_y: float = 0.0
    wind_z: float = 0.0
    phase: float = 0.0
    offset: float = 0.0
    roll: float = 0.0
    drop: int = 0
    period: float = 6.0
    radius: float = 1.0
    naive: bool = False


VIDEOS = [
    (Case(), "100 Hz  /  nominal"),
    (Case("slow", hz=50), "50 Hz  /  slow inference"),
    (Case("fast", hz=500), "500 Hz  /  100 Hz memory"),
    (Case("sense", obs=10), "100 Hz  /  state delayed 10 ms"),
    (Case("actuation", send=10), "100 Hz  /  command delayed 10 ms"),
    (Case("inertia", up=0.65, down=0.8), "100 Hz  /  slower motor response"),
    (Case("gust", mass=1.06, wind_x=0.8, wind_y=-0.6, wind_z=0.2), "100 Hz  /  +6% load and gusts"),
    (
        Case(
            "compound", hz=200, vel=20, send=5, mass=1.04, wind_x=-0.7, wind_y=0.6, up=0.8, down=0.9
        ),
        "200 Hz  /  gusts, load and two delays",
    ),
]


def plan(count=64):
    for hz in FREQUENCIES:
        for obs, send in product(OBSERVE, SEND):
            yield Case(f"grid-{hz}-{obs}-{send}", "grid", hz, obs, send)
        for vel in (0, 10, 20, 30, 40):
            yield Case(f"vel-{hz}-{vel}", "velocity", hz, vel=vel)
        for up, down in ((0.5, 0.5), (0.65, 0.8), (0.8, 0.65), (1.0, 1.0), (1.3, 1.3), (1.6, 1.6)):
            yield Case(f"motor-{hz}-{up}-{down}", "motor", hz, up=up, down=down)
        for interval in (5, 10, 20):
            yield Case(f"drop-{hz}-{interval}", "drop", hz, drop=interval)
        if hz > 100:
            yield Case(f"naive-{hz}", "memory", hz, naive=True)
        # The same held-out perturbations at every frequency and across policies.
        rng = np.random.default_rng(712092)
        for i in range(count):
            r = rng.uniform(-1, 1, 12)
            shared = Case(
                f"stress-{hz}-{i}",
                "stress",
                hz,
                up=1 + 0.3 * r[0],
                down=1 + 0.3 * r[1],
                mass=1 + 0.08 * r[2],
                drag=1 + 0.32 * r[3],
                wind_x=0.8 * r[4],
                wind_y=0.8 * r[5],
                wind_z=0.2 * r[6],
                phase=3.14 * r[7],
                offset=0.09 * r[8],
                roll=0.12 * r[9],
            )
            yield shared
            yield replace(
                shared,
                name=f"mixed-{hz}-{i}",
                group="mixed",
                obs=int(rng.choice([0, 5, 10])),
                send=int(rng.choice([0, 5, 10])),
                vel=int(rng.choice([10, 20, 30])),
            )
            yield replace(
                shared,
                name=f"route-{hz}-{i}",
                group="route",
                radius=1.28 + 0.16 * r[10],
                period=4.05 + 0.3 * r[11],
            )
