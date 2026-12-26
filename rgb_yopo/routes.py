"""Deterministic, feasible, paired navigation routes. Never imported by training."""

from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from .world import RADIUS

SHORT = ("kiosk", "portal", "museum", "bamboo", "tram", "gantry")
LONG = ("freight", "chicane", "ruins", "windbreak", "pipes", "canal")
DEV_SHORT = ("screen", "bollard")
DEV_LONG = ("stack", "baffles")
SPLITS = {"dev": DEV_SHORT + DEV_LONG, "test": SHORT + LONG}
PARTITIONS = (*SPLITS, "confirm")
SEEDS = {"dev": 610000, "test": 920000}
COUNT = 32
TOLERANCE = 0.75
CAPACITY = 40


@dataclass(frozen=True)
class Route:
    family: str
    seed: int
    blocked: bool
    start: np.ndarray
    goal: np.ndarray
    boxes: np.ndarray
    witness: np.ndarray

    @property
    def short(self):
        return np.linalg.norm(self.goal - self.start) < 6

    @property
    def seconds(self):
        return 25 if self.short else 50

    @property
    def fingerprint(self):
        data = np.concatenate((self.start, self.goal, self.boxes.ravel())).astype("<f4")
        return sha256(data.tobytes()).hexdigest()

    def check(self):
        if not 1 <= len(self.boxes) <= CAPACITY or not (self.boxes[:, 3:6] > 0).all():
            raise ValueError("Invalid obstacle geometry")
        # A conservative proof of feasibility for the vehicle sphere. The witness
        # goes through the gaps at constant height and is never fed to a policy.
        if crosses(self.witness, self.boxes, RADIUS + 0.025):
            raise ValueError(f"Obstructed witness: {self.family} {self.seed}")
        line = np.stack((self.start, self.goal))
        if self.blocked:
            d = self.goal - self.start
            line[1] -= TOLERANCE * d / np.linalg.norm(d)
        if crosses(line, self.boxes, 0 if self.blocked else RADIUS) != self.blocked:
            raise ValueError(f"Wrong stratum: {self.family} {self.seed}")


def crosses(path, boxes, margin):
    """Segment–AABB slab test. Positive margin expands all three half widths."""
    origin = path[:-1, None]
    delta = np.diff(path, axis=0)[:, None]
    half = boxes[:, 3:6] + margin
    diff = boxes[:, :3] - origin
    t = np.divide(diff, delta, out=np.zeros_like(diff), where=delta != 0)
    r = np.divide(half, abs(delta), out=np.full_like(diff, np.inf), where=delta != 0)
    valid = ((delta != 0) | (abs(diff) <= half)).all(-1)
    near, far = (t - r).max(-1), (t + r).min(-1)
    return bool((valid & (np.maximum(0, near) <= np.minimum(1, far))).any())


def route(family, seed):
    """Build a room in local coordinates, then vary approach, height and compass heading."""
    if family not in SHORT + LONG + DEV_SHORT + DEV_LONG:
        raise ValueError(family)
    rng = np.random.default_rng(seed)
    u = rng.uniform
    blocked = bool(seed % 2)
    short = family in SHORT + DEV_SHORT
    length = u(2.8, 4.85) if short else u(8.3, 12.6)
    h, offset = u(0.95, 1.7), u(-0.62, 0.62)
    roof = u(2.55, 3.55)
    width = u(2.65, 3.7) if short else u(3.25, 4.5)
    indoor = family in ("portal", "museum", "tram", "chicane", "pipes", "baffles")
    # Colours belong to objects and are not tied to clearance or class labels.
    accent = rng.choice([[0.88, 0.39, 0.19], [0.09, 0.58, 0.61], [0.82, 0.67, 0.26]])
    stone = np.array([0.62, 0.64, 0.71])
    dark = np.array([0.22, 0.29, 0.39])
    green = np.array([0.25, 0.55, 0.26])
    boxes = []

    def add(x, y, z, a, b, c, color):
        shade = np.clip(color * u(0.75, 1.15), 0.06, 0.99)
        boxes.append([x, y, z, a, b, c, *shade])

    def column(x, y, a, b, top, color):
        add(x, y, top / 2, a, b, top / 2, color)

    def wall(x, lo, hi, a, top, color):
        column(x, (lo + hi) / 2, a, (hi - lo) / 2, top, color)

    extent = length / 2 + 2.4
    add(length / 2, 0, -0.12, extent, width, 0.12, stone if indoor else green)
    if indoor:
        add(length / 2, 0, roof + 0.10, extent, width, 0.10, stone)
    for sign in (-1, 1):
        column(length / 2, sign * (width + 0.1), extent, 0.1, roof if indoor else 1.85, dark)
        column(length / 2 + sign * (extent + 0.1), 0, 0.1, width, roof, stone)
    path = [[0, -offset, h]]
    count = 1 if short else 3
    side = int(rng.choice([-1, 1]))
    for i in range(count):
        x = length * ((i + 1) / (count + 1) + u(-0.035, 0.035))
        mid = offset * (2 * x / length - 1)
        sign = side * (-1) ** i
        span = u(0.17, 0.34) if short else u(0.3, 0.55)
        # Block at least the first station on every odd route. Clear routes
        # keep furniture at every station too, with an unobstructed sight line.
        obstruct = blocked and (i == 0 or rng.random() < 0.75)
        gap = u(0.60, 0.95)
        passage = mid + (sign * (gap + u(0.15, 0.48)) if obstruct else 0)
        center = mid + (u(-0.08, 0.08) if obstruct else -sign * u(0.88, 1.48))
        top = min(roof, h + u(0.4, 1.2))
        if family in ("portal", "chicane", "baffles"):
            a = 0.105
            if family == "baffles":
                # Single side fin. The opposite wall stays fully open.
                wall(
                    x,
                    -width if sign > 0 else passage + gap,
                    passage - gap if sign > 0 else width,
                    a,
                    roof,
                    stone,
                )
            else:
                for lo, hi in [(-width, passage - gap), (passage + gap, width)]:
                    wall(x, lo, hi, a, roof, accent if i % 2 == 0 else stone)
                add(x, passage, roof - 0.21, a, gap, 0.21, dark)
                if family == "portal":
                    for s in (-1, 1):
                        column(x, passage + s * (gap + 0.06), span, 0.06, roof, dark)
        elif family in ("bamboo", "windbreak"):
            for j in range(-4, 5):
                y = center + j * u(0.57, 0.73)
                if abs(y) > width or (j and abs(y - passage) < gap):
                    continue
                radius = u(0.075, 0.15) if j else u(0.13, 0.19)
                column(x + u(-0.12, 0.12), y, radius, radius, u(2.6, 4.5), green)
            add(x, center, 3.1, span, 0.88, 0.27, green)
        elif family in ("screen", "bollard"):
            column(x, center, 0.1, 0.51 if family == "screen" else 0.16, top, accent)
        elif family in ("kiosk", "stack", "freight"):
            # Tiered crates or awnings.
            for j in range(3):
                b = 0.48 - j * (0.075 if family == "stack" else 0)
                add(x, center, (j + 0.5) * top / 3, span, b, top / 6, (dark, accent, stone)[j])
            if family == "kiosk":
                add(x, center, 2.45, 0.59, 0.76, 0.09, accent)
            elif family == "freight":
                for s in (-1, 1):
                    column(x, s * (width - 0.53), span + 0.18, 0.5, top + 0.42, dark)
        elif family in ("museum", "ruins"):
            for y in (center, -width + 0.52, width - 0.52):
                column(x, y, span, 0.39, 0.57, dark)
                add(x, y, (top + 0.57) / 2, 0.16, 0.22, (top - 0.57) / 2, stone)
                add(x, y, top, span, 0.34, 0.14, accent)
            if family == "ruins":
                add(x, 0, 2.48, span, width, 0.14, stone)
        elif family in ("tram", "canal"):
            column(x, center, span, 0.48, top, accent)
            for s in (-1, 1):
                y = s * (width - 0.36)
                column(x, y, 0.68, 0.35, 0.53, dark)
                column(x + 0.54, y, 0.1, 0.35, 1.14, stone)
            if family == "canal":
                add(x, 0, 0.25, 0.17, width, 0.25, dark)
        elif family in ("gantry", "pipes"):
            # Suspended load with an option to dive below it.
            add(x, center, (roof + h - 0.33) / 2, span, 0.46, (roof - h + 0.33) / 2, accent)
            add(x, 0, roof - 0.11, span, width, 0.11, dark)
            for s in (-1, 1):
                column(x, s * (width - 0.25), 0.16, 0.16, roof, stone)
        # Horizontal entry and exit across every occupied slab.
        reach = span + 0.29
        path.extend(([x - reach, passage, h], [x + reach, passage, h]))
    path.append([length, offset, h])
    boxes = np.array(boxes, "f")
    path = np.array(path, "f")
    if rng.integers(2):
        path[:, :2] = path[:, [1, 0]]
        boxes[:, [0, 1, 3, 4]] = boxes[:, [1, 0, 4, 3]]
    signs = rng.choice([-1, 1], 2)
    path[:, :2] *= signs
    boxes[:, :2] *= signs
    result = Route(family, seed, blocked, path[0], path[-1], boxes, path)
    result.check()
    return result


def routes(split):
    if split == "confirm":
        from . import confirmation

        return confirmation.routes()
    return [
        route(family, SEEDS[split] + i * 1000 + j)
        for i, family in enumerate(SPLITS[split])
        for j in range(COUNT)
    ]


def batch(group):
    boxes = np.zeros((len(group), CAPACITY, 9), "f")
    boxes[:, :, 0] = 1000
    for i, r in enumerate(group):
        boxes[i, : len(r.boxes)] = r.boxes
    return np.stack([r.start for r in group]), np.stack([r.goal for r in group]), boxes
