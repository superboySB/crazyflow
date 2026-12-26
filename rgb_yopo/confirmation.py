"""Independent navigation layouts for a single, held-back confirmation experiment.

Only the route representation and its geometric checks are shared with the first
benchmark. Geometry and material assignment use separate streams. No rejection
sampling, rendering, model calls, or filtering on flight outcomes.
"""

import numpy as np

from .routes import Route

SHORT = ("stairs", "cablecar", "turnstile", "piano")
LONG = ("archive", "atrium", "drydock", "quarry")
INDOOR = ("turnstile", "piano", "archive", "atrium")
SEED = 1_270_000
COUNT = 32


def _layout(family, seed):
    """Build a relief along x with a level escape aisle and optional vertical shortcuts."""
    rng = np.random.default_rng(seed)
    u = rng.uniform
    short = family in SHORT
    indoor = family in INDOOR
    blocked = bool(seed % 2)
    distance = u(2.8, 4.85) if short else u(8.3, 12.6)
    offset = u(-0.54, 0.54)
    length = np.sqrt(distance**2 - (2 * offset) ** 2)
    mid, h = length / 2, u(0.95, 1.7)
    width = u(2.85, 3.65) if short else u(3.7, 4.45)
    roof = u(2.85, 3.55)
    boxes = []

    def box(x, y, a, b, low, high):
        """Horizontal centre, half-extents and vertical interval in physical metres."""
        boxes.append([x, y, (low + high) / 2, a, b, (high - low) / 2])

    # Enclose the ground and side boundaries. Outdoor yards stay open above.
    extent = mid + 2
    box(mid, 0, extent, width, -0.22, 0)
    if indoor:
        box(mid, 0, extent, width, roof, roof + 0.18)
    for sign in (-1, 1):
        box(mid, sign * (width + 0.1), extent, 0.1, 0, roof if indoor else 1.85)
        box(mid + sign * (extent + 0.1), 0, 0.1, width, 0, roof if indoor else 2.3)

    # Side, world orientation and offset are randomized below. In local coordinates,
    # move the main object to the negative side to make a clear line of sight.
    y = u(-0.05, 0.05) if blocked else -u(1.35, 1.55)
    aisle = u(1.12, 1.48)
    enter, leave = mid - 1.04, mid + 1.04
    if family == "stairs":
        # Asymmetric outdoor bleachers rising across the line of travel.
        rise = (h + u(0.15, 0.35)) / 4
        for i in range(6):
            x = mid + (i - 2.5) * 0.246
            box(x, y - 0.21, 0.123, 0.66 + 0.06 * i, 0, (i + 1) * rise)
            box(x, y - 0.79, 0.036, 0.035, (i + 1) * rise, (i + 1) * rise + 0.66)
        box(mid + 0.57, y - 0.79, 0.18, 0.047, 6 * rise + 0.55, 6 * rise + 0.66)
        box(mid, width - 0.36, 1.35, 0.34, 0, 0.48)
    elif family == "cablecar":
        # Carriage, dark window openings, suspension and twin cables above a yard.
        bottom = h - u(0.23, 0.4)
        top = h + u(0.56, 0.87)
        box(mid, y, 0.48, 0.62, bottom, h + 0.18)
        box(mid, y, 0.51, 0.66, top - 0.09, top)
        for side in (-1, 1):
            for end in (-1, 1):
                box(mid + side * 0.44, y + end * 0.57, 0.04, 0.05, h + 0.18, top)
            x = mid + side * 0.29
            box(x, y, 0.04, 0.07, top, 3.36)
            box(x, 0, 0.045, width, 3.34, 3.42)
            box(mid, side * (width - 0.22), 0.35, 0.18, 0, 3.42)
    elif family == "turnstile":
        # A four-arm rotor in a narrow lobby, with a second barrier along the aisle.
        box(mid, y, 0.17, 0.17, 0, roof)
        for z in (h - 0.5, h, h + 0.45):
            box(mid, y, 0.72, 0.065, z - 0.07, z + 0.07)
            box(mid, y, 0.065, 0.77, z - 0.07, z + 0.07)
        for side in (-1, 1):
            center = side * (width - 0.43)
            box(mid, center, 1.1, 0.36, 0, 1.38)
            box(mid - 0.3, center, 0.12, 0.34, 1.38, 1.72)
        box(mid, 0, 0.46, width, roof - 0.39, roof)
    elif family == "piano":
        # A stepped grand piano case, projecting keyboard and roof acoustic panels.
        for i, span in enumerate((0.75, 0.65, 0.47, 0.29)):
            box(mid + 0.32 * (i - 1.5), y + 0.75 - span, 0.16, span, h - 0.23, h + 0.16)
        box(mid - 0.70, y, 0.07, 0.73, h - 0.14, h)
        for dx, dy in ((-0.52, -0.65), (-0.52, 0.65), (0.56, 0.53)):
            box(mid + dx, y + dy, 0.07, 0.07, 0, h - 0.23)
        for i in range(5):
            box(mid + 0.58 * (i - 2), 0, 0.16, width - 0.37, roof - u(0.24, 0.62), roof)
    elif family == "archive":
        # Deep longitudinal book stacks, mobile shelving jutting out of one side.
        enter, leave = 0.18 * length, 0.82 * length
        for side in (-1, 1):
            row = side * (width - 0.64)
            for t in (0.19, 0.5, 0.81):
                box(t * length, row, 0.055, 0.54, 0, roof)
            for level in np.linspace(0.25, roof - 0.21, 5):
                box(mid, row, length * 0.31, 0.54, level - 0.06, level + 0.06)
        for dx, extra in ((-1.35, -0.46), (0.0, 0.0), (1.35, -0.18)):
            box(mid + dx, y + extra, 0.59, 0.32, 0, h + u(0.38, 0.75))
            box(mid + dx, y + extra, 0.62, 0.43, 0.13, 0.26)
        box(mid, aisle, 0.1, 0.69, roof - 0.71, roof)
    elif family == "atrium":
        # A suspended walkway descends from one gallery to the opposite floor.
        enter, leave = 0.15 * length, 0.85 * length
        for i in range(-5, 6):
            x = mid + i * 0.44
            z = h - i * 0.166
            box(x, y, 0.22, 0.69, z - 0.09, z + 0.09)
            box(x, y - 0.63, 0.044, 0.042, z + 0.09, roof)
        for side in (-1, 1):
            row = side * (width - 0.58)
            box(mid, row, extent, 0.58, roof - 0.97, roof - 0.75)
            box(mid, row, 0.21, 0.27, 0, roof)
    elif family == "drydock":
        # Keel, overhanging hull sections and a sail with space below the hull.
        enter, leave = 0.14 * length, 0.86 * length
        for i, span in enumerate((0.26, 0.58, 0.78, 0.67, 0.43, 0.19)):
            x = mid + (i - 2.5) * 0.78
            box(x, y, 0.39, span, h - 0.35, h + 0.14)
            box(x, y, 0.39, 0.46 * span, h - 0.52, h - 0.35)
        for side in (-1, 1):
            box(mid + side * 1.12, y, 0.25, 0.48, 0, h - 0.48)
            box(mid, side * (width - 0.44), extent, 0.44, 0, u(0.42, 0.74))
        box(mid, y, 0.085, 0.085, h, 4.1)
        for i in range(4):
            box(
                mid - 0.18 * (4 - i),
                y,
                0.18 * (4 - i),
                0.05,
                h + 0.26 + i * 0.43,
                h + 0.69 + i * 0.43,
            )
    elif family == "quarry":
        # Irregular opposing rock terraces. The raised central spur hides the exit.
        enter, leave = 0.18 * length, 0.82 * length
        for i in range(-3, 4):
            x = mid + i * length * 0.08
            edge = y + (0.43 if i == 0 else u(-0.45, 0.44))
            end = u(1.96, 2.48)
            for step in range(2):
                lip, bank = edge - step * 0.57, end + step * 0.44
                box(
                    x,
                    (lip - width) / 2,
                    length * 0.04,
                    (lip + width) / 2,
                    0,
                    h + 0.38 + step * 0.88,
                )
                box(
                    x,
                    (width + bank) / 2,
                    length * 0.04,
                    (width - bank) / 2,
                    0,
                    u(0.5, 1.1) + step * 0.87,
                )
    else:
        raise ValueError(family)

    path = [[0, -offset, h]]
    if blocked:
        path.extend(([enter, aisle, h], [leave, aisle, h]))
    path.append([length, offset, h])
    path = np.asarray(path, "f")
    solids = np.asarray(boxes, "f")
    if rng.integers(2):
        path[:, :2] = path[:, [1, 0]]
        solids[:, [0, 1, 3, 4]] = solids[:, [1, 0, 4, 3]]
    signs = rng.choice([-1, 1], 2)
    path[:, :2] *= signs
    solids[:, :2] *= signs
    return solids, path


def _paint(solids, seed):
    """Assign a palette without consulting the route, height or collision labels."""
    rng = np.random.default_rng([seed, 359])
    palette = rng.uniform(0.17, 0.85, (6, 3))
    colors = palette[rng.integers(0, len(palette), len(solids))]
    colors = np.clip(colors * rng.uniform(0.83, 1.13, (len(solids), 1)), 0.06, 0.98)
    return np.column_stack((solids, colors)).astype("f")


def route(family, seed):
    solids, path = _layout(family, seed)
    result = Route(family, seed, bool(seed % 2), path[0], path[-1], _paint(solids, seed), path)
    result.check()
    return result


def routes():
    return [
        route(family, SEED + i * 1000 + j)
        for i, family in enumerate(SHORT + LONG)
        for j in range(COUNT)
    ]
