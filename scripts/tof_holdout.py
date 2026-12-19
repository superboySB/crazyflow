"""Independent four-view tracking test on random goals without VLN episode data."""

import argparse
import json
from pathlib import Path

import numpy as np
import shapely as sh

from scale_nav.navmesh import NavMesh
from scripts.cache_tof_rooms import distance_field
from scripts.check_tof_foundation import read_sensor


def make_pairs(area, floor, seed, num):
    """Select half line-of-sight and half occluded pairs on the same walkable island."""
    rng = np.random.default_rng(seed)
    shapes = sh.get_parts(area)
    island = shapes[np.argmax(sh.area(shapes))]
    free = island.buffer(-0.18)
    if free.is_empty:
        raise ValueError("No sufficiently wide walkable component")
    sh.prepare(island)
    sh.prepare(free)
    low = np.array(free.bounds[:2])
    high = np.array(free.bounds[2:])
    direct = []
    blocked = []
    for _ in range(200):
        raw = rng.uniform(low, high, (4096, 2))
        valid = raw[sh.contains_xy(free, raw[:, 0], raw[:, 1])]
        pairs = valid[: len(valid) // 2 * 2].reshape(-1, 2, 2)
        d = np.linalg.norm(pairs[:, 0] - pairs[:, 1], axis=1)
        local = pairs[(d >= 1.6) & (d <= 5.0)]
        if not len(local):
            continue
        clear = sh.covers(island, sh.linestrings(local))
        direct.extend(local[clear])
        blocked.extend(local[~clear])
        if min(len(direct), len(blocked)) >= num:
            break
    if min(len(direct), len(blocked)) < num:
        raise ValueError("Insufficient balanced random routes")
    pairs = np.stack(direct[:num] + blocked[:num])
    diff = pairs[:, 1] - pairs[:, 0]
    yaw = -np.arctan2(diff[:, 1], diff[:, 0]) + rng.uniform(-0.45, 0.45, len(pairs))
    out = np.zeros((len(pairs), 2, 4), np.float32)
    out[:, :, :2] = pairs * [1, -1]
    out[:, :, 2] = floor + 0.35
    out[:, 0, 3] = yaw
    return out


def build(args):
    paths = sorted(args.meshes.glob("*.navmesh"))
    names = [p.stem for p in paths]
    data = json.loads((args.rooms / "manifest.json").read_text())
    if len(names) != 45 or set(names) & set(data["train"] + data["dev"]):
        raise ValueError("Overlapping room ids or missing assets")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    for i, path in enumerate(paths):
        file = out / f"{path.stem}.npz"
        mesh = NavMesh(path)
        endpoints = make_pairs(mesh.area, mesh.floor_y, 20261221 + i, args.pairs)
        if file.exists():
            with np.load(file) as blob:
                np.testing.assert_array_equal(blob["endpoints"], endpoints)
            continue
        origin, field = distance_field(mesh.area)
        sensor = read_sensor(args.scenes / f"{path.stem}.gs.ply")
        with file.with_suffix(".partial").open("wb") as f:
            np.savez(
                f,
                field=field,
                offset=origin,
                columns=sensor._columns,
                occupied=sensor._occupied,
                origin=sensor._origin,
                poses=endpoints[:, 0],
                endpoints=endpoints,
            )
        file.with_suffix(".partial").replace(file)
        print(i, path.stem, flush=True)
    (out / "manifest.json").write_text(
        json.dumps({"pairs_per_class": args.pairs, "names": names}, indent=2) + "\n"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--rooms", type=Path, required=True)
    p.add_argument("--scenes", type=Path, required=True)
    p.add_argument("--meshes", type=Path, required=True)
    p.add_argument("--pairs", type=int, default=16)
    args = p.parse_args()
    build(args)


if __name__ == "__main__":
    main()
