"""Build an orthographic clearance and ToF cache from training rooms only."""

import argparse
import json
from pathlib import Path

import numpy as np
import shapely as sh
from scipy.ndimage import distance_transform_edt

from scale_nav.data import load_benchmark, load_episodes
from scale_nav.navmesh import NavMesh
from scripts.check_tof_foundation import pose_path, read_sensor, select

RESOLUTION = 0.025


def distance_field(area, resolution=RESOLUTION):
    """Baked navigation clearance in Habitat [x,z] metres. Graph labels only."""
    xmin, zmin, xmax, zmax = area.bounds
    x = np.arange(xmin - 1.0, xmax + 1.0, resolution)
    z = np.arange(zmin - 1.0, zmax + 1.0, resolution)
    inside = sh.contains_xy(area, x[:, None], z)
    field = (distance_transform_edt(inside) - distance_transform_edt(~inside)) * resolution
    return np.array([x[0], z[0]], np.float32), field.astype(np.float32)


def cache(args):
    excluded = set(load_benchmark(args.source)["assets"])
    train = load_episodes(args.source, split="train")
    meshes = {p.stem: p for p in args.meshes.glob("*.navmesh")}
    groups = select(train, meshes, excluded)
    if len(groups) != 37 or any(
        e.split != "train" or s in excluded for s, v in groups.items() for e in v
    ):
        raise ValueError("Unexpected split")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"resolution": RESOLUTION, "train": [], "dev": []}
    for idx, (name, episodes) in enumerate(groups.items()):
        # Disjoint scenes for a small inner development split. Never read held-out VLN assets.
        manifest["dev" if idx % 4 == 0 else "train"].append(name)
        path = out / f"{name}.npz"
        if path.exists():
            continue
        mesh = NavMesh(meshes[name])
        offset, field = distance_field(mesh.area)
        sensor = read_sensor(args.scenes / (name + ".gs.ply"))
        paths = [pose_path(e) for e in episodes]
        poses = np.concatenate(paths).astype(np.float32)
        endpoints = np.stack([np.stack((p[0], p[-1])) for p in paths]).astype(np.float32)
        with path.with_suffix(".partial").open("wb") as f:
            np.savez(
                f,
                field=field,
                offset=offset,
                columns=sensor._columns,
                occupied=sensor._occupied,
                origin=sensor._origin,
                poses=poses,
                endpoints=endpoints,
            )
        path.with_suffix(".partial").replace(path)
        print(idx, name, len(poses), field.shape, sensor._occupied.shape, flush=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "meshes", "scenes", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    cache(p.parse_args())
