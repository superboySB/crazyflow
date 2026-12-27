"""Estimate FlightBench scene difficulty from original filled clouds and unsmoothed guides."""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from . import maps


def voxel_centers(points, size=0.15):
    """Centroids of occupied Open3D-style voxels anchored at min_bound - voxel_size/2."""
    index = np.floor((points - points.min(0)) / size + 0.5).astype(np.int32)
    ids = np.ravel_multi_index(index.T, tuple(index.max(0) + 1))
    n = np.bincount(ids)
    occupied = n > 0
    return np.stack([np.bincount(ids, weights=x)[occupied] / n[occupied] for x in points.T], -1)


def aol(polyline, gates):
    pieces = np.diff(polyline, axis=0)
    length = np.linalg.norm(pieces, axis=1)
    direction = pieces / length[:, None]
    cos = (direction[1:] * direction[:-1]).sum(1)
    angles = np.arccos(np.clip(cos, -1, 1))
    between = np.linalg.norm(polyline[1:-1, None] - gates[None], axis=-1).min(1) < 1e-5
    return float(np.expm1(angles * np.where(between, 6.0, 2.0) / np.pi).sum() / length.sum())


def pose(route, step):
    d = np.diff(route, axis=0)
    length = np.linalg.norm(d, axis=-1)
    arc = np.r_[0, np.cumsum(length)]
    loc = np.arange(step, arc[-1] + step, step).clip(0, arc[-1])
    idx = np.searchsorted(arc, loc, side="right").clip(1, len(arc) - 1) - 1
    direction = d[idx] / length[idx, None]
    return route[idx] + (loc - arc[idx])[:, None] * direction, direction


def vo(tree, route):
    points, dirs = pose(route, 0.4)
    costs = []
    for p, d in zip(points, dirs, strict=True):
        rel = tree.data[tree.query_ball_point(p, 4.0)] - p
        distances = np.linalg.norm(rel, axis=1)
        cos = rel @ d / np.maximum(1e-9, distances)
        bins = np.searchsorted(np.cos(np.pi / np.array([5.0, 6.0, 8.0, 12.0])), cos, side="right")
        minima = np.full(5, np.inf)
        np.minimum.at(minima, bins, distances)
        costs.append(4.0 * (np.array([0.05, 0.1, 0.3, 0.55]) / minima[1:]).sum())
    return float(np.mean(costs))


def corridor(tree, route, rng):
    """Sample overlapping safe spheres. Reject an incomplete chain after bounded retries."""
    stations, _ = pose(route, 0.3)
    center = route[0]
    r = min(tree.query(center)[0] - 0.15, 4.0)
    radii = [r]
    for target in stations:
        if np.linalg.norm(center - route[-1]) < r:
            return radii
        axis = target - center
        gap = np.linalg.norm(axis)
        if gap < r:
            continue
        direction = axis / gap
        for _ in range(40):
            noise = rng.normal(size=(41, 3)) * (gap / 2)
            noise -= 0.5 * (noise @ direction)[:, None] * direction
            noise[0] = 0.0
            xyz = target + noise
            dist = np.linalg.norm(xyz - center, axis=1)
            candidate = np.minimum(4.0, tree.query(xyz)[0] - 0.15)
            ok = (candidate > 0) & (dist >= np.abs(candidate - r)) & (dist <= r + candidate)
            if not ok.any():
                continue
            # Exact lens overlap of two spheres.
            overlap = (
                np.pi
                * (r + candidate - dist) ** 2
                * (dist**2 + 2 * dist * (r + candidate) - 3 * (r - candidate) ** 2)
                / (12 * dist)
            )
            advance = noise @ direction
            penalty = 0.35 * advance + 0.10 * np.linalg.norm(
                noise - advance[:, None] * direction, axis=1
            )
            penalty[0] = 0.4
            score = 0.7 * 4 * np.pi * candidate**3 / 3 + 0.1 * overlap - penalty
            k = int(np.argmax(np.where(ok, score, -np.inf)))
            r = candidate[k]
            center = xyz[k]
            radii.append(r)
            break
        else:
            return None
    return radii if np.linalg.norm(center - route[-1]) < r else None


def difficulty(tree, route, gates, seed):
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(100):
        chain = corridor(tree, route, rng)
        if chain is None:
            continue
        narrow = np.sort(chain)[: len(chain) // 2]
        samples.append(float(2.0 * (1.0 / narrow).mean()))
        if len(samples) == 8:
            break
    if len(samples) < 8:
        raise RuntimeError("Unable to connect 8 corridors")
    return dict(TO=min(samples), VO=vo(tree, route), AOL=aol(route, gates), TO_trials=samples)


def main(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--maps", default=maps.DEFAULT)
    p.add_argument("--archive", type=Path, default=Path("outputs/scene.zip"))
    p.add_argument("--out", type=Path, default=Path("outputs/difficulty.json"))
    args = p.parse_args(argv)
    with args.archive.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != maps.SHA256:
            p.error("Expected the official scene archive")
    scores = {}
    with zipfile.ZipFile(args.archive) as z, np.load(args.maps, allow_pickle=False) as data:
        for scene, name in enumerate(maps.NAMES):
            if not scene or maps.MAP_ID[scene] != maps.MAP_ID[scene - 1]:
                raw = z.read(name + "/env.ply").split(b"end_header\n", 1)[1]
                points = np.frombuffer(raw, "<f4").reshape(-1, 3).astype(np.float64)
                tree = cKDTree(voxel_centers(points))
                del points, raw
            scores[name] = difficulty(
                tree, data[f"polyline{scene}"], data["gates"][scene], 2719 + scene
            )
            print(name, *(round(scores[name][k], 5) for k in ("TO", "VO", "AOL")), flush=True)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(scores, indent=2, allow_nan=False) + "\n")
