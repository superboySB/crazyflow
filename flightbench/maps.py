"""Convert the FlightBench surface clouds and topological guides into a JAX map bank."""

import argparse
import hashlib
import io
import shutil
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter1d
from scipy.optimize import minimize
from scipy.spatial import cKDTree

URL = "https://drive.usercontent.google.com/download?id=1eBNju9oelVIcZc-yNd5Tm5ABRCHuhc8S&export=download&authuser=0&confirm=t"
SHA256 = "723b20542af845702c25980a0900d3533ea281e8f5d2df8d0c5e69545e9fd69f"
NAMES = (
    "forest-low",
    "forest-mid",
    "forest-high",
    "maze-low",
    "maze-mid",
    "maze-high",
    "racing-low",
    "racing-mid",
)
MAP_ID = (0, 1, 2, 3, 3, 3, 4, 4)
YAW = (0.7854, -0.895, -0.7854, -1.5708, -1.5708, 2.094, -2.43, 1.5708)
DEFAULT = "outputs/maps.npz"
# Each cell of the training distance field is 10 cm across. It is derived
# from the full 5 cm FlightBench surface, not a hand-drawn approximation.
SDF_SHAPE = (301, 302, 64)
DS = 0.10
NS = 450


def read_cloud(blob):
    header, points = blob.split(b"end_header\n", 1)
    if b"format binary_little_endian 1.0" not in header or header.count(b"property double") != 3:
        raise ValueError("Unexpected FlightBench PLY format")
    xyz = np.frombuffer(points, dtype="<f8").reshape(-1, 3)
    if f"element vertex {len(xyz)}\n".encode() not in header:
        raise ValueError("Unexpected vertex count")
    return xyz


def field(points):
    """Use separable coordinates to preserve the complete raw cloud losslessly."""
    axes = [np.unique(points[:, k]) for k in range(3)]
    occupied = np.zeros(tuple(len(a) for a in axes), bool)
    ijk = np.rint((points - points.min(0)) * 20).astype(int)
    occupied[tuple(ijk.T)] = True
    assert occupied.sum() == len(points)
    assert all(np.array_equal(axis[ijk[:, i]], points[:, i]) for i, axis in enumerate(axes))
    sdf = distance_transform_edt(~occupied)[::2, ::2, ::2] * 5.0
    # One byte per grid vertex, in cm, truncated at 255 cm.
    out = np.zeros(SDF_SHAPE, np.uint8)
    out[tuple(map(slice, sdf.shape))] = np.minimum(255, np.rint(sdf))
    return out, (*axes, np.packbits(occupied))


def cloud(bank, idx):
    axes = [bank[f"raw{idx}_{k}"] for k in range(3)]
    shape = tuple(map(len, axes))
    used = np.unpackbits(bank[f"raw{idx}_3"], count=np.prod(shape)).reshape(shape)
    return np.stack([axis[i] for axis, i in zip(axes, np.where(used), strict=True)], -1)


def resample(vertices, spacing):
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(vertices, axis=0), axis=1))]
    t = np.arange(0, length[-1], spacing)
    path = np.stack([np.interp(t, length, x) for x in vertices.T], axis=1)
    return path, length[-1]


def optimize(raw, gates, tree):
    """Smooth a topology while preserving gate order, bending away from surfaces."""
    route, _ = resample(raw, 0.25)
    route = np.vstack((route, raw[-1]))
    idx = np.argmin(np.linalg.norm(route[:, None] - gates[None], axis=-1), axis=0)
    target = route.copy()
    target[idx] = gates
    penalty = np.full((len(route), 1), 0.02)
    penalty[idx] = 25.0
    penalty[[0, -1]] = 500.0

    def fg(x):
        q = x.reshape(-1, 3)
        delta = q - target
        d, i = tree.query(q)
        deficit = np.minimum(d - 0.60, 0)
        diff = np.diff(q, axis=0)
        bend = np.diff(diff, axis=0)
        f = (
            (penalty * delta**2).sum()
            + 6 * (deficit**2).sum()
            + 22 * (bend**2).sum()
            + 2 * ((diff - np.diff(route, axis=0)) ** 2).sum()
        )
        grad = penalty * delta + (6 * deficit / np.maximum(1e-8, d))[:, None] * (q - tree.data[i])
        g = 2 * (diff - np.diff(route, axis=0))
        g[1:] += 22 * bend
        g[:-1] -= 22 * bend
        grad[1:] += g
        grad[:-1] -= g
        return f, 2 * grad.ravel()

    opt = minimize(
        fg, route.ravel(), jac=True, method="L-BFGS-B", options=dict(maxiter=600, ftol=1e-11)
    )
    smoothed = opt.x.reshape(-1, 3)
    smoothed[0], smoothed[-1] = raw[0], raw[-1]
    path, length = resample(smoothed, DS)
    path = np.vstack((path, raw[-1]))
    dirs = gaussian_filter1d(np.gradient(path, axis=0), sigma=3.0, axis=0)
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    curv = np.gradient(dirs, axis=0) / DS
    features = np.column_stack((path, dirs, curv, tree.query(path)[0]))
    features = np.pad(features, ((0, NS - len(features)), (0, 0)), "edge")
    return features, length


def prepare(archive, dest):
    if not archive.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        tmp = archive.with_suffix(".part")
        with urllib.request.urlopen(URL, timeout=180) as response, tmp.open("wb") as f:
            shutil.copyfileobj(response, f)
        with tmp.open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != SHA256:
                raise ValueError(f"Invalid scene download, inspect {tmp}")
        tmp.replace(archive)
    with archive.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != SHA256:
            raise ValueError("Unexpected scene.zip SHA-256")
    out, rows, grids, bounds = {}, [], [], []
    with zipfile.ZipFile(archive) as z:
        for i, (name, sid) in enumerate(zip(NAMES, MAP_ID, strict=True)):
            if sid == len(grids):
                points = read_cloud(z.read(name + "/env-surface.ply"))
                tree = cKDTree(points)
                grid, packed = field(points)
                grids.append(grid)
                bounds.append(np.stack([points.min(0), points.max(0)]))
                out.update({f"raw{sid}_{j}": a for j, a in enumerate(packed)})
            paths = []
            for file in sorted(z.namelist()):
                if file.startswith(name + "/roadmap_shortened_unique_path") and file.endswith(
                    "_0.csv"
                ):
                    path = np.loadtxt(io.BytesIO(z.read(file)), delimiter=",").reshape(-1, 6)
                    paths.append(path)
            gates = np.stack([p[-1, 3:] for p in paths])
            raw = np.vstack([paths[0][0, :3], np.concatenate(paths)[:, 3:]])
            assert np.allclose(raw[:-1], np.concatenate(paths)[:, :3])
            guide, length = optimize(raw, gates, tree)
            raw_path, _ = resample(raw, DS)
            # maze-low has a different training goal and ROS benchmark endpoint.
            target = raw[-1] if i != 3 else np.array([-4.2, -9.5, 2.5])
            start = raw[0].copy()
            if i in (0, 1, 6):
                start[2] = 2.07
            print(
                f"{name:12} length {length:.2f} m, min clearance "
                f"{tree.query(raw_path)[0].min():.3f} -> "
                f"{guide[:, 9].min():.3f} m, {len(gates)} gates",
                flush=True,
            )
            out[f"polyline{i}"] = raw
            rows.append(
                dict(
                    guide=guide,
                    length=length,
                    start=start,
                    goal=target,
                    gates=np.pad(gates, ((0, 4 - len(gates)), (0, 0)), mode="edge"),
                )
            )
    for name in rows[0]:
        out[name] = np.array([r[name] for r in rows], dtype=np.float32)
    out.update(
        field=np.stack(grids),
        bounds=np.array(bounds, np.float32),
        sid=np.array(MAP_ID, np.int32),
        yaw=np.array(YAW, np.float32),
        n_gates=np.array([1, 1, 1, 1, 1, 2, 2, 4], np.int32),
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest, **out)
    return dest


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("outputs/scene.zip"))
    parser.add_argument("--out", type=Path, default=Path(DEFAULT))
    args = parser.parse_args(argv)
    print(prepare(args.archive, args.out))
