"""Collect registered RGB pairs, metric relative poses and optical depth from a single 3DGS PLY."""

import argparse
import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.spatial.transform import Rotation

from . import data, splat, world


def propose(rng, batch, region, yaw):
    """Match data.sample's kinematic baseline prior, rotated by a nominal yaw in degrees."""
    u = rng.uniform(-1, 1, size=(batch, 10))
    idle = u[:, :1] < -0.75
    velocity = np.where(idle, 0, [1.48, 0, 0] + u[:, 1:4] * [1.6, 0.99, 0.58])
    accel = np.where(idle, 0, u[:, 4:7] * [2.6, 2.7, 1.6])
    roll = -0.09 * accel[:, 1] + 0.10 * u[:, 7]
    pitch = 0.09 * accel[:, 0] + 0.10 * u[:, 8]
    angles = np.stack((roll, pitch, np.deg2rad(yaw) + 0.17 * u[:, 9]), axis=1)
    previous = angles + np.where(idle, 0, rng.normal(0, 0.045, (batch, 3)))
    poses = np.stack((previous, angles), axis=1)
    rot = Rotation.from_euler("xyz", poses.reshape(-1, 3)).as_matrix()
    pos = rng.uniform(*region, size=(batch, 3))
    shift = Rotation.from_euler("z", yaw, degrees=True).apply(-0.10 * velocity + 0.005 * accel)
    return np.stack((pos + shift, pos), axis=1).astype("f"), rot.reshape(batch, 2, 3, 3).astype("f")


@jax.jit
def safe(boxes, positions, region, clearance):
    # Distance to a closed solid is 1-Lipschitz. The midpoint sphere encloses
    # the straight baseline as well as both optical centres, including at rest.
    centre = positions.mean(axis=1)
    radius = 0.5 * jnp.linalg.norm(positions[:, 1] - positions[:, 0], axis=1)
    inside = ((positions >= region[0]) & (positions <= region[1])).all(axis=(1, 2))
    return inside & (world.clearance(boxes, centre) > clearance + radius)


@jax.jit
def capture(cloud, positions, rotations):
    rgb, d = jax.vmap(splat.render, in_axes=(None, 0, 0))(
        cloud, positions.reshape(-1, 3), rotations.reshape(-1, 3, 3)
    )
    images = jnp.rint(rgb * 255).astype(jnp.uint8).reshape(-1, 2, world.HEIGHT, world.WIDTH, 3)
    pose = data.relative_pose(positions[:, 0], rotations[:, 0], positions[:, 1], rotations[:, 1])
    return images, d[1::2], pose


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def run(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    bounds = np.array(args.bounds).reshape(2, 3) if args.bounds else None
    cloud = splat.load_ply(args.ply, bounds=bounds, max_points=args.gaussians)
    boxes = (
        np.load(args.boxes, allow_pickle=False).astype("f")
        if args.boxes
        else splat.proxy_boxes(cloud, min_alpha=args.alpha, sigma=args.sigma)
    )
    if (
        boxes.ndim != 2
        or boxes.shape[1] != 9
        or not len(boxes)
        or not np.isfinite(boxes).all()
        or not (boxes[:, 3:6] > 0).all()
    ):
        raise ValueError("Expected nonempty finite N x 9 boxes with positive half-sizes")
    cloud, boxes = jax.device_put((cloud, boxes))
    region = np.asarray(args.region, "f").reshape(2, 3)
    if not np.isfinite(region).all() or not (region[1] > region[0]).all():
        raise ValueError("Expected a finite, ordered sampling region")
    rng = np.random.default_rng(args.seed)
    chunk = max(args.batch, 64)
    selected = []
    n = 0
    for _ in range(100 * ((args.pairs + chunk - 1) // chunk)):
        pos, rot = propose(rng, chunk, region, args.yaw)
        valid = np.asarray(safe(boxes, pos, region, args.clearance))
        selected.append((pos[valid], rot[valid]))
        n += valid.sum()
        if n >= args.pairs:
            break
    else:
        raise ValueError("Too few collision-free pairs; check --region, --clearance and geometry")
    positions, rotations = [np.concatenate(x)[: args.pairs] for x in zip(*selected)]
    print(f"{len(cloud.alpha)} Gaussians, {len(boxes)} boxes, {args.pairs} pairs", flush=True)
    frames = []
    for begin in range(0, args.pairs, args.batch):
        end = min(begin + args.batch, args.pairs)
        frames.append(jax.device_get(capture(cloud, positions[begin:end], rotations[begin:end])))
        if end % 256 == 0 or end == args.pairs:
            print("Rendered", end, flush=True)
    images, depth, pose = map(np.concatenate, zip(*frames))
    if not np.isfinite(depth).all() or not np.isfinite(pose).all() or not (depth < world.FAR).any():
        raise ValueError("Invalid optical data; check scene coordinates and camera orientation")
    config = dict(
        **vars(args),
        jax=jax.__version__,
        device=jax.devices()[0].device_kind,
        sha256={str(path): digest(path) for path in (args.ply, args.boxes) if path},
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as target:
        np.savez(
            target,
            images=images,
            depth=depth,
            pose=pose,
            positions=positions,
            rotations=rotations,
            config=json.dumps(config, default=str),
        )
    print("Saved", args.out, flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ply", type=Path, required=True)
    p.add_argument(
        "--bounds", nargs=6, type=float, help="crop Gaussian centres to min xyz, max xyz"
    )
    p.add_argument("--region", nargs=6, type=float, required=True, help="camera min xyz, max xyz")
    p.add_argument("--yaw", type=float, default=0.0, help="heading in degrees from +X toward +Y")
    p.add_argument(
        "--clearance", type=float, default=0.20, help="margin beyond body radius in metres"
    )
    p.add_argument("--gaussians", type=int, default=32768)
    p.add_argument("--boxes", type=Path, help="registered N x 9 solids instead of Gaussian proxies")
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--sigma", type=float, default=1.5)
    p.add_argument("--pairs", type=int, default=2048)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    if (
        min(args.batch, args.pairs, args.gaussians) <= 0
        or args.seed < 0
        or args.clearance < 0
        or not np.isfinite([args.clearance, args.yaw]).all()
        or args.out.suffix != ".npz"
    ):
        p.error(
            "Expected positive counts, valid yaw, nonnegative clearance/seed and an .npz output"
        )
    run(args)


if __name__ == "__main__":
    main()
