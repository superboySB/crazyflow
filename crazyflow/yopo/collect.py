"""Batched JAX camera dataset generation. One self-contained shard per forest."""

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from . import world


def read_shard(path, frames):
    """Require a complete per-map collection before training or resuming."""
    x, y, z = world.GRID
    expected = {
        "depth": ((frames, 96, 160), np.uint16),
        "pos": ((frames, 3), np.float32),
        "rot": ((frames, 3, 3), np.float32),
        "esdf": ((x // 2, y // 2, z // 2 + 31), np.float32),
    }
    arrays = []
    with np.load(path, allow_pickle=False) as shard:
        for key, (shape, dtype) in expected.items():
            array = shard[key]
            if array.shape != shape or array.dtype != dtype or not np.isfinite(array).all():
                raise ValueError(f"Invalid {key} in {path}, expected finite {shape} {dtype}")
            arrays.append(array)
    return tuple(arrays)


@jax.jit
def images(grid, pos, rot):
    d = world.render(grid, pos, rot)
    return jnp.rint(d * (65535.0 / 20.0)).astype(jnp.uint16)


def collect(
    path: Path,
    seed: int,
    maps: int,
    frames: int,
    batch: int,
    pillars: int = 0,
    precision: str | None = None,
) -> None:
    """Keep different camera precision settings in separate collections."""
    path.mkdir(exist_ok=True, parents=True)
    if min(maps, frames, batch) < 1 or frames % batch:
        raise ValueError("maps and frames must be positive, frames must be divisible by batch")
    config = dict(seed=seed, maps=maps, frames=frames, batch=batch)
    if precision is not None:
        config["precision"] = precision
    if not 0 <= pillars < maps:
        raise ValueError("Reserve the final forest for validation")
    if pillars:
        config["pillars"] = pillars
    meta = path / "collection.json"
    if meta.exists() and json.loads(meta.read_text()) != config:
        raise ValueError(f"Different collection already exists at {path}")
    meta.write_text(json.dumps(config, indent=2) + "\n")
    print(config, jax.devices())
    with jax.default_matmul_precision(precision):
        _collect_maps(path, seed, maps, frames, batch, pillars)


def _collect_maps(path: Path, seed: int, maps: int, frames: int, batch: int, pillars: int) -> None:
    tree = world.tree_points()
    poses = jax.jit(world.sample_pose, static_argnums=2)
    for index in range(maps):
        shard = path / f"forest-{index:03d}.npz"
        if shard.exists():
            read_shard(shard, frames)
            print(f"Reusing {shard}")
            continue
        start = time.monotonic()
        key = jax.random.key(seed + index)
        grid = world.columns(key) if index < pillars else world.forest(key, tree)
        esdf = world.build_esdf(grid)
        pos, rot, valid = poses(jax.random.fold_in(key, 1), grid, frames)
        if int(valid) < frames:
            raise RuntimeError("Not enough free poses")
        print(f"map {index}: ESDF {esdf.shape}, poses ready in {time.monotonic() - start:.1f}s")
        depth = np.empty((frames, 96, 160), np.uint16)
        for i in range(0, frames, batch):
            depth[i : i + batch] = np.asarray(images(grid, pos[i : i + batch], rot[i : i + batch]))
            if i == 0:
                print(f"first camera batch ready in {time.monotonic() - start:.1f}s")
        with shard.with_suffix(".tmp").open("wb") as dest:
            np.savez(dest, depth=depth, pos=pos, rot=rot, esdf=esdf)
        shard.with_suffix(".tmp").replace(shard)
        print(
            f"{shard} in {time.monotonic() - start:.1f}s, "
            f"mean depth {depth.mean() * 20 / 65535:.2f}m"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/yopo-data"))
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--maps", type=int, default=11)
    parser.add_argument("--frames", type=int, default=8192)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument(
        "--precision", choices=["highest"], help="use full FP32 for map and camera rotations"
    )
    parser.add_argument(
        "--pillars", type=int, default=0, help="replace the first N maps with pillars"
    )
    args = parser.parse_args()
    collect(
        args.output, args.seed, args.maps, args.frames, args.batch, args.pillars, args.precision
    )
