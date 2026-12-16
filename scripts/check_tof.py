"""Check four ToF arrays against Splax expected depth at training poses.

This compares two approximations of the same 3DGS reconstruction. Splax
depth is composited camera Z, not physical ground truth. The production
ToF sensor uses only CPU voxels and never renders depth.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import splax

from scale_nav.data import load_episodes
from scale_nav.geometry import habitat_poses
from scale_nav.render import Camera
from scale_nav.tof import FOV_DEG, MAX_RANGE_M, ToFSensor

# An odd number of pixels per ToF zone aligns each zone's center exactly.
_STRIDE = 33
_SIZE = 8 * _STRIDE
_FOCAL = _SIZE / (2 * np.tan(np.radians(FOV_DEG / 2)))


@jax.jit
def _depth(splats, view):
    image, alpha = splax.render(
        *splats.params,
        viewmat=view,
        img_shape=(_SIZE, _SIZE),
        f=(float(_FOCAL), float(_FOCAL)),
        background=jnp.zeros(3),
        render_depth=True,
    )
    mid = slice(_STRIDE // 2, None, _STRIDE)
    return image[mid, mid, 3], alpha[mid, mid]


def reference(camera, world):
    x, y, z, heading = world
    # Construct Habitat world -> OpenCV transforms independently of BODY_RAYS.
    depths, coverage = [], []
    for angle in heading - np.arange(4) * np.pi / 2:
        c, s = np.cos(angle), np.sin(angle)
        view = np.eye(4, dtype=np.float32)
        view[:3, :3] = [[s, 0, c], [0, -1, 0], [c, 0, -s]]
        view[:3, 3] = -view[:3, :3] @ [x, z, -y]
        depth, alpha = _depth(camera.splats, jax.device_put(view, camera.device))
        depths.append(np.asarray(depth))
        coverage.append(np.asarray(alpha))
    uv = (np.arange(8) - 3.5) * _STRIDE / _FOCAL
    factor = np.sqrt(1 + uv**2 + uv[:, None] ** 2)
    return np.minimum(MAX_RANGE_M, np.asarray(depths) * factor), np.asarray(coverage)


def measure(scene, poses):
    camera = Camera(scene)
    camera.splats.means.block_until_ready()
    t = perf_counter()
    sensor = ToFSensor(camera)
    build = perf_counter() - t
    predicted, expected, coverage, timing = [], [], [], []
    for pose in poses:
        t = perf_counter()
        measured = sensor.sense(pose)
        timing.append((perf_counter() - t) * 1000)
        assert measured.shape == (4, 8, 8) and measured.dtype == np.float32
        assert np.all((measured > 0) & (measured <= MAX_RANGE_M))
        predicted.append(measured)
        ref, alpha = reference(camera, pose)
        expected.append(ref)
        coverage.append(alpha)
    mask = np.asarray(coverage) >= 0.95
    pred, ref = np.asarray(predicted)[mask], np.asarray(expected)[mask]
    error = np.abs(pred - ref)
    return {
        "scene": scene.name,
        "poses": len(poses),
        "rays": int(mask.size),
        "covered_rays": int(mask.sum()),
        "build_s": build,
        "median_scan_ms": float(np.median(timing)),
        "median_absolute_error_m": float(np.median(error)),
        "p90_absolute_error_m": float(np.percentile(error, 90)),
        "within_25cm": int(np.sum(error <= 0.25)),
        "reference_under_3m": int(np.sum(ref < 3)),
        "missed_under_3m": int(np.sum((ref < 3) & (pred == MAX_RANGE_M))),
        "under_1m_despite_reference_beyond_2m": int(np.sum((pred < 1) & (ref > 2))),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument(
        "--scenes", nargs="+", default=["0001_839920", "0271_840786", "0509_840532"]
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    training = load_episodes(args.source, split="train")
    report = []
    for scene in args.scenes:
        ep = next(ep for ep in training if ep.scene_id == scene)
        trajectory = habitat_poses(ep.body_positions, ep.quats)
        poses = trajectory[np.linspace(0, len(trajectory) - 1, 5, dtype=int)]
        result = measure(args.data / "scenes" / (scene + ".gs.ply"), poses)
        print(json.dumps(result), flush=True)
        report.append(result)
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
