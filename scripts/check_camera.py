"""Validate ScaleNav pinhole projections against Crazyflow on CPU, without loading a PLY."""

import argparse
import json
from pathlib import Path

import jax
import mujoco
import numpy as np

from crazyflow import Drone, Sim
from crazyflow.sim.sensors.splat import camera_intrinsics, viewmats
from scale_nav.data import load_benchmark, load_episodes
from scale_nav.geometry import (
    H_TO_CF,
    benchmark_camera,
    camera_at,
    demo_camera,
    focal_length,
    habitat_poses,
    vertical_fov,
)

# isort: split
# Import Crazyflow before SciPy so it can configure array API support.
from scipy.spatial.transform import Rotation

WIDTH, HEIGHT = 512, 288
# Known (u, v, optical depth in metres) in the reference OpenGL camera.
PROBES = np.array([[256, 144, 1], [32, 24, 0.75], [480, 24, 1.75], [32, 264, 3], [480, 264, 5]])


def measure(expected, observed, hfov, intrinsics=None):
    """Unproject probes analytically. Reproject through the renderer's actual view matrices."""
    origin, rotation = map(np.asarray, expected)
    center, c2w = map(np.asarray, observed)
    # Construct reference rays directly from the horizontal half-angle.
    uv = PROBES[:, :2]
    pp = np.array([WIDTH / 2, HEIGHT / 2])
    rays = (uv - pp) * np.tan(np.deg2rad(hfov)[:, None, None] / 2) / pp[0]
    xyz = np.concatenate((rays, np.ones_like(rays[..., :1])), axis=-1)
    xyz = xyz * PROBES[:, 2:3] * [1, -1, -1]
    world = origin[:, None] + xyz @ rotation.swapaxes(-1, -2)
    vm = np.asarray(viewmats(center.astype(np.float32), c2w.astype(np.float32)))
    cv = world @ vm[:, :3, :3].swapaxes(-1, -2) + vm[:, None, :3, 3]
    if not np.isfinite(cv).all() or np.any(cv[..., 2] <= 0):
        raise ValueError("Non-finite or behind-camera reference points")
    if intrinsics is None:
        focal = np.array([focal_length(WIDTH, f) for f in hfov])[:, None, None]
    else:
        focal, pp = np.asarray(intrinsics).transpose(1, 0, 2)[:, :, None, :]
    pixels = pp + focal * cv[..., :2] / cv[..., 2:]
    worst = np.linalg.norm(pixels - uv, axis=-1).max(axis=-1)
    distance = np.linalg.norm(center - origin, axis=-1)
    angle = Rotation.from_matrix(c2w.swapaxes(-1, -2) @ rotation).magnitude()
    return {
        "poses": len(center),
        "p95_px": float(np.percentile(worst, 95)),
        "max_px": float(worst.max()),
        "poses_over_2px": int(np.sum(worst > 2)),
        "max_center_m": float(distance.max()),
        "max_orientation_deg": float(np.rad2deg(angle.max())),
    }


def compiled_fpv(expected, hfov):
    """Recover body poses from the compiled mount, then ask MuJoCo for camera transforms."""
    sim = Sim(drone=Drone.cf21B_500, fused_mjx_model=False, device="cpu")
    model, data = sim.mj_model, sim.mj_data
    cam = model.cam("0:fpv_cam")
    info = {
        "pos_body_m": cam.pos.tolist(),
        "quat_body_wxyz": cam.quat.tolist(),
        "native_vfov_deg": float(cam.fovy[0]),
    }
    mount = Rotation.from_quat(cam.quat, scalar_first=True).as_matrix()
    xyz, rot = expected
    target = xyz @ H_TO_CF.T, H_TO_CF @ rot
    bodies = target[1] @ mount.T
    origins = target[0] - bodies @ cam.pos
    quats = Rotation.from_matrix(bodies).as_quat(scalar_first=True)
    centers, rotations, intrinsics = [], [], []
    for pos, quat, fov in zip(origins, quats, hfov, strict=True):
        data.mocap_pos[0] = pos
        data.mocap_quat[0] = quat
        model.cam_fovy[cam.id] = vertical_fov(WIDTH, HEIGHT, fov)
        mujoco.mj_kinematics(model, data)
        mujoco.mj_camlight(model, data)
        centers.append(data.cam_xpos[cam.id].copy())
        rotations.append(data.cam_xmat[cam.id].reshape(3, 3).copy())
        intrinsics.append(camera_intrinsics(model, cam.id, (WIDTH, HEIGHT)))
    sim.close()
    return {**info, **measure(target, (centers, rotations), hfov, intrinsics)}


def simulation(episodes):
    """Audit replay, then isolate the lever arm and the stabilized yaw assumption."""
    position = np.concatenate([e.positions for e in episodes])
    quat = np.concatenate([e.quats for e in episodes])
    rotation = Rotation.from_quat(quat, scalar_first=True).as_matrix()
    lens = [len(e.quats) for e in episodes]
    initial = np.cumsum([0] + lens[:-1])
    hfov = np.repeat([e.hfov for e in episodes], lens)
    offset = np.repeat([e.forward_offset for e in episodes], lens)
    # ScaleNav prepare_data.py uses the horizontal projection of the optical axis.
    forward = -rotation[:, :, 2] * [1, 0, 1]
    forward /= np.linalg.norm(forward, axis=1, keepdims=True)
    origin = position + offset[:, None] * forward
    reference = origin, rotation
    replay = np.concatenate([e.camera_positions for e in episodes])
    replay_rot = Rotation.from_quat(np.roll(quat, -1, axis=-1)).as_matrix()
    online, stabilized = [], []
    for ep in episodes:
        poses = habitat_poses(ep.body_positions, ep.quats)
        # Legacy actions pivot one forward offset behind the recorded position.
        legacy = ep.episode_id.startswith("legacy_rerender/")
        arm = ep.forward_offset * (2 if legacy else 1)
        stabilized.extend(camera_at(p, poses[0], ep.quats[0], arm) for p in poses)
        online.extend(
            demo_camera(p, poses[0], ep.quats[0], ep.forward_offset, legacy) for p in poses
        )
    centers, c2w = map(np.array, zip(*online, strict=True))
    starts = origin[initial], rotation[initial]
    legacy = np.array([e.episode_id.startswith("legacy_rerender/") for e in episodes])
    old = initial[legacy]
    stats = {
        "replay": measure(reference, (replay, replay_rot), hfov),
        "virtual_reset": measure(starts, (centers[initial], c2w[initial]), hfov[initial]),
        "demo_camera": measure(reference, (centers, c2w), hfov),
        "legacy_single_offset_diagnostic": measure(
            (origin[old], rotation[old]), (position[old], c2w[old]), hfov[old]
        ),
        "stabilized_vs_recorded_diagnostic": measure(
            reference, zip(*stabilized, strict=True), hfov
        ),
    }
    return stats, (*starts, hfov[initial])


def benchmark(tasks):
    """Independently reconstruct ScaleNav's WXYZ formula and Habitat sensor offset."""
    stats = {}
    for mode, angles in (("reset", [0]), ("motion", [-90, -15, 15, 90, 180])):
        reference, corrected, stabilized, fovs = [], [], [], []
        for row in tasks:
            position = np.array(row["start_xyz"])
            position[1] += row["cam_height_m"]
            q = row["start_quat_wxyz"]
            w, x, y, z = q
            yaw = np.arctan2(2 * (w * y + z * x), 1 - 2 * (x * x + y * y))
            pitch = np.deg2rad(row["cam_pitch_deg"])
            offset = row["cam_forward_m"]
            local = offset * np.array([0, np.sin(pitch), -np.cos(pitch)])
            start = habitat_poses(position, q)
            for delta in np.deg2rad(angles):
                pose = start.copy()
                pose[3] += delta
                cy, sy = np.cos((yaw + delta) / 2), np.sin((yaw + delta) / 2)
                cp, sp = np.cos(pitch / 2), np.sin(pitch / 2)
                quat = q if mode == "reset" else [cp * cy, -sp * cy, cp * sy, -sp * sy]
                r = Rotation.from_quat(quat, scalar_first=True)
                reference.append((position + r.apply(local), r.as_matrix()))
                corrected.append(
                    benchmark_camera(
                        pose, row["cam_pitch_deg"], offset, q if mode == "reset" else None
                    )
                )
                stabilized.append(camera_at(pose, start, q, offset))
                fovs.append(row["hfov_deg"])
        expected = tuple(map(np.array, zip(*reference, strict=True)))
        if mode == "reset":
            starts = (*expected, fovs)
        stats[mode] = measure(expected, zip(*corrected, strict=True), fovs)
        stats[f"stabilized_{mode}_diagnostic"] = measure(
            expected, zip(*stabilized, strict=True), fovs
        )
    return stats, starts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="ScaleNav checkout")
    parser.add_argument("--output", type=Path, required=True, help="JSON report")
    args = parser.parse_args()
    with jax.default_device(jax.devices("cpu")[0]):
        train, first = simulation(load_episodes(args.root))
        evaluation, second = benchmark(load_benchmark(args.root)["episodes"])
        pos, rot, fov = (np.concatenate(pair) for pair in zip(first, second, strict=True))
        compiled = compiled_fpv((pos, rot), fov)
    checks = [
        train["replay"],
        train["virtual_reset"],
        train["demo_camera"],
        evaluation["reset"],
        evaluation["motion"],
        compiled,
    ]
    report = {
        "resolution": [WIDTH, HEIGHT],
        "probes_uv_depth_m": PROBES.tolist(),
        "benchmark_yaw_deltas_deg": [-90, -15, 15, 90, 180],
        "simulation": train,
        "habitatgs_ln": evaluation,
        "compiled_fpv": compiled,
        "passed": all(c["max_px"] <= 2 and c["max_center_m"] < 1e-5 for c in checks),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise SystemExit("Projection or optical center tolerance exceeded")


if __name__ == "__main__":
    main()
