"""Compare the fast optical-pose path to the native Crazyflow FPV camera."""

import argparse
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np
from PIL import Image

from crazyflow import Drone, Sim
from crazyflow.sim.sensors.splat import build_render_splat_fn
from crazyflow.sim.splat import attach_splats
from scale_nav.data import load_episodes
from scale_nav.geometry import vertical_fov
from scale_nav.render import Camera


def main():
    from scipy.spatial.transform import Rotation

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--scene", default="0007_840137")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    ep = next(ep for ep in load_episodes(args.source) if ep.scene_id == args.scene)
    path = args.data / "scenes" / f"{ep.scene_id}.gs.ply"
    sim = Sim(drone=Drone.cf21B_500, fused_mjx_model=False, device="gpu")
    cam = sim.mj_model.cam("0:fpv_cam")
    sim.mj_model.cam_fovy[cam.id] = vertical_fov(512, 288, ep.hfov)
    mount = Rotation.from_quat(cam.quat, scalar_first=True)
    attach_splats(sim, scene=path)
    native = build_render_splat_fn(sim, drones=0, resolution=(512, 288), background=(0.0, 0.0, 0.0))
    camera = Camera(path)
    results = []
    for i in (0, len(ep.positions) // 2, len(ep.positions) - 1):
        # Static comparison only. Express both poses in the scene's Y-up frame.
        # No physics tick, ground clipping or controller is used here.
        center = ep.camera_positions[i]
        rot = Rotation.from_quat(ep.quats[i], scalar_first=True)
        body = rot * mount.inv()
        state = sim.data.states.replace(
            pos=jnp.asarray(center - body.apply(cam.pos), dtype=jnp.float32)[None, None],
            quat=jnp.asarray(body.as_quat(), dtype=jnp.float32)[None, None],
        )
        data = sim.data.replace(states=state, core=sim.data.core.replace(mjx_synced=False))
        ref = np.asarray(native(data)[0, 0])
        ref = np.round(np.clip(ref, 0, 1) * 255).astype(np.uint8)
        test = camera.rgb(center, rot.as_matrix(), ep.hfov)
        diff = np.abs(test.astype(float) - ref)
        results.append(
            {
                "frame": i,
                "mae_u8": float(diff.mean()),
                "p99_u8": float(np.percentile(diff, 99)),
                "mean_intensity": float(test.mean()),
            }
        )
        Image.fromarray(np.concatenate([ref, test], axis=1)).save(args.output / f"pair_{i}.png")
    report = {"episode": ep.episode_id, "gaussians": camera.count, "frames": results}
    print(json.dumps(report, indent=2))
    (args.output / "parity.json").write_text(json.dumps(report, indent=2) + "\n")
    if any(f["mae_u8"] > 1 or f["p99_u8"] > 3 for f in results):
        raise RuntimeError("FPV parity check failed")


if __name__ == "__main__":
    main()
