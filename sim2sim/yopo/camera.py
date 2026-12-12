"""Compare the native, ROS and JAX cameras on two recorded flights in one cave."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import jax
    import native
    from numpy.lib.npyio import NpzFile

ASSETS = Path("assets/yopo/evaluation")
OUTPUT = Path("outputs/yopo-camera")


def reference(scene: native.Scene, states: np.ndarray, data: NpzFile) -> np.ndarray:
    """Render the original unquantized camera and check the saved policy inputs."""
    import cv2

    raw = np.stack([scene.depth(s[:3], s[6:]) for s in states])
    np.testing.assert_allclose(raw[data["raw_frame"]], data["raw"], atol=1e-4, rtol=0)
    # This particular flight has no pixels that require ROS hole filling.
    if not np.isfinite(raw).all() or raw.min() < 0.04:
        raise ValueError("Unexpected invalid depth in the reference flight")
    depth = np.stack([cv2.resize(x, (160, 96), interpolation=cv2.INTER_NEAREST) for x in raw])
    depth = depth.clip(0, 20)
    codes = (depth / 20 * 255).astype(np.uint8)
    np.testing.assert_array_equal(codes, data["depth"])
    return depth


def compare(
    grid: jax.Array, pos: np.ndarray, rot: np.ndarray, depth: np.ndarray
) -> dict[str, float | int]:
    """Use the same camera, grid and poses, before uint16 training-data encoding."""
    from crazyflow.yopo import world

    images = [
        np.asarray(world.render(grid, pos[i : i + 32], rot[i : i + 32]))
        for i in range(0, len(pos), 32)
    ]
    actual = np.concatenate(images)
    if actual.shape != depth.shape or not np.isfinite(actual).all():
        raise ValueError("Invalid JAX depth")
    error = np.abs(actual - depth)
    codes = np.abs((actual / 20 * 255).astype(np.int16) - (depth / 20 * 255).astype(np.int16))
    return dict(
        mean_abs_m=float(error.mean(dtype=np.float64)),
        p99_abs_m=float(np.quantile(error, 0.99)),
        max_abs_m=float(error.max()),
        over_10cm=int((error > 0.1).sum()),
        over_1m=int((error > 1).sum()),
        uint8_equal=int((codes == 0).sum()),
        uint8_within_one=int((codes <= 1).sum()),
    )


def run(stage: str) -> None:
    """Run one side of the comparison in the corresponding Docker image."""
    report = json.loads((ASSETS / "cave.json").read_text())
    with np.load(ASSETS / "cave-io.npz", allow_pickle=False) as data:
        seed = int(data["seed"])
        row = next(r for r in report["rows"] if r["seed"] == seed)
        trace = data["trace"]
        digest = hashlib.sha256(trace.tobytes()).hexdigest()
        if digest != row["policy"]["trace_sha256"] or str(data["map_sha256"]) != row["map_sha256"]:
            raise ValueError("Saved flight does not match the paired cave report")
        # First 100 Hz tick at or after each 33 Hz camera deadline.
        ticks = (np.arange(row["policy"]["depth_frames"]) * 100 + 32) // 33
        states = trace[ticks]
        path = OUTPUT / "depth.npy"
        if stage == "native":
            import native

            scene = native.Scene(seed, report["maze_type"])
            if scene.digest != row["map_sha256"]:
                raise ValueError("The regenerated map differs from the reference")
            OUTPUT.mkdir(parents=True, exist_ok=True)
            np.save(path, reference(scene, states, data))
            # The real ROS flight has its own poses, start time and scheduling.
            raw = hashlib.sha256()
            for pose in data["ros_poses"]:
                raw.update(scene.depth(pose[:3], pose[3:]).tobytes())
            (OUTPUT / "ros.sha256").write_text(raw.hexdigest() + "\n")
            return

        import jax
        import jax.numpy as jnp
        from scipy.spatial.transform import Rotation

        from crazyflow.yopo import world

        depth = np.load(path, allow_pickle=False)
        grid = jnp.asarray(np.unpackbits(data["grid_bits"]).reshape(data["shape"]), dtype=bool)
        # Translate the camera and the grid together, keeping voxel coordinates fixed.
        shift = np.asarray(world.ORIGIN, np.float32) - data["origin"]
        pos = states[:, :3].astype(np.float32) + shift
        rot = Rotation.from_quat(states[:, 6:]).as_matrix().astype(np.float32)
        result = dict(
            seed=seed,
            maze_type=report["maze_type"],
            source=report["source"],
            map_sha256=row["map_sha256"],
            trace_sha256=digest,
            fixture_sha256=hashlib.sha256((ASSETS / "cave-io.npz").read_bytes()).hexdigest(),
            ros_frames=len(data["ros_poses"]),
            ros_depth_bit_exact=(OUTPUT / "ros.sha256").read_text().strip()
            == str(data["ros_depth_sha256"]),
            jax_device=jax.devices()[0].device_kind,
            jax_version=jax.__version__,
            shape=depth.shape,
            pixels=depth.size,
            default=compare(grid, pos, rot, depth),
        )
        # Diagnostic only. The released model was trained with default precision.
        with jax.default_matmul_precision("highest"):
            result["highest"] = compare(grid, pos, rot, depth)
        output = json.dumps(result, indent=2)
        (OUTPUT / "report.json").write_text(output + "\n")
        print(output)


if __name__ == "__main__":
    run(sys.argv[1])
