"""Read the pinned ScaleNav annotations directly, without Habitat or a GPU."""

from __future__ import annotations

import gzip
import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# These three files are roots of trust at ScaleNav 40b74e2. The manifest
# itself contains the byte counts and SHA-256 hashes of all packed labels.
_MANIFEST = "f5dcffc7263e9eda00bc239b464844c9a075ba91c181d3d2fb76e1c75b5f0ff8"
_BENCHMARKS = {
    "habitatgs_ln": "e8b10aee4be9f9c67f36d68fd5fd2cbf73bf9f86569ca19bd94fe6de078da672",
    "short_horizon_ovon": "1683718682dca24bb0e438e5da0e7c2079dc5e422267aafc6f69ae2244223a5e",
}


def _annotations(root):
    root = Path(root)
    return root / "annotations" if (root / "annotations").is_dir() else root


def verify_file(path, expected):
    """Check a local asset against an upstream {bytes, sha256} record."""
    path = Path(path)
    if "bytes" in expected and path.stat().st_size != expected["bytes"]:
        raise ValueError(f"Size mismatch: {path}")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected["sha256"]:
            raise ValueError(f"SHA-256 mismatch: {path}")


def _manifest(folder, *files):
    manifest = folder / "manifest.json"
    verify_file(manifest, {"sha256": _MANIFEST})
    spec = json.loads(manifest.read_bytes())
    for name in files:
        verify_file(folder / name, spec["files"][name])
    return spec


def habitat_yaw(quats):
    """Habitat +Y yaw, in radians. The identity looks along -Z."""
    q = np.asarray(quats, dtype=np.float64)
    w, x, y, z = np.moveaxis(q / np.linalg.norm(q, axis=-1, keepdims=True), -1, 0)
    return np.arctan2(2 * (w * y + x * z), 1 - 2 * (x * x + y * y))


def camera_positions(positions, quats, forward_offset):
    """Match scripts/prepare_data.py camera_positions, including float32 rounding."""
    yaw = habitat_yaw(quats)
    result = np.array(positions, copy=True)
    result[..., 0] -= np.sin(yaw).astype(result.dtype) * forward_offset
    result[..., 2] -= np.cos(yaw).astype(result.dtype) * forward_offset
    return result


def recover_actions(positions, quats):
    """Project a Habitat body trajectory onto each preceding horizontal basis."""
    yaw = habitat_yaw(quats)
    s, c = np.sin(yaw[:-1]), np.cos(yaw[:-1])
    dx, _, dz = np.diff(np.asarray(positions, dtype=np.float64), axis=0).T
    clockwise = -np.diff(yaw)
    return np.column_stack(
        (-s * dx - c * dz, c * dx - s * dz, np.arctan2(np.sin(clockwise), np.cos(clockwise)))
    )


@dataclass(frozen=True, eq=False)
class Episode:
    episode_id: str
    scene_id: str
    split: str
    instruction: str
    positions: np.ndarray  # Raw Habitat XYZ. Height already included.
    quats: np.ndarray  # WXYZ
    actions: np.ndarray  # forward [m], right [m], clockwise [rad]
    hfov: float  # degrees
    forward_offset: float  # metres
    pose_offset: int = 0
    action_offset: int = 0
    fps: int = 4

    @property
    def camera_positions(self):
        return camera_positions(self.positions, self.quats, self.forward_offset)

    @property
    def body_positions(self):
        """Action reference inferred for legacy rerenders. Never change the source RGB poses."""
        if self.episode_id.startswith("legacy_rerender/"):
            return camera_positions(self.positions.astype(float), self.quats, -self.forward_offset)
        return self.positions


def load_episodes(root, split="all", subset="full", instructions="goto") -> list[Episode]:
    """Load the released demonstration split ordered by scene, then by original key."""
    if split not in ("all", "train", "val") or subset not in ("full", "smoke"):
        raise ValueError("Expected split all/train/val and subset full/smoke")
    if instructions not in ("goto", "diverse", "diverse_iv"):
        raise ValueError(f"Unknown instruction variant {instructions}")
    folder = _annotations(root)
    spec = _manifest(folder, "simulation.jsonl.gz", "simulation.npz")
    smoke = set(spec["subsets"]["smoke"]["simulation"])
    with np.load(folder / "simulation.npz", allow_pickle=False) as packed:
        positions, quats, actions = (
            packed[k] for k in ("position", "quat_wxyz", "action_delta_body")
        )
    episodes = []
    p = a = 0
    with gzip.open(folder / "simulation.jsonl.gz") as stream:
        for line in stream:
            row = json.loads(line)
            n = row["num_frames"]
            if row["pose_offset"] != p or row["action_offset"] != a or n < 2:
                raise ValueError(f"Invalid packed offsets: {row['key']}")
            if (split == "all" or row["split"] == split) and (
                subset == "full" or row["key"] in smoke
            ):
                episodes.append(
                    Episode(
                        row["key"],
                        row["scene"],
                        row["split"],
                        row["instructions"][instructions],
                        positions[p : p + n],
                        quats[p : p + n],
                        actions[a : a + n - 1],
                        row["hfov_deg"],
                        row["cam_forward_m"],
                        p,
                        a,
                    )
                )
            p += n
            a += n - 1
    if positions.shape != (p, 3) or quats.shape != (p, 4) or actions.shape != (a, 3):
        raise ValueError("Packed trajectory lengths or channels differ from the index")
    return sorted(episodes, key=lambda ep: (ep.scene_id, ep.episode_id))


def load_benchmark(root, benchmark="habitatgs_ln", subset="full") -> dict:
    """Return the raw benchmark dictionary, not a prepared episode or a policy input."""
    if benchmark not in _BENCHMARKS:
        raise ValueError(f"Unknown benchmark {benchmark}")
    path = _annotations(root) / "evaluation" / f"{benchmark}.json"
    verify_file(path, {"sha256": _BENCHMARKS[benchmark]})
    data = json.loads(path.read_bytes())
    index = {f"{r['scene_id']}/{r['episode_id']}": r for r in data["episodes"]}
    if len(index) != len(data["episodes"]) or data["benchmark"] != benchmark:
        raise ValueError("Duplicate or mismatched benchmark episodes")
    if subset != "full":
        if subset not in data["subsets"]:
            raise ValueError(f"Unknown subset {subset}")
        data["episodes"] = [index[key] for key in data["subsets"][subset]]
    return data


def prepare_task(row, labels_path=None) -> dict:
    """Convert one raw HabitatGS-LN floor pose and target to a scoring contract."""
    if "target_contract" in row:
        raise ValueError("Episode has already been prepared")
    task = {k: v for k, v in row.items() if k not in {"target_instance_id", "target_label"}}
    task["start_xyz"] = list(row["start_xyz"])
    task["start_xyz"][1] += row["cam_height_m"]
    condition = {"max_distance_m": 1.25}
    contract = {"success_condition": condition}
    if row["target_mode"] == "doorway":
        condition["type"] = "distance_to_navigation_goal"
    else:
        if labels_path is None:
            raise FileNotFoundError(f"Scene {row['scene_id']} requires InteriorGS labels.json")
        from scipy.spatial import ConvexHull

        labels = json.loads(Path(labels_path).read_bytes())
        target = str(row["target_instance_id"])
        matches = [obj for obj in labels if str(obj["ins_id"]) == target]
        if len(matches) != 1:
            raise ValueError(f"Expected one label for instance {target}, found {len(matches)}")
        points = np.unique([[p["x"], -p["y"]] for p in matches[0]["bounding_box"]], axis=0)
        contract["semantic_target_footprint_world_xz"] = points[
            ConvexHull(points).vertices
        ].tolist()
        task["target_mode"] = "object"  # Upstream prepare_episode also normalizes "near".
    task.update(target_contract=contract, scan_body_radius_m=0.25, scan_body_offset_m=0.18)
    return task


def audit_navmeshes(benchmark, directory) -> dict:
    """Check every official Habitat-GS file and sweep the shortest planar paths."""
    from .navmesh import NavMesh

    meshes = {}
    for scene, spec in benchmark["assets"].items():
        path = Path(directory) / f"{scene}.navmesh"
        verify_file(path, spec["navmesh"])
        meshes[scene] = NavMesh(path)

    distances = []
    for task in benchmark["episodes"]:
        mesh = meshes[task["scene_id"]]
        start, goal = np.asarray([task["start_xyz"], task["goal_xyz"]])
        if not np.allclose([start[1], goal[1]], mesh.floor_y):
            raise ValueError(f"Unexpected floor height for {task['scene_id']}")
        route = mesh.shortest_path(start[[0, 2]], goal[[0, 2]])
        if not len(route) or mesh.first_collision(route) is not None:
            raise ValueError(f"Unreachable goal: {task['scene_id']}/{task['episode_id']}")
        distances.append(float(np.linalg.norm(np.diff(route, axis=0), axis=1).sum()))
    return {
        "verified_scenes": len(meshes),
        "reachable_pairs": len(distances),
        "min_geodesic_m": min(distances),
        "mean_geodesic_m": float(np.mean(distances)),
        "max_geodesic_m": max(distances),
    }


def audit(root) -> dict:
    """Check the complete annotation set. No downloaded images or scene files required."""
    folder = _annotations(root)
    spec = _manifest(folder, "internet.jsonl.gz")
    episodes = load_episodes(folder)
    groups = {
        split: {e.scene_id for e in episodes if e.split == split} for split in ("train", "val")
    }
    counts = Counter(e.split for e in episodes)
    if (
        groups["train"] & groups["val"]
        or len({e.episode_id for e in episodes}) != len(episodes)
        or len(episodes) != spec["simulation"]["episodes"]
        or len(groups["train"] | groups["val"]) != spec["simulation"]["scenes"]
        or any(counts[k] != spec["simulation"][k] for k in groups)
    ):
        raise ValueError("Invalid simulation split")
    raw_errors, body_errors = [], []
    for e in episodes:
        if (
            not e.instruction.strip()
            or not 0 < e.hfov < 180
            or not np.isfinite(e.camera_positions).all()
            or not np.allclose(np.linalg.norm(e.quats, axis=-1), 1, rtol=0, atol=1e-4)
            or np.ptp(e.positions[:, 1]) > 1e-5
        ):
            raise ValueError(f"Invalid instruction, pose or camera: {e.episode_id}")
        raw_errors.append(np.abs(recover_actions(e.positions, e.quats) - e.actions).max(axis=0))
        error = np.abs(recover_actions(e.body_positions, e.quats) - e.actions).max(axis=0)
        if not np.all(error <= 2e-4):
            raise ValueError(f"Action consistency failed for {e.episode_id}: {error}")
        body_errors.append(error)

    clips = {split: set() for split in groups}
    segments = set()
    internet = Counter()
    with gzip.open(folder / "internet.jsonl.gz") as stream:
        for line in stream:
            r = json.loads(line)
            if r["segment_id"] in segments or r["fps"] != 4 or not 0 <= r["t0"] < r["t_end"]:
                raise ValueError(f"Invalid Internet segment {r['segment_id']}")
            segments.add(r["segment_id"])
            clips[r["split"]].add(r["clip"])
            internet[r["split"]] += 1
    if (
        clips["train"] & clips["val"]
        or any(internet[k] != spec["internet"][k] for k in clips)
        or len(clips["train"] | clips["val"]) != spec["internet"]["clips"]
    ):
        raise ValueError("Invalid Internet split")

    benchmarks = {}
    for name in _BENCHMARKS:
        data = load_benchmark(folder, name)
        scenes = {r["scene_id"] for r in data["episodes"]}
        if scenes & (groups["train"] | groups["val"]):
            raise ValueError("Test scene used by a demonstration")
        if name == "habitatgs_ln" and scenes != set(data["assets"]):
            raise ValueError("Test scene not covered by the asset manifest")
        benchmarks[name] = {"episodes": len(data["episodes"]), "scenes": len(scenes)}
    return {
        "manifest_sha256": _MANIFEST,
        "annotation_files": spec["files"],
        "benchmark_sha256": _BENCHMARKS,
        "internet_segments": dict(internet),
        "benchmarks": benchmarks,
        "simulation": {
            k: {
                "episodes": counts[k],
                "scenes": len(groups[k]),
                "actions": sum(len(e.actions) for e in episodes if e.split == k),
            }
            for k in groups
        },
        "legacy_rerenders": sum(e.episode_id.startswith("legacy_rerender/") for e in episodes),
        "max_abs_error_raw_m_m_rad": np.max(raw_errors, axis=0).tolist(),
        "max_abs_error_body_m_m_rad": np.max(body_errors, axis=0).tolist(),
        "hfov_deg": [min(e.hfov for e in episodes), max(e.hfov for e in episodes)],
        "camera_forward_m": [
            min(e.forward_offset for e in episodes),
            max(e.forward_offset for e in episodes),
        ],
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=audit.__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--navmeshes", type=Path, help="Optional directory of 45 HabitatGS-LN meshes"
    )
    args = parser.parse_args()
    result = audit(args.root)
    if args.navmeshes is not None:
        result["navmeshes"] = audit_navmeshes(load_benchmark(args.root), args.navmeshes)
    print(json.dumps(result, indent=2))
