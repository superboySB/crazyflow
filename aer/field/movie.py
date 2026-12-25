"""Replay paired ScaleNav logs using Crazyflow 39ca5980cbe8a19fe6b389bbcc1dbff0d5911886.

Run 'render' with scale_nav and ScaleNav/src on PYTHONPATH. Run 'encode' on CPU
with Pillow and PyAV. Pass --tiny to both stages for tinyj0 versus tinyb0.
The map and official distance metric are for replay only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from itertools import groupby
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from aer.field.hud import END, GOLD, INK, MUTED, TEXT, panel
from aer.field.hud import label as _text

FPS = 48
SIZE = (1920, 1080)
MAP = (326, 222)
POLICIES = {"jepa0": ("JEPA", "#54E2CA"), "bc0": ("BC", "#FF9A77")}
TINY = {"tinyj0": ("Tiny · JEPA", "#54E2CA"), "tinyb0": ("Tiny · BC", "#FF9A77")}


def _playlist(path: Path) -> list[dict]:
    items = json.loads(path.read_bytes())
    ids = [item["id"] for item in items]
    if (
        not ids
        or len(ids) != len(set(ids))
        or any(Path(i).name != i or not i or i in {".", ".."} for i in ids)
    ):
        raise ValueError("Use distinct flight IDs without directory components")
    return items


def _pair(args: argparse.Namespace, key: str, task: dict, digest: str) -> dict:
    from scale_nav.teacher import episode_seed

    pair = {}
    for policy in TINY if args.tiny else POLICIES:
        src = args.flights / f"{key}__{policy}.json"
        raw = src.read_bytes()
        row = json.loads(raw)
        if (
            row["scene"] != task["scene_id"]
            or row["episode"] != task["episode_id"]
            or row["seed"] != episode_seed(task["scene_id"], task["episode_id"])
            or row["instruction"] != task["instruction"]
            or row["mode"] != "state_dynamics"
            or row["termination"] not in END
            or row["policy"] != policy
            or row["cases_sha256"] != digest
            or not row["binding"]["ok"]
            or row["binding"]["seed"] != 0
            or not row["commands"]
            or len(row["commands"]) + 1 != len(row["poses"])
        ):
            raise ValueError(f"Mismatched flight: {src}")
        if args.tiny and (
            row["binding"].get("direct") is not True or row["binding"].get("kind") != policy
        ):
            raise ValueError(f"Expected direct {policy} binding for {src}")
        pair[policy] = dict(row, sha256=hashlib.sha256(raw).hexdigest())
    a, b = pair.values()
    if a["poses"][0] != b["poses"][0]:
        raise ValueError(f"Unpaired start for {key}")
    if not args.tiny and a["binding"]["tof_sha256"] != b["binding"]["tof_sha256"]:
        raise ValueError(f"Unpaired ToF controller for {key}")
    return pair


def _trace(row: dict, mesh: Any, flight: Any) -> tuple[np.ndarray, ...]:
    """Check all control boundaries and keep the exact fractional collision endpoint."""
    from scale_nav.flight import PHYSICS_HZ, TICKS
    from scale_nav.rollout import first_contact, xz

    trace = [flight.reset(row["poses"][0])]
    collision = False
    seconds = 0.0
    for n, cmd in enumerate(row["commands"], 1):
        segment = np.vstack([trace[-1], flight.step(cmd["issued_action3"])])
        hit = mesh.first_collision(xz(segment))
        if hit is not None:
            if not hit or n != len(row["commands"]):
                raise ValueError("Unexpected early contact in replay")
            segment = segment[: hit + 1]
            segment[-1], fraction = first_contact(mesh, segment[-2], segment[-1])
            seconds += (hit - 1 + fraction) / PHYSICS_HZ
            collision = True
        else:
            seconds += TICKS / PHYSICS_HZ
        trace.extend(segment[1:])
        np.testing.assert_allclose(trace[-1], row["poses"][n], atol=3e-4, rtol=0)
    if (row["termination"] == "collision") != collision:
        raise ValueError("Collision mismatch")
    np.testing.assert_allclose(seconds, row["elapsed_s"], atol=2e-3, rtol=0)
    seconds = row["elapsed_s"]
    path = np.asarray(trace)
    length = np.r_[0, np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1).cumsum()]
    np.testing.assert_allclose(length[-1], row["path_length_m"], atol=2e-3)
    # Sample whole physics ticks. The last frame is the actual terminal pose,
    # even if first contact fell between two ticks or between two video frames.
    ticks, times = _frame_clock(seconds, len(path) - 1, PHYSICS_HZ)
    return path[ticks], times, length[ticks]


def _frame_clock(seconds: float, end: int, hz: int) -> tuple[np.ndarray, np.ndarray]:
    n = int(np.ceil(seconds * FPS))
    # A collision can cut the last tick short. Never round a pre-contact
    # frame onto that partial tick, which would put its clock past impact.
    before = np.minimum(np.rint(np.arange(n) * hz / FPS).astype(int), end - 1)
    return np.r_[before, end], np.r_[before / hz, seconds]


def _rigid_camera(task: dict, poses: np.ndarray, samples: list, floor: float) -> tuple:
    """Attach the initial benchmark camera rigidly to the measured CF21B body.

    Only the replay uses this optical transform. Positions and optical axes
    are both rotated about the vehicle, then converted to Habitat coordinates.
    """
    from scale_nav.geometry import H_TO_CF, benchmark_camera
    from scipy.spatial.transform import Rotation

    initial = poses[0].copy()
    initial[2] += floor
    origin, axes = benchmark_camera(
        initial, task["cam_pitch_deg"], task["cam_forward_m"], task["start_quat_wxyz"]
    )
    xyz = poses[:, :3].copy()
    xyz[:, 2] += floor
    centers = xyz @ H_TO_CF
    angles = np.c_[np.deg2rad(np.asarray(samples)[:, 4:6]), poses[:, 3]]
    body = Rotation.from_euler("xyz", angles)
    delta = H_TO_CF.T @ (body * body[0].inv()).as_matrix() @ H_TO_CF
    return centers + delta @ (origin - centers[0]), delta @ axes


def _render_side(
    folder: Path,
    task: dict,
    row: dict,
    camera: Any,
    mesh: Any,
    flight: Any,
    replay: Any,
    rigid: bool,
) -> dict:
    from awm.habitat_extensions.semantic_goal import evaluate_semantic_goal
    from scale_nav.geometry import benchmark_camera, habitat_poses, to_habitat
    from scale_nav.rollout import score, xz

    initial = habitat_poses(task["start_xyz"], task["start_quat_wxyz"])
    initial[2] -= mesh.floor_y
    np.testing.assert_allclose(initial, row["poses"][0], atol=1e-5)
    poses, times, travel = _trace(row, mesh, flight)
    samples = replay.read([row], [times])[0]
    np.testing.assert_allclose(np.asarray(samples)[:, 8:11], poses[:, :3], atol=4e-4, rtol=0)
    if rigid:
        origins, cameras = _rigid_camera(task, poses, samples, mesh.floor_y)
    outcome = score(task, row, mesh)
    if outcome["success"] != row["metrics"]["success"]:
        raise ValueError("Scored outcome differs from flight log")
    door = task["target_mode"] == "doorway"
    distances = []
    for i, pose in enumerate(poses):
        world = pose.copy()
        world[2] += mesh.floor_y
        optical = (
            (origins[i], cameras[i])
            if rigid
            else benchmark_camera(
                world,
                task["cam_pitch_deg"],
                task["cam_forward_m"],
                task["start_quat_wxyz"] if i == 0 else None,
            )
        )
        frame = camera.rgb(*optical, task["hfov_deg"])
        Image.fromarray(frame).save(
            folder / f"{row['policy']}-{i:04d}.jpg", quality=96, subsampling=0
        )
        if door:
            distance = mesh.distance(mesh.snap(xz(world)), np.array(task["goal_xyz"])[[0, 2]])
        else:
            detail = evaluate_semantic_goal(
                *to_habitat(world), task, fallback_radius_m=1.25, require_facing=False
            )
            distance = detail["robot_footprint_distance_m"]
        distances.append(float(distance))
    metric = "point_distance_m" if door else "robot_footprint_distance_m"
    np.testing.assert_allclose(distances[-1], row["metrics"]["semantic"][metric], atol=1e-3)
    print(folder.name, row["policy"], row["termination"], len(times), "frames", flush=True)
    return dict(
        poses=poses.tolist(),
        time=times.tolist(),
        travel=travel.tolist(),
        distance=distances,
        success=outcome["success"],
        termination=row["termination"],
        source_sha256=row["sha256"],
        instruments=samples,
        actions=row["commands"],
        stop=row["stop_probabilities"],
        timing=row["timing_ms"]["render_policy_execute"],
    )


def render(args: argparse.Namespace) -> None:
    """Load each InteriorGS scene once. Write an independent CPU-ready folder per pair."""
    import shapely as sh
    from awm.habitat_extensions.benchmark import prepare_episode
    from scale_nav.data import load_benchmark, prepare_task, verify_file
    from scale_nav.flight import Flight
    from scale_nav.navmesh import NavMesh
    from scale_nav.render import Camera

    from aer.field.telemetry import Replay

    bench = load_benchmark(args.nav / "refs/ScaleNav")
    refs = {(r["scene_id"], r["episode_id"]): r for r in bench["episodes"]}
    if args.standard:
        tasks = {f"{s}-{e}": r for (s, e), r in refs.items()}
        digest = "benchmark"
    else:
        raw = args.cases.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        tasks = {}
        for case in json.loads(raw):
            key = case["id"]
            if key in tasks:
                raise ValueError(f"Repeated case {key}")
            tasks[key] = dict(
                refs[case["scene"], case["episode"]],
                episode_id=key,
                start_xyz=case["start_xyz"],
                start_quat_wxyz=case["start_quat_wxyz"],
            )
    chosen = sorted((tasks[p["id"]]["scene_id"], p["id"]) for p in _playlist(args.playlist))
    root = args.nav / "data/interior"
    flight = Flight()
    replay = Replay(batch=1)
    for scene, group in groupby(chosen, key=lambda x: x[0]):
        ply = root / "scenes" / (scene + ".gs.ply")
        labels = root / "labels" / (scene + ".json")
        navmesh = root / "navmeshes" / (scene + ".navmesh")
        for name, path in [("gs.ply", ply), ("navmesh", navmesh), ("labels.json", labels)]:
            if path != labels or path.exists():
                verify_file(path, bench["assets"][scene][name])
        mesh = NavMesh(navmesh)
        area = [
            [list(r.coords) for r in (p.exterior, *p.interiors)] for p in sh.get_parts(mesh.area)
        ]
        camera = Camera(ply, size=(args.width, args.width * 9 // 16))
        for _, key in group:
            task = prepare_episode(prepare_task(tasks[key], labels), "habitatgs_ln")
            pair = _pair(args, key, task, digest)
            target = task["target_contract"].get("semantic_target_footprint_world_xz")
            door = target is None
            if door:
                target = [np.array(task["goal_xyz"])[[0, 2]].tolist()]
            folder = args.work / key
            folder.mkdir(parents=True, exist_ok=True)
            meta = folder / "clip.json"
            meta.unlink(missing_ok=True)
            sides = {
                name: _render_side(
                    folder, task, row, camera, mesh, flight, replay, args.camera == "body"
                )
                for name, row in pair.items()
            }
            clip = dict(
                id=key,
                scene=scene,
                speed=1,
                camera=args.camera,
                hover=replay.hover,
                instruction=task["instruction"],
                target=target,
                door=door,
                area=area,
                sides=sides,
                cases_sha256=digest,
            )
            meta.write_text(json.dumps(clip, allow_nan=False, separators=(",", ":")))
        del camera


def _dot(d: ImageDraw.ImageDraw, p: Any, radius: float, color: str, edge: str) -> None:
    x, y = p
    d.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color, outline=edge, width=4)


class _Plan:
    """Two independent paths projected onto the same true-scale navmesh crop."""

    def __init__(self, clip: dict) -> None:
        poses = {name: np.asarray(row["poses"]) for name, row in clip["sides"].items()}
        target = np.asarray(clip["target"]) * [1, -1]
        start = next(iter(poses.values()))[0, :2]
        theta = np.arctan2(*(target.mean(0) - start)[::-1])
        c, s = np.cos(theta), np.sin(theta)
        self.basis = np.array([[c, s], [s, -c]])
        bounds = np.vstack([target, *(p[:, :2] for p in poses.values())]) @ self.basis.T
        center = (bounds.max(0) + bounds.min(0)) / 2
        w, h = np.multiply(MAP, 2)
        scale = min(250, *([w - 136, h - 160] / np.maximum(np.ptp(bounds, axis=0), 1e-6)))

        def project(points: np.ndarray) -> np.ndarray:
            return (points @ self.basis.T - center) * scale + [w / 2, h / 2 - 10]

        self.paths = {k: project(p[:, :2]) for k, p in poses.items()}
        self.bg = Image.new("RGB", (w, h), "#303C4E")
        d = ImageDraw.Draw(self.bg)
        for u in range(-h, w, 24):
            d.line((u, 0, u + h, h), "#394657", 2)
        for polygon in clip["area"]:
            for i, ring in enumerate(polygon):
                pts = project(np.asarray(ring) * [1, -1])
                d.polygon(
                    list(map(tuple, pts)),
                    fill="#303C4E" if i else "#132D38",
                    outline="#78909D",
                    width=3,
                )
        origin = project(start)
        for x in np.arange(origin[0] % scale, w, scale):
            for y in np.arange(origin[1] % scale, h, scale):
                d.ellipse((x - 2, y - 2, x + 2, y + 2), fill="#75909B")
        goal = project(target)
        if clip["door"]:
            _dot(d, goal[0], 20, INK, GOLD)
            _dot(d, goal[0], 7, GOLD, GOLD)
        else:
            d.polygon(list(map(tuple, goal)), fill="#946A33", outline=GOLD, width=5)
        _dot(d, origin, 14, INK, TEXT)
        y = h - 28
        d.line((22, y, 22 + scale, y), TEXT, 4)
        for x in (22, 22 + scale):
            d.line((x, y - 7, x, y + 7), TEXT, 4)
        _text(d, round(scale) + 36, y, "1 m", 28, TEXT, True)
        _text(d, w - 22, y, "仅供复盘", 29, TEXT, True, "rm")

    def draw(self, name: str, index: int, yaw: float, end: bool, color: str) -> Image.Image:
        canvas = self.bg.copy()
        d = ImageDraw.Draw(canvas)
        route = self.paths[name][: index + 1]
        if index:
            for shade, width in ((INK, 16), (color, 9)):
                d.line(list(map(tuple, route)), fill=shade, width=width, joint="curve")
        p = route[-1]
        if end:
            _dot(d, p, 21, INK, color)
            _dot(d, p, 9, color, color)
        else:
            front = np.array([np.cos(yaw), np.sin(yaw)]) @ self.basis.T
            side = np.array([front[1], -front[0]])
            points = [
                p + 31 * front,
                p - 22 * front + 20 * side,
                p - 13 * front,
                p - 22 * front - 20 * side,
            ]
            d.polygon(list(map(tuple, points)), fill=color, outline=INK, width=4)
        return canvas.resize(MAP, Image.Resampling.LANCZOS)


def _frames(folder: Path, clip: dict, title: str, number: int, count: int, policies: dict) -> Any:
    if clip.get("speed") != 1 or clip.get("camera") not in ("body", "stabilized"):
        raise ValueError("Re-render at physical speed to get the instrument data")
    plan = _Plan(clip)
    base = Image.new("RGB", SIZE, INK)
    d = ImageDraw.Draw(base)
    _text(d, 28, 34, f"{number:02d} / {count:02d}", 22, GOLD, True)
    _text(d, 176, 34, title, 32, TEXT, True, width=820)
    view = "机体随动回放   /   策略使用稳定视角" if clip["camera"] == "body" else "稳定视角回放"
    _text(
        d,
        1892,
        34,
        f"Crazyflow   /   CF21B      {view}      1× 原速   ·   48 fps",
        23,
        TEXT,
        True,
        "rm",
    )
    _text(d, 28, 81, clip["instruction"], 24, MUTED, width=1340)
    _text(d, 1892, 81, f"ScaleNav    /    3DGS    /    {clip['scene']}", 19, MUTED, False, "rm")
    _text(d, 28, 1067, "策略 4 Hz     /     状态环 100 Hz     /     动力学 500 Hz", 17, MUTED)
    _text(
        d,
        1892,
        1067,
        "左杆    右转率 ±59.6°/s  ·  推力 ±25% 悬停值        右杆    横滚 / 俯仰 ±30°",
        17,
        MUTED,
        False,
        "rm",
    )
    n = max(len(side["time"]) for side in clip["sides"].values())
    frozen = {}
    for i in range(n):
        frame = base.copy()
        for j, (name, (tag, color)) in enumerate(policies.items()):
            side = clip["sides"][name]
            last = len(side["time"]) - 1
            if i <= last:
                trail = plan.draw(name, i, side["poses"][i][3], i == last, color)
                with Image.open(folder / f"{name}-{i:04d}.jpg") as photo:
                    frozen[name] = panel(photo, trail, side, i, tag, color, clip["hover"])
            frame.paste(frozen[name], (28 + 944 * j, 108))
        yield frame


def _verify_movie(path: Path, expected: int) -> None:
    """Decode once and check every presentation timestamp, including end holds."""
    import av

    with av.open(str(path)) as movie:
        video = movie.streams.video[0]
        if (
            video.codec_context.name != "h264"
            or (video.width, video.height) != SIZE
            or video.average_rate != FPS
        ):
            raise ValueError(f"Unexpected video format in {path}")
        count = 0
        for frame in movie.decode(video):
            if frame.pts is None or frame.pts * frame.time_base * FPS != count:
                raise ValueError(f"Changed video clock at frame {count} in {path}")
            count += 1
        if count != expected or video.duration * video.time_base * FPS != expected:
            raise ValueError(f"Expected {expected} frames at {FPS} fps in {path}, got {count}")
    print(f"{path.name}: verified {count} frames at {FPS} fps ({count / FPS:.3f} s)")


def encode(args: argparse.Namespace) -> None:
    """Play through the longer run, holding the actual final frame of the shorter one."""
    import av

    policies = TINY if args.tiny else POLICIES
    items = _playlist(args.playlist)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    expected = 0
    thumbs, delays = [], []
    with av.open(str(args.output), "w", options={"movflags": "+faststart"}) as out:
        stream = out.add_stream("libx264", rate=FPS)
        stream.width, stream.height = SIZE
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "22", "preset": "medium", "threads": "6"}
        for j, item in enumerate(items, 1):
            folder = args.work / item["id"]
            clip = json.loads((folder / "clip.json").read_bytes())
            if clip["id"] != item["id"] or clip["sides"].keys() != policies.keys():
                raise ValueError(
                    "Mismatched replay folder or policy pair. Check --tiny on both stages."
                )
            for policy, side in clip["sides"].items():
                if args.flights:
                    source = args.flights / f"{item['id']}__{policy}.json"
                    if hashlib.sha256(source.read_bytes()).hexdigest() != side["source_sha256"]:
                        raise ValueError(f"Changed log: {source}")
            n = max(len(side["time"]) for side in clip["sides"].values())
            expected += n - 1 + FPS
            # Preview the start of the first pair at six frames per physical second.
            for k, frame in enumerate(
                _frames(folder, clip, item["title"], j, len(items), policies)
            ):
                if args.gif and j == 1 and k < 8 * FPS and k % (FPS // 6) == 0:
                    small = frame.resize((960, 540), Image.Resampling.LANCZOS)
                    thumbs.append(small.quantize(256, method=Image.Quantize.FASTOCTREE))
                    delays.append((170, 160, 170)[len(delays) % 3])
                hold = FPS if k == n - 1 else 1
                for _ in range(hold):
                    for packet in stream.encode(av.VideoFrame.from_image(frame)):
                        out.mux(packet)
            print(f"{j}/{len(items)}  {item['id']}  {n} frames", flush=True)
        for packet in stream.encode():
            out.mux(packet)
    _verify_movie(args.output, expected)
    if args.gif:
        args.gif.parent.mkdir(parents=True, exist_ok=True)
        thumbs[0].save(
            args.gif,
            save_all=True,
            append_images=thumbs[1:],
            duration=delays,
            optimize=False,
            loop=0,
        )


def main() -> None:
    """Render on the simulator host, then encode from the portable work directory."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("render", "encode"))
    p.add_argument("--playlist", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--nav", type=Path, default=Path("/nav"))
    p.add_argument("--cases", type=Path)
    p.add_argument("--standard", action="store_true")
    p.add_argument(
        "--tiny", action="store_true", help="Use tinyj0 and tinyb0 for render and encode"
    )
    p.add_argument(
        "--flights", type=Path, help="Required for render, optional log check for encode"
    )
    p.add_argument("--camera", choices=("body", "stabilized"), default="body")
    p.add_argument("--width", type=int, choices=(512, 768, 928), default=928)
    p.add_argument("--output", type=Path, help="MP4 destination")
    p.add_argument("--gif", type=Path, help="Optional README preview")
    args = p.parse_args()
    if args.stage == "render":
        if not args.flights or not (args.standard or args.cases):
            p.error("render requires --flights and either --cases or --standard")
        render(args)
    else:
        if not args.output:
            p.error("encode requires --output")
        encode(args)


if __name__ == "__main__":
    main()
