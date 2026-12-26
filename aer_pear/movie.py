"""Render and encode paired PEAR and BC logs at 1x physical speed.

Pass --pear, --bc, --ids and --work to both stages. Render in the simulation
container and encode in the training container with --output and optional --gif.
The navmesh, semantic goal and body camera are for analysis only.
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

from aer_pear.hud import END, GOLD, INK, MUTED, TEXT, panel
from aer_pear.hud import label as _text

FPS = 48
SIZE = (1920, 1080)
MAP = (326, 222)


def _record(path: Path, task: dict, tasks_hash: str) -> dict:
    """Match one complete task and align each discrete choice to executed control ticks."""
    raw = path.read_bytes()
    record = json.loads(raw)
    row = record["flight"]
    turns = row.get("turns", record.get("turns"))
    n = len(row["commands"])
    if (
        record["tasks_sha256"] != tasks_hash
        or record["id"] != task["id"]
        or row["case_id"] != task["id"]
        or row["scene"] != task["scene_id"]
        or row["termination"] not in END
        or len(row["poses"]) != n + 1
        or not turns
        or turns[0]["start"] != 0
    ):
        raise ValueError(f"Unmatched or incomplete flight: {path}")
    for i, turn in enumerate(turns):
        end = turns[i + 1]["start"] if i + 1 < len(turns) else n
        start, code = turn["start"], turn["code"]
        stop = i == len(turns) - 1 and row["termination"] == "model_stop"
        if (
            type(code) is not int
            or not 0 <= code <= 9
            or type(start) is not int
            or (code == 0) != stop
            or (start != end if stop else not start < end)
        ):
            raise ValueError(f"Invalid turn {i} in {path}")
        p, ms = turn.get("stop_prob"), turn.get("latency_ms")
        if p is not None and not 0 <= p <= 1:
            raise ValueError("Bad STOP probability")
        if ms is not None and not 0 <= ms < np.inf:
            raise ValueError("Bad policy latency")
    return dict(
        row,
        turns=turns,
        model=record["model"],
        sha256=hashlib.sha256(raw).hexdigest(),
        initial_sha256=record["initial_sha256"],
        stop_bias=record["config"].get("stop_bias", 0),
        stop_cm=record["config"].get("stop_cm", 0),
    )


def _rigid_camera(task: dict, poses: np.ndarray, samples: list, floor: float) -> tuple:
    """Attach the initial benchmark camera rigidly to the measured CF21B body.

    Only the replay uses this optical transform. Positions and optical axes
    are both rotated about the vehicle, then converted to Habitat coordinates.
    """
    from scipy.spatial.transform import Rotation

    from scale_nav.geometry import H_TO_CF, benchmark_camera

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
    sensor: Any,
    replay: Any,
    rigid: bool,
) -> dict:
    from awm.habitat_extensions.semantic_goal import evaluate_semantic_goal

    from aer_pear.control import ranges
    from scale_nav.geometry import benchmark_camera, habitat_poses, to_habitat
    from scale_nav.rollout import score, xz

    initial = habitat_poses(task["start_xyz"], task["start_quat_wxyz"])
    initial[2] -= mesh.floor_y
    np.testing.assert_allclose(initial, row["poses"][0], atol=1e-5)
    np.testing.assert_allclose(mesh.floor_y, row["floor_y_m"], atol=1e-5)
    poses, times, travel, samples = replay.trace(row, mesh, FPS)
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
    # The 4 Hz guard sees raw clearance at the pre-command pose.
    clearance = [ranges(sensor.sense(p)).tolist() for p in row["poses"]]
    return {
        "poses": poses.tolist(),
        "time": times.tolist(),
        "travel": travel.tolist(),
        "distance": distances,
        "success": outcome["success"],
        "termination": row["termination"],
        "source_sha256": row["sha256"],
        "instruments": samples,
        "actions": row["commands"],
        "model": row["model"],
        "stop_bias": row["stop_bias"],
        "stop_cm": row["stop_cm"],
        "turns": row["turns"],
        "clearance": clearance,
    }


def render(args: argparse.Namespace) -> None:
    """Render the selected tasks grouped by scene to reuse GPU-resident splats."""
    import shapely as sh

    from aer_pear.assets import PLYS
    from aer_pear.env import World
    from aer_pear.telemetry import Replay
    from scale_nav.data import verify_file
    from scale_nav.render import Camera

    raw = args.tasks.read_bytes()
    tasks_hash = hashlib.sha256(raw).hexdigest()
    tasks = {v["id"]: v for v in json.loads(raw)}
    world = World(args.nav)
    replay = Replay(world.flight)
    ordered = sorted((tasks[k]["scene_id"], k) for k in args.ids)
    for scene, group in groupby(ordered, key=lambda x: x[0]):
        mesh, sensor = world.geometry(scene)
        area = [
            [list(r.coords) for r in (p.exterior, *p.interiors)] for p in sh.get_parts(mesh.area)
        ]
        ply = args.nav / "data/interior/scenes" / (scene + ".gs.ply")
        if scene in world.assets:
            verify_file(ply, world.assets[scene]["gs.ply"])
        else:
            verify_file(ply, {"sha256": PLYS[scene]})
        camera = Camera(ply, size=(args.width, args.width * 9 // 16))
        for _, key in group:
            row = tasks[key]
            task = world.task(row)
            pair = {
                name: _record(path / f"{key}.json", row, tasks_hash)
                for name, path in (("pear", args.pear), ("bc", args.bc))
            }
            if (
                pair["pear"]["poses"][0] != pair["bc"]["poses"][0]
                or pair["pear"]["initial_sha256"] != pair["bc"]["initial_sha256"]
            ):
                raise ValueError(f"Unpaired starts: {key}")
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
                    folder,
                    task,
                    dict(log, policy=name),
                    camera,
                    mesh,
                    sensor,
                    replay,
                    args.camera == "body",
                )
                for name, log in pair.items()
            }
            clip = {
                "id": key,
                "scene": scene,
                "title": (row.get("target_label") or row["target_mode"]).replace("_", " "),
                "speed": 1,
                "camera": args.camera,
                "hover": replay.hover,
                "instruction": task["instruction"],
                "target": target,
                "door": door,
                "area": area,
                "sides": sides,
            }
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
    _text(d, 28, 1067, "飞控指令 4 Hz     /     状态环 100 Hz     /     动力学 500 Hz", 17, MUTED)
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
                    bias = side["stop_bias"]
                    display = f"{tag} · STOP{bias:+g}" if bias else tag
                    if side.get("stop_cm"):
                        display = f"{tag} · ≤{side['stop_cm']}cm"
                    frozen[name] = panel(photo, trail, side, i, display, color, clip["hover"])
            frame.paste(frozen[name], (28 + 944 * j, 108))
        yield frame


def _verify_movie(path: Path, expected: int) -> None:
    """Decode once and check every presentation timestamp, including end holds."""
    import av

    with av.open(str(path)) as movie:
        video = movie.streams.video[0]
        if (
            video.codec_context.name != "h264"
            or (video.codec_context.width, video.codec_context.height) != SIZE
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

    policies = {"pear": (args.pear_label, "#54E2CA"), "bc": (args.bc_label, "#FF9A77")}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    expected = 0
    thumbs, delays = [], []
    with av.open(str(args.output), "w", options={"movflags": "+faststart"}) as out:
        stream = out.add_stream("libx264", rate=FPS)
        codec = stream.codec_context
        codec.width, codec.height = SIZE
        codec.pix_fmt = "yuv420p"
        codec.options = {"crf": "22", "preset": "medium", "threads": "6"}
        for j, key in enumerate(args.ids, 1):
            folder = args.work / key
            clip = json.loads((folder / "clip.json").read_bytes())
            if clip["id"] != key or clip["sides"].keys() != policies.keys():
                raise ValueError("Mismatched task or policy pair")
            for policy, side in clip["sides"].items():
                source = getattr(args, policy) / f"{key}.json"
                if hashlib.sha256(source.read_bytes()).hexdigest() != side["source_sha256"]:
                    raise ValueError(f"Changed log: {source}")
            n = max(len(side["time"]) for side in clip["sides"].values())
            expected += n - 1 + FPS
            # Preview the start of the first pair at six frames per physical second.
            for k, frame in enumerate(
                _frames(folder, clip, clip["title"], j, len(args.ids), policies)
            ):
                if args.gif and j == 1 and k < 8 * FPS and k % (FPS // 6) == 0:
                    small = frame.resize((960, 540), Image.Resampling.LANCZOS)
                    thumbs.append(small.quantize(256, method=Image.Quantize.FASTOCTREE))
                    delays.append((170, 160, 170)[len(delays) % 3])
                hold = FPS if k == n - 1 else 1
                for _ in range(hold):
                    for packet in stream.encode(av.VideoFrame.from_image(frame)):
                        out.mux(packet)
            print(f"{j}/{len(args.ids)}  {key}  {n} frames", flush=True)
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
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("render", "encode"))
    p.add_argument("--pear", type=Path, required=True, help="Left policy run directory")
    p.add_argument("--bc", type=Path, required=True, help="Right policy run directory")
    p.add_argument("--ids", nargs="+", required=True, help="Task IDs in movie order")
    p.add_argument(
        "--work", type=Path, required=True, help="Intermediate frames on the data volume"
    )
    p.add_argument("--nav", type=Path, default=Path("/nav"))
    p.add_argument("--tasks", type=Path, default=Path("/nav/runs/tasks.json"))
    p.add_argument("--camera", choices=("body", "stabilized"), default="body")
    p.add_argument("--width", type=int, choices=(512, 768, 928), default=928)
    p.add_argument("--pear-label", default="PEAR")
    p.add_argument("--bc-label", default="BC")
    p.add_argument("--output", type=Path, help="H.264 MP4 destination")
    p.add_argument("--gif", type=Path, help="Optional first-pair preview, up to 8 s")
    args = p.parse_args()
    if len(set(args.ids)) != len(args.ids) or any(
        Path(k).name != k or k in {"", ".", ".."} for k in args.ids
    ):
        p.error("Expected distinct task IDs without directory components")
    if args.pear.resolve() == args.bc.resolve():
        p.error("Use two distinct run directories")
    if args.stage == "render":
        render(args)
    else:
        if not args.output:
            p.error("encode requires --output")
        encode(args)


if __name__ == "__main__":
    main()
