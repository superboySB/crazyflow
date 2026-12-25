"""Replay paired ScaleNav logs using Crazyflow 39ca5980cbe8a19fe6b389bbcc1dbff0d5911886.

Run 'render' with scale_nav and ScaleNav/src on PYTHONPATH. Run 'encode' on CPU
with Pillow and PyAV. Pass --tiny to both stages for tinyj0 versus tinyb0.
The map and official distance metric are for replay only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from functools import cache
from itertools import groupby
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FPS = 24
SIZE = (1536, 864)
VIEW = (736, 414)
MAP = (520, 246)
INK, CARD, TEXT, MUTED = "#09121C", "#142330", "#F4F8F9", "#AEC1CF"
GOLD = "#FFD27F"
POLICIES = {"jepa0": ("JEPA", "#54E2CA"), "bc0": ("BC", "#FF9A77")}
TINY = {"tinyj0": ("Tiny · JEPA", "#54E2CA"), "tinyb0": ("Tiny · BC", "#FF9A77")}
END = {"model_stop": "Off-target stop", "collision": "Collision", "max_steps": "Time limit"}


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


def _trace(row: dict, mesh: Any, flight: Any, speed: int) -> tuple[np.ndarray, ...]:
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
    path = np.asarray(trace)
    length = np.r_[0, np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1).cumsum()]
    np.testing.assert_allclose(length[-1], row["path_length_m"], atol=2e-3)
    # Sample whole physics ticks. The last frame is the actual terminal pose,
    # even if first contact fell between two ticks or between two video frames.
    n = int(np.ceil(seconds * FPS / speed))
    ticks = np.r_[np.rint(np.arange(n) * speed * PHYSICS_HZ / FPS).astype(int), len(path) - 1]
    times = ticks / PHYSICS_HZ
    times[-1] = seconds
    return path[ticks], times, length[ticks]


def _render_side(
    folder: Path, task: dict, row: dict, camera: Any, mesh: Any, flight: Any, speed: int
) -> dict:
    from awm.habitat_extensions.semantic_goal import evaluate_semantic_goal
    from scale_nav.geometry import benchmark_camera, habitat_poses, to_habitat
    from scale_nav.rollout import score, xz

    initial = habitat_poses(task["start_xyz"], task["start_quat_wxyz"])
    initial[2] -= mesh.floor_y
    np.testing.assert_allclose(initial, row["poses"][0], atol=1e-5)
    poses, times, travel = _trace(row, mesh, flight, speed)
    outcome = score(task, row, mesh)
    if outcome["success"] != row["metrics"]["success"]:
        raise ValueError("Scored outcome differs from flight log")
    door = task["target_mode"] == "doorway"
    distances = []
    for i, pose in enumerate(poses):
        world = pose.copy()
        world[2] += mesh.floor_y
        optical = benchmark_camera(
            world,
            task["cam_pitch_deg"],
            task["cam_forward_m"],
            task["start_quat_wxyz"] if i == 0 else None,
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
    )


def render(args: argparse.Namespace) -> None:
    """Load each InteriorGS scene once. Write an independent CPU-ready folder per pair."""
    import shapely as sh
    from awm.habitat_extensions.benchmark import prepare_episode
    from scale_nav.data import load_benchmark, prepare_task, verify_file
    from scale_nav.flight import Flight
    from scale_nav.navmesh import NavMesh
    from scale_nav.render import Camera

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
                name: _render_side(folder, task, row, camera, mesh, flight, args.speed)
                for name, row in pair.items()
            }
            clip = dict(
                id=key,
                scene=scene,
                speed=args.speed,
                instruction=task["instruction"],
                target=target,
                door=door,
                area=area,
                sides=sides,
                cases_sha256=digest,
            )
            meta.write_text(json.dumps(clip, allow_nan=False, separators=(",", ":")))
        del camera


@cache
def _font(size: int, bold: bool) -> ImageFont.FreeTypeFont:
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(name, size)
    except OSError:
        from matplotlib import get_data_path

        return ImageFont.truetype(str(Path(get_data_path()) / "fonts/ttf" / name), size)


def _text(
    d: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    size: int,
    color: str = TEXT,
    bold: bool = False,
    anchor: str = "lm",
    width: int = 1536,
) -> None:
    while size > 12 and _font(size, bold).getlength(text) > width:
        size -= 1
    d.text((x, y), text, fill=color, font=_font(size, bold), anchor=anchor)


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
        _text(d, w - 22, y, "Map for replay only", 28, TEXT, True, "rm")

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
    plan = _Plan(clip)
    base = Image.new("RGB", SIZE, INK)
    d = ImageDraw.Draw(base)
    _text(d, 24, 38, f"{number:02d} / {count:02d}", 22, MUTED, True, width=110)
    _text(d, 150, 36, title, 34, TEXT, True, width=925)
    _text(d, 1512, 36, "ScaleNav   /   Crazyflow   +   3DGS", 21, TEXT, True, "rm")
    _text(d, 24, 82, clip["instruction"], 23, MUTED, width=1155)
    _text(d, 1512, 82, f"{clip['scene']}    ·    {clip['speed']}× replay", 19, MUTED, False, "rm")
    for j, (name, (label, color)) in enumerate(policies.items()):
        x = 24 + 752 * j
        d.rectangle((x, 110, x + 735, 165), CARD)
        d.rectangle((x, 110, x + 5, 165), color)
        _text(d, x + 20, 138, label, 26, color, True)
        d.rectangle((x + 520, 594, x + 735, 839), CARD)
        _text(d, x + 541, 620, "FLOWN", 16, MUTED, True)
        _text(d, x + 541, 706, "TO TARGET", 16, GOLD, True)
        d.line((x + 541, 772, x + 714, 772), "#354954", 2)
        tag = "Door geodesic" if clip["door"] else "Footprint gap"
        _text(d, x + 541, 795, tag, 17, MUTED)
        _text(d, x + 541, 821, "Stop " + ("<" if clip["door"] else "≤") + " 1.25 m", 17, TEXT, True)
    n = max(len(side["time"]) for side in clip["sides"].values())
    for i in range(n):
        frame = base.copy()
        d = ImageDraw.Draw(frame)
        for j, (name, (_, color)) in enumerate(policies.items()):
            side = clip["sides"][name]
            x = 24 + 752 * j
            last = len(side["time"]) - 1
            k = min(i, last)
            with Image.open(folder / f"{name}-{k:04d}.jpg") as photo:
                frame.paste(photo.resize(VIEW, Image.Resampling.LANCZOS), (x, 166))
            end = k == last
            status, shade = "Flying", MUTED
            if end:
                status, shade = (
                    ("Success", "#82EDB3")
                    if side["success"]
                    else (END[side["termination"]], "#FF9B89")
                )
            _text(d, x + 536, 138, status, 21, shade, True, "rm")
            d.line((x + 560, 124, x + 560, 152), "#435365", 2)
            _text(d, x + 712, 138, f"{side['time'][k]:.2f} s", 22, TEXT, True, "rm")
            if k:
                d.rectangle((x, 580, x + round(735 * k / (n - 1)), 583), color)
            frame.paste(plan.draw(name, k, side["poses"][k][3], end, color), (x, 594))
            for key, y, tint in (("travel", 657, TEXT), ("distance", 743, GOLD)):
                _text(d, x + 540, y, f"{side[key][k]:.2f} m", 30, tint, True, width=185)
        yield frame


def encode(args: argparse.Namespace) -> None:
    """Play through the longer run, holding the actual final frame of the shorter one."""
    import av

    policies = TINY if args.tiny else POLICIES
    items = _playlist(args.playlist)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    thumbs, delays = [], []
    with av.open(str(args.output), "w", options={"movflags": "+faststart"}) as out:
        stream = out.add_stream("libx264", rate=FPS)
        stream.width, stream.height = SIZE
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "17", "preset": "fast", "threads": "4"}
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
            samples = set(np.linspace(n - 1, 0, min(n, args.gif_frames)).round().astype(int))
            for k, frame in enumerate(
                _frames(folder, clip, item["title"], j, len(items), policies)
            ):
                if args.gif and k in samples:
                    small = frame.resize((864, 486), Image.Resampling.LANCZOS)
                    thumbs.append(small.quantize(256, method=Image.Quantize.FASTOCTREE))
                    delays.append(850 if k == n - 1 else 400 if not k else 180)
                hold = FPS if k == n - 1 else FPS // 3 if k == 0 else 1
                for _ in range(hold):
                    for packet in stream.encode(av.VideoFrame.from_image(frame)):
                        out.mux(packet)
            print(f"{j}/{len(items)}  {item['id']}  {n} frames", flush=True)
        for packet in stream.encode():
            out.mux(packet)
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
    p.add_argument("--speed", type=int, choices=(1, 2), default=2)
    p.add_argument("--width", type=int, choices=(512, 768), default=768)
    p.add_argument("--output", type=Path, help="MP4 destination")
    p.add_argument("--gif", type=Path, help="Optional README preview")
    p.add_argument(
        "--gif-frames", type=int, default=10, help="Maximum GIF samples per pair (default 10)"
    )
    args = p.parse_args()
    if args.gif_frames < 1:
        p.error("--gif-frames must be positive")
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
