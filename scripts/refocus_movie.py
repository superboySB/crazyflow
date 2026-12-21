"""Render four selected pairs of short0 / gsj0 flights with synchronized physics clocks.

Use render (GPU) then encode (CPU) with InteriorGS and ScaleNav mounted under
/nav. Only extract requires the original flight logs. It rebuilds the compact
command archive in the repo. For timeout cases the old flight is replayed in
full, then footage is trimmed to the new policy's stop. Distances always
measure robot-to-object footprint separation, including the full-run totals.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "assets/detours/cases.json"
CLIPS = ROOT / "assets/refocus_clips/commands.json"
TITLES = {32: "前方的按摩椅", 21: "右前方的储物柜", 28: "卡丁车", 53: "立式空调附近"}
POLICIES = ("short0", "gsj0")
FPS = 24


def extract(a):
    cases = json.loads(CASES.read_bytes())
    digest = hashlib.sha256(CASES.read_bytes()).hexdigest()
    data = {"cases_sha256": digest, "binding": {}, "pairs": {}}
    for i in TITLES:
        case = cases[i]
        pair = {}
        for policy, folder in zip(POLICIES, (a.before, a.after), strict=True):
            row = json.loads((folder / (case["id"] + "__" + policy + ".json")).read_bytes())
            binding = row["binding"]
            if (
                row["episode"] != case["id"]
                or row["policy"] != policy
                or row["cases_sha256"] != digest
                or data["binding"].setdefault(policy, binding) != binding
                or not binding["ok"]
                or binding["seed"] != 0
                or row["mode"] != "state_dynamics"
            ):
                raise ValueError("Inconsistent checkpoint, policy or episode")
            if row["metrics"]["success"] != (policy == "gsj0") or row["termination"] not in {
                "max_steps",
                "model_stop",
            }:
                raise ValueError("Unexpected outcome for the selected clip")
            record = {
                k: row[k] for k in ("instruction", "termination", "seed", "poses", "elapsed_s")
            }
            record["success"] = row["metrics"]["success"]
            record["commands"] = [
                {k: c[k] for k in ("issued_action3", "waypoint", "tof_min_m")}
                for c in row["commands"]
            ]
            pair[policy] = record
        if (
            pair["short0"]["seed"] != pair["gsj0"]["seed"]
            or data["binding"]["short0"]["tof_sha256"] != data["binding"]["gsj0"]["tof_sha256"]
        ):
            raise ValueError("Unpaired trial")
        data["pairs"][case["id"]] = pair
    CLIPS.parent.mkdir(parents=True, exist_ok=True)
    a.archive.parent.mkdir(parents=True, exist_ok=True)
    a.archive.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n")


def render(a):
    import shapely as sh

    from scale_nav.clearance import ClearanceSensor
    from scale_nav.data import load_benchmark
    from scale_nav.flight import Flight
    from scale_nav.geometry import habitat_poses
    from scale_nav.navmesh import NavMesh
    from scale_nav.render import Camera
    from scripts.fly_detours import scenario
    from scripts.render_detours import rgb

    clips = json.loads(a.archive.read_bytes())
    if clips["cases_sha256"] != hashlib.sha256(CASES.read_bytes()).hexdigest():
        raise ValueError("Mismatched case list")
    cases = json.loads(CASES.read_bytes())
    refs = {
        (t["scene_id"], t["episode_id"]): t
        for t in load_benchmark(a.nav / "refs/ScaleNav")["episodes"]
    }
    flight = Flight()
    base = a.nav / "data/interior"
    for i in TITLES:
        c = cases[i]
        pair = clips["pairs"][c["id"]]
        s = c["scene"]
        t = scenario(refs[s, c["episode"]], c)
        mesh = NavMesh(base / "navmeshes" / (s + ".navmesh"))
        cam = Camera(base / "scenes" / (s + ".gs.ply"))
        rig = ClearanceSensor(mesh)
        initial = habitat_poses(t["start_xyz"], t["start_quat_wxyz"])
        initial[2] += t["cam_height_m"] - mesh.floor_y
        area = sh.transform(mesh.area, lambda pts: pts * [1, -1])
        folder = a.work / str(i)
        folder.mkdir(exist_ok=True, parents=True)
        meta = {"area": sh.geometry.mapping(area), "pair": pair}
        for policy, row in pair.items():
            if row["instruction"] != t["instruction"]:
                raise ValueError("Wrong instruction")
            np.testing.assert_allclose(initial, row["poses"][0], atol=1e-5)
            trace = [flight.reset(np.array(row["poses"][0]))]
            for command in row["commands"]:
                trace.extend(flight.step(command["issued_action3"]))
            path = np.array(trace)
            np.testing.assert_allclose(path[::125], row["poses"], atol=2e-4, rtol=0)
            np.testing.assert_allclose((len(path) - 1) / 500, row["elapsed_s"])
            if mesh.first_collision(path[:, :2] * [1, -1]) is not None:
                raise ValueError("Collision in flight replay")
            # Each 0.25 second control spans exactly three video frames at double speed.
            count = 3 * min(len(row["commands"]), len(pair["gsj0"]["commands"])) + 1
            ticks = np.rint(np.arange(count) * 1000 / FPS).astype(int)
            row["video_poses"] = path[ticks].tolist()
            for j, p in enumerate(path[ticks]):
                world = p.copy()
                world[2] += mesh.floor_y
                if j % 3 == 0 and j // 3 < len(row["commands"]):
                    np.testing.assert_allclose(
                        rig.sense(world).min((1, 2)),
                        row["commands"][j // 3]["tof_min_m"],
                        atol=3e-4,
                    )
                Image.fromarray(rgb(cam, t, world, j == 0)).save(
                    folder / f"{policy}-{j:03d}.jpg", quality=96
                )
            print(i, policy, count, "frames", flush=True)
        (folder / "meta.json").write_text(json.dumps(meta, allow_nan=False))
        del cam


def frames(a, i, number, task):
    import shapely as sh
    from awm.habitat_extensions.semantic_goal import evaluate_semantic_goal, navigation_success

    from scale_nav.geometry import heading, to_habitat
    from scripts.detour_movie import ASSEMBLY, BG, FAINT, GOLD, GOOD, HOT, PANEL, WHITE, disk, label

    def metric(pose):
        position, yaw = to_habitat(np.asarray(pose))
        return evaluate_semantic_goal(
            position,
            yaw,
            task,
            fallback_radius_m=1.25,
            fallback_distance_m=None,
            require_facing=False,
        )

    folder = a.work / str(i)
    meta = json.loads((folder / "meta.json").read_bytes())
    pair = meta["pair"]
    expected = json.loads(a.archive.read_bytes())["pairs"][json.loads(CASES.read_bytes())[i]["id"]]
    if {
        name: {k: v for k, v in row.items() if k != "video_poses"} for name, row in pair.items()
    } != expected:
        raise ValueError("Stale render, regenerate the frames")
    colors = (HOT, GOOD)
    styles = ("前版  ·  短程 JEPA", "新版  ·  JEPA 航点重定位")
    poses = [np.array(pair[k]["video_poses"]) for k in POLICIES]
    target = np.array(task["target_contract"]["semantic_target_footprint_world_xz"]) * [1, -1]
    centers = []
    for key in POLICIES:
        row = pair[key]
        end = metric(row["poses"][-1])
        success = navigation_success(
            end, stopped_via_model=row["termination"] == "model_stop", require_model_stop=True
        )
        if success != row["success"] or end["target_footprint_max_distance_m"] != 1.25:
            raise ValueError("Semantic endpoint mismatch")
        row["final_distance"] = end["robot_footprint_distance_m"]
        centers.append(
            np.array(
                [
                    np.array(p[:2]) + heading(p[3]) @ cmd["waypoint"]
                    for p, cmd in zip(row["poses"][:-1], row["commands"], strict=True)
                ]
            )[: (len(row["video_poses"]) + 2) // 3]
        )

    # Orthographic view. Rotate start→object to the right and reserve the same
    # metric scale on both axes, including all displayed logged waypoints.
    delta = target.mean(0) - poses[0][0, :2]
    v = delta / np.linalg.norm(delta)
    basis = np.array([v, [v[1], -v[0]]])
    uv = np.vstack([target, *[p[:, :2] for p in poses], *centers]) @ basis.T
    scale = np.min(np.array([1380, 362]) / np.maximum(np.ptp(uv, axis=0), 1e-6))
    middle = (uv.max(0) + uv.min(0)) / 2

    def px(pts):
        return (np.asarray(pts) @ basis.T - middle) * scale + [732, 210]

    area = sh.transform(sh.geometry.shape(meta["area"]), px)
    background = Image.new("RGB", (1464, 420), "#452F35")
    g = ImageDraw.Draw(background)
    for polygon in sh.get_parts(area):
        g.polygon(list(polygon.exterior.coords), fill="#163746", outline="#AF8178", width=3)
        for hole in polygon.interiors:
            g.polygon(list(hole.coords), fill="#452F35", outline="#AF8178", width=3)
    g.polygon(list(map(tuple, px(target))), fill="#745536", outline=GOLD, width=5)
    paths = [px(p[:, :2]) for p in poses]

    g.line((26, 390, 26 + scale, 390), fill=WHITE, width=4)
    label(g, (26, 358), "1 m", 25, WHITE, True)
    disk(g, paths[0][0], 10, BG, WHITE, 3)
    canvas = Image.new("RGB", ASSEMBLY, BG)
    d = ImageDraw.Draw(canvas)
    label(d, (24, 33), f"{number:02d} / {len(TITLES):02d}", 21, GOLD, True)
    label(d, (122, 32), f"短程绕障   /   飞向{TITLES[i]}", 30, WHITE, True)
    label(d, (24, 68), pair["gsj0"]["instruction"], 16, FAINT)
    label(d, (1256, 32), "Crazyflow  /  3DGS", 22, WHITE, True, "rm")
    label(d, (1256, 65), "500 Hz 动力学回放    ·    2 倍速", 17, FAINT, False, "rm")
    for j, x in enumerate([24, 648]):
        d.rectangle((x, 88, x + 607, 135), fill=PANEL)
        d.rectangle((x, 88, x + 4, 135), fill=colors[j])
        label(d, (x + 19, 111), styles[j], 21, colors[j], True)

    d.rectangle((772, 494, 1255, 703), fill=PANEL)
    label(d, (792, 519), "最终结果", 20, WHITE, True)
    label(d, (1238, 520), "距目标 ≤ 1.25 m 并主动停机", 17, FAINT, False, "rm")
    for j, key in enumerate(POLICIES):
        result = pair[key]
        state = (
            "成功抵达"
            if result["success"]
            else ("提前误停" if result["termination"] == "model_stop" else "绕行受阻，超时")
        )
        y = 559 + j * 34
        label(d, (792, y), ("前版  " if j == 0 else "新版  ") + state, 18, colors[j], True)
        label(d, (1110, y), f"{result['elapsed_s']:.2f} s", 18, WHITE, True, "rm")
        label(d, (1238, y), f"{result['final_distance']:.2f} m", 18, WHITE, True, "rm")
    caption = (
        "前版停机后定格，右侧继续飞行"
        if pair["short0"]["termination"] == "model_stop"
        else "前版回放截至新版停机，结果按全程统计"
    )
    label(d, (792, 628), caption, 16, FAINT)
    d.line((792, 650, 1236, 650), fill="#395269")
    disk(d, (801, 676), 6, WHITE)
    label(d, (816, 676), "位置", 16)
    disk(d, (897, 676), 7, PANEL, WHITE, 2)
    label(d, (913, 676), "航点", 16)
    d.rectangle((987, 670, 1001, 682), "#745536", GOLD, 2)
    label(d, (1011, 676), "目标", 16)
    d.rectangle((1087, 670, 1101, 682), "#452F35", "#AF8178", 2)
    label(d, (1112, 676), "不可飞行区域", 16)
    for k in range(len(poses[1])):
        frame = canvas.copy()
        d = ImageDraw.Draw(frame)
        plan = background.copy()
        g = ImageDraw.Draw(plan)
        for j, key in enumerate(POLICIES):
            index = min(k, len(poses[j]) - 1)
            x = [24, 648][j]
            timestamp = round(index * 1000 / FPS) / 500
            stopped = timestamp >= pair[key]["elapsed_s"]
            caption = "已停机" if stopped else "飞行中"
            distance = metric(poses[j][index])["robot_footprint_distance_m"]
            label(
                d,
                (x + 592, 111),
                f"{caption}   {timestamp:.2f} s     距目标 {distance:.2f} m",
                17,
                WHITE,
                False,
                "rm",
            )
            with Image.open(folder / f"{key}-{index:03d}.jpg") as fpv:
                frame.paste(fpv.resize((608, 342), Image.Resampling.LANCZOS), (x, 136))
            route = list(map(tuple, paths[j][: index + 1]))
            if index > 0:
                g.line(route, fill=colors[j], width=12 if j == 0 else 8, joint="curve")
            if not stopped:
                point = px(centers[j][index // 3])
                n = max(1, round(np.linalg.norm(point - route[-1]) / 24))
                for u in range(n):
                    g.line(
                        [
                            tuple(route[-1] + (point - route[-1]) * progress / n)
                            for progress in (u, u + 0.45)
                        ],
                        fill=colors[j],
                        width=3,
                    )
                disk(g, point, 14, None, colors[j], 4)
            disk(g, route[-1], 16 if j == 0 else 13, colors[j], BG, 4)
        frame.paste(plan.resize((732, 210), Image.Resampling.LANCZOS), (24, 494))
        yield frame, (10 if k == 0 else 32 if k == len(poses[1]) - 1 else 1)


def encode(a):
    import av

    from scale_nav.data import load_benchmark, prepare_task
    from scripts import detour_movie

    detour_movie.FONTS = a.fonts
    cases = json.loads(CASES.read_bytes())
    refs = {
        (t["scene_id"], t["episode_id"]): t
        for t in load_benchmark(a.nav / "refs/ScaleNav")["episodes"]
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(a.output), "w", options={"movflags": "+faststart"}) as container:
        stream = container.add_stream("libx264", rate=FPS)
        stream.width, stream.height = detour_movie.ASSEMBLY
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "18", "threads": "4", "preset": "fast"}
        for number, i in enumerate(TITLES, 1):
            c = cases[i]
            task = prepare_task(
                refs[c["scene"], c["episode"]],
                a.nav / "data/interior/labels" / (c["scene"] + ".json"),
            )
            for k, (frame, repeat) in enumerate(frames(a, i, number, task)):
                for _ in range(repeat):
                    image = av.VideoFrame.from_ndarray(np.asarray(frame), format="rgb24")
                    for packet in stream.encode(image):
                        container.mux(packet)
            print(i, k + 1, "video samples", flush=True)
        for packet in stream.encode():
            container.mux(packet)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["extract", "render", "encode"])
    p.add_argument("--archive", type=Path, help="Input commands or extraction destination")
    p.add_argument("--before", type=Path, default=ROOT / "runs/detours/short02")
    p.add_argument("--after", type=Path, default=ROOT / "runs/detours/rfEvent")
    p.add_argument("--nav", type=Path, default=Path("/nav"))
    p.add_argument("--work", type=Path, default=Path("/nav/runs/refocus/movie"))
    p.add_argument("--fonts", type=Path, default=Path("/usr/share/fonts/opentype/noto"))
    p.add_argument("--output", type=Path, default=Path("/nav/runs/refocus/refocus.mp4"))
    args = p.parse_args()
    if args.archive is None:
        args.archive = Path("/nav/runs/refocus/commands.json") if args.stage == "extract" else CLIPS
    if args.stage == "extract":
        extract(args)
    elif args.stage == "render":
        render(args)
    else:
        encode(args)
