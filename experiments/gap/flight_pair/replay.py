"""Fly one fixed 16-scene batch twice and audit the first native narrow-camera example."""

import argparse
import csv
from pathlib import Path

import jax
import numpy as np

from experiments.gap.fov_bptt.controller import Controller, replay
from experiments.gap.fov_native.native import FOV87, Stream, sensor
from experiments.gap.run import scene
from zuanfeng import camera, deploy, physics, task

ARCHIVE = Path(__file__).resolve().parent.parent / "fov_native/d455"
CHECKPOINT = Path(__file__).resolve().parent.parent / "fov_bptt/pilot/1801-bptt.npz"
KEY, BATCH = 935713, 16


def fly(s: task.Scene, name: str) -> tuple[dict, dict]:
    """Use independent closed loops. Only stream 0 retains images, after each action."""
    streams = [Stream("raw", FOV87, None, reference=True, capture=i == 0) for i in range(BATCH)]
    if name == "bptt":
        actor = deploy._load(CHECKPOINT)
        assert deploy.control_name(actor) == "attitude80"
        for stream in streams:
            stream.net.actor = actor
    ticks = camera.fly(streams, s)["ticks"]
    scores = {k: np.asarray(v) for k, v in task.assess(ticks, s).items()}
    assert scores["valid"].all()
    overlap, margin = map(np.asarray, task.geometry(ticks.reshape(-1, BATCH, 17), s.roll, s.half))
    scores["first_overlap"] = np.where(overlap.any(0), overlap.argmax(0) + 1, -1)

    rgb, q, angles, actions = map(np.stack, zip(*streams[0].frames, strict=True))
    trace = np.stack([a.rows for a in streams])
    example = dict(
        rgb=rgb,
        roi=np.stack([sensor(image, FOV87) for image in rgb]),
        q=q,
        angles=angles,
        actions=actions,
        trace=trace[0],
        time_s=np.arange(task.N) * physics.DT,
        tilt=np.asarray(s.roll[0]),
        initial=np.asarray(s.initial[0]),
        first_overlap=scores["first_overlap"][0],
        success=scores["success"][0],
        margin=scores["margin"][0],
    )
    with np.load(ARCHIVE / "initial87.npz") as ref:
        # All paired scenarios have identical initial states and first observations.
        np.testing.assert_array_equal(ref["keys"][:BATCH], np.full(BATCH, KEY))
        for key, values in (
            ("initial", s.initial),
            ("roll", s.roll),
            ("first_87", [a.first for a in streams]),
            ("q0_87", np.stack([a.q0 for a in streams])),
        ):
            np.testing.assert_array_equal(ref[key][:BATCH], values, err_msg=key)
        if name == "raw":
            (idx,) = np.flatnonzero(ref["modes"] == "raw")
            for key, values in dict(scores, trace=trace).items():
                np.testing.assert_array_equal(ref[key][idx, :BATCH], values, err_msg=key)
    if name == "raw":
        with np.load(ARCHIVE / "example.npz") as ref:
            assert (ref["key"], ref["index"], ref["width"], ref["mode"]) == (KEY, 0, FOV87, name)
            for key, values in example.items():
                np.testing.assert_array_equal(ref[key], values, err_msg=key)
    else:
        # Independently drive the public inference API from only the recorded ROI.
        commands = replay(Controller(CHECKPOINT), example["roi"], angles)
        np.testing.assert_array_equal(commands, actions)
    example["overlap"] = overlap[:, 0].reshape(task.N, physics.TICKS)
    example["clearance"] = margin[:, 0].reshape(task.N, physics.TICKS)
    return example, scores


def frame_rows(name: str, p: dict) -> list[dict]:
    """Count excluded blue pixels relative to the full render at this policy's own pose."""
    rows = []
    for i, t in enumerate(p["time_s"]):
        edge, peak = p["trace"][i]
        full, roi = (np.count_nonzero(p[k][i, ..., 2] > 25.5) for k in ("rgb", "roi"))
        roll, pitch = np.rad2deg(p["angles"][i])
        u = p["actions"][i]
        mask = p["overlap"][i]
        rows.append(
            dict(
                policy=name,
                frame=i,
                time_s=f"{t:.2f}",
                roll_deg=roll,
                pitch_deg=pitch,
                cmd_roll_rad=u[0],
                cmd_pitch_rad=u[1],
                cmd_yaw_rate_rad_s=u[2],
                thrust_fraction=u[3],
                full_blue_pixels=full,
                roi_blue_pixels=roi,
                outside_pct=f"{100 * (full - roi) / full:.4f}" if full else "",
                edge=int(edge > 25.5),
                dark=int(peak <= 7.65),
                before_overlap_with_delay=int(physics.TICKS * i + 4 < p["first_overlap"]),
                overlap_ticks=int(mask.sum()),
                interval_margin_mm=f"{float(p['clearance'][i, mask].min()) * 1000:.6f}"
                if mask.any()
                else "",
            )
        )
    if name == "raw":
        with (ARCHIVE / "frames.csv").open() as src:
            for old, new in zip(csv.DictReader(src), rows, strict=True):
                for k, v in old.items():
                    assert str(new[k]) == v, (k, v, new[k])
    return rows


def write_csv(file: Path, rows: list[dict]) -> None:
    """Write a deterministic CSV for comparison with the archived report."""
    with file.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    """Recreate the archived scene and render both policies under the same disturbances."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    assert jax.default_backend() == "cpu"
    s = scene(jax.random.key(KEY), BATCH, False)
    episodes, frames, examples = [], [], {}
    for name in ("raw", "bptt"):
        p, scores = fly(s, name)
        frames.extend(frame_rows(name, p))
        examples[name] = p
        for i in range(BATCH):
            episodes.append(
                dict(
                    key=KEY,
                    index=i,
                    policy=name,
                    gate_roll_deg=np.degrees(s.roll[i]),
                    success=int(scores["success"][i]),
                    collision=int(scores["collision"][i]),
                    grounded=int(scores["grounded"][i]),
                    passed=int(scores["passed"][i]),
                    margin_mm=f"{float(scores['margin'][i]) * 1000:.6f}",
                    first_overlap=scores["first_overlap"][i],
                    event_tick=scores["event_tick"][i],
                )
            )
        print(
            name,
            "success",
            int(scores["success"].sum()),
            "/",
            BATCH,
            "first flight",
            episodes[-BATCH],
        )
    write_csv(args.out / "frames.csv", frames)
    write_csv(args.out / "episodes.csv", episodes)
    draw(examples, frames, args.out / "pair.png")


def draw(examples: dict, rows: list[dict], path: Path) -> None:
    """Compose unscaled 350x204 sensor frames with each policy's own measurements."""
    from PIL import Image, ImageDraw, ImageFont

    bg, white, muted = "#101c28", "#f0f6fc", "#b7c7d7"
    image = Image.new("RGB", (1696, 820), bg)
    pen = ImageDraw.Draw(image)

    def text(x: int, y: int, s: str, size: int, color: str = white) -> None:
        pen.text((x, y), s, font=ImageFont.load_default(size=size), fill=color, anchor="lt")

    text(36, 26, "Same starting pose, two closed-loop flights", 38)
    text(
        37,
        84,
        "MuJoCo RGB    /    Scene 935713, index 0    /    87° x 58° sensor    /    "
        "Each image is the controller's own 350 x 204 input.",
        23,
        muted,
    )
    for j, i in enumerate((5, 10, 14, 15)):
        left = 206 + 366 * j
        text(left, 141, f"{i * physics.DT:.2f} s", 27)
        for r, (name, title, color) in enumerate(
            [("raw", "Original", "#ffc071"), ("bptt", "BPTT", "#61e2cb")]
        ):
            top = 186 + 282 * r
            p = examples[name]
            row = rows[r * task.N + i]
            if not j:
                text(36, top + 45, title, 26, color)
                text(36, top + 91, "Passed" if p["success"] else "Collision", 21)
                text(36, top + 125, f"{float(p['margin']) * 1000:+.2f} mm", 21, muted)
            image.paste(Image.fromarray(p["roi"][i]), (left, top))
            text(left, top + 216, f"Pitch {row['pitch_deg']:.1f}°", 19, color)
            text(left + 119, top + 216, f"{row['roi_blue_pixels']} / {row['full_blue_pixels']}", 19)
            text(left + 258, top + 216, f"{float(row['outside_pct']):.1f}% out", 18, muted)
    pen.line((36, 746, 1658, 746), fill="#32465a", width=2)
    text(
        36,
        770,
        "Counts are bright blue pixels in the sensor / full render at the same pose.  "
        "Out = share beyond the sensor.  No frames dropped.",
        21,
        muted,
    )
    image.save(path, optimize=True)


if __name__ == "__main__":
    main()
