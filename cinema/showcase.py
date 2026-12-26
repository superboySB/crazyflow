"""Stream a montage of recorded 50 Hz Crazyflow flights into MP4 and/or compact GIF."""

import argparse
import subprocess
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import imageio_ffmpeg
import numpy as np
from PIL import GifImagePlugin, Image, ImageDraw

from .preview import CYAN, DIM, INK, RED, SIZE, Shot, _palette, font
from .viewer import read_flight


def clips(paths, start=None, seconds=None):
    """Cut each recording at the requested state index. Do not sample terminal padding."""
    for values in (start, seconds):
        if values is not None and (
            len(values) not in {1, len(paths)} or not np.isfinite(values).all()
        ):
            raise ValueError("Give one finite time or one per recording")
    for k, path in enumerate(paths):
        flight = read_flight(path)
        t = start[k % len(start)] if start else 0
        dt, n = flight["dt"], len(flight["frames"])
        length = seconds[k % len(seconds)] if seconds else n * dt
        if length > 0 and round(t / dt) + round(length / dt) >= n - 1:
            length = n * dt  # Include the terminal state when the cut reaches its timestamp.
        yield Shot(flight, t, length)


@contextmanager
def _destination(path):
    """Replace old output only once every clip and both encoders completed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as folder:
        temp = Path(folder) / path.name
        yield temp
        temp.replace(path)


@contextmanager
def _mp4(path):
    """Use a single H.264 stream with fixed parameters and fail on an encoder error."""
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{SIZE[0]}x{SIZE[1]}",
        "-r",
        "25",
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "21",
        "-threads",
        "2",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        with process.stdin as stream:
            yield stream
        if process.wait():
            raise RuntimeError(f"Failed to encode {path}")


class _Gif:
    """Encode changed pixels only, retaining one palette frame regardless of clip length."""

    def __init__(self, stream):
        self.stream = stream
        self.palette = _palette()
        self.previous = None

    def add(self, image, duration):
        small = image.resize((608, 342), Image.Resampling.BOX)
        frame = small.quantize(palette=self.palette, dither=Image.Dither.NONE)
        pixels = np.asarray(frame)
        if self.previous is None:
            header, _ = GifImagePlugin.getheader(frame, info={"loop": 0})
            self.stream.writelines(header)
        else:
            # The shared palette uses fewer than 255 colors, so index 255 can mean unchanged.
            unchanged = Image.fromarray(pixels == self.previous)
            frame.paste(255, mask=unchanged)
        self.stream.writelines(
            GifImagePlugin.getdata(frame, disposal=1, transparency=255, duration=duration)
        )
        self.previous = pixels


def _frame(shot, i, current, total):
    image = shot.frame(i, current, total, viewport=(258, 169))
    draw = ImageDraw.Draw(image, "RGBA")
    # Keep the overlay within the map's inset. Neither the grid nor the icon is sensor input.
    count = len(shot.flight["obstacles"])
    title = f"{count} PILLARS" if count else "OPEN FLIGHT"
    details = shot.flight["label"].split(" · ")
    if len(details) == 3 and details[0].isascii() and details[0].isalpha():
        path, _, speed = details
        cap = f"  /  CAP {speed}" if path == "ruckig" else ""
        title = f"{path.upper()}  /  {title}{cap}"
    if count or not shot.flight["has_ref"]:
        face = font(21, True)
        draw.rounded_rectangle((42, 111, 70 + face.getlength(title), 150), 7, "#09131dd9")
        draw.text((56, 131), title, DIM, face, anchor="lm")
    # Real-world distance in the plane of the orthographic display.
    distance = max(d for d in [0.1, 0.2, 0.5, 1, 2, 5, 10] if d * shot.scale < 135)
    edge = 847 - distance * shot.scale
    draw.line([(edge, 128), (edge, 136), (847, 136), (847, 128)], INK, width=3)
    draw.text((edge - 14, 132), f"{distance:g} m", DIM, font(21, True), anchor="rm")
    r = shot.frames[i]
    gap = shot.flight["clearance"]
    if gap and gap["meters"] <= 0 and gap["step"] <= shot.first + i:
        draw.text((50, 670), "CONTACT", RED, font(26, True), anchor="lm")
    elif not shot.flight["has_ref"]:
        delta = r[21:24] - r[:3]
        angle = np.rad2deg(
            np.arctan2(
                np.linalg.norm(delta @ shot.rotation[i, :, 1:]), delta @ shot.rotation[i, :, 0]
            )
        )
        draw.text((406, 753), f"Angle  {angle:.1f}°", CYAN, font(24, True), anchor="lm")
    return image


def render(paths, *, start=None, seconds=None, mp4=None, gif=None):
    """Encode in argument order. A single raster pass feeds both independent streams."""
    if not paths or not (mp4 or gif):
        raise ValueError("Supply input files and at least one of --mp4 or --gif")
    if (mp4 and mp4.suffix.lower() != ".mp4") or (gif and gif.suffix.lower() != ".gif"):
        raise ValueError("Use --mp4 file.mp4 and/or --gif file.gif")
    with ExitStack() as stack:
        if mp4:
            mp4 = stack.enter_context(_destination(mp4))
        if gif:
            gif = stack.enter_context(_destination(gif))
        video = stack.enter_context(_mp4(mp4)) if mp4 else None
        animation = _Gif(stack.enter_context(gif.open("wb"))) if gif else None
        for k, shot in enumerate(clips(paths, start, seconds), 1):
            n = len(shot.frames)
            # A full recording includes both the initial and the final state.
            at_end = shot.first + n == len(shot.flight["frames"])
            steps = max(1, n - int(at_end))
            print(
                f"{k}/{len(paths)} {paths[k - 1]}  {shot.first * shot.dt:.2f} s  +{steps * shot.dt:.2f} s",
                flush=True,
            )
            for sample in range(0, steps, 2 if video else 4):
                # Include the final physical state (also for a collision), without a freeze frame.
                terminal = at_end and sample + 2 >= steps
                frame = _frame(shot, n - 1 if terminal else sample, k, len(paths))
                if video:
                    video.write(frame.tobytes())
                if animation and sample % 4 == 0:
                    duration = min(4, steps - sample)
                    if at_end and duration == steps - sample and not terminal:
                        frame = _frame(shot, n - 1, k, len(paths))
                    animation.add(frame, 20 * duration)
        if animation:
            animation.stream.write(b";")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("episodes", nargs="+", type=Path)
    p.add_argument("--start", type=float, nargs="+", help="Start time(s), in seconds")
    p.add_argument("--seconds", type=float, nargs="+", help="Clip length(s), default to end")
    p.add_argument("--mp4", type=Path)
    p.add_argument("--gif", type=Path)
    a = p.parse_args()
    try:
        render(a.episodes, start=a.start, seconds=a.seconds, mp4=a.mp4, gif=a.gif)
    except ValueError as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
