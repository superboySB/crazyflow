"""Create a compact GIF from each room-zero segment of the fixed two-room movie."""

import argparse
from pathlib import Path

import av
import numpy as np
from PIL import Image

from aer.holdout import LAYOUTS
from aer.task import HZ


def preview(root: Path, movie: Path, out: Path) -> None:
    """Match video duration to both logged rooms and sample 12 control times per layout."""
    positions = set()
    offset = 0
    for room in (0, 1):
        for layout in LAYOUTS:
            with np.load(root / f"jepa-{layout}-normal.npz") as data:
                steps = int(max(data["length"][room * 2 : room * 2 + 2]))
            if room == 0:
                positions.update(offset + HZ // 2 - 1 + np.linspace(0, steps, 12, dtype=int))
            offset += steps + HZ - 1
    frames = []
    with av.open(str(movie)) as source:
        if len(source.streams.video) != 1 or source.streams.audio:
            raise ValueError("Expected one silent video track")
        count = 0
        for i, frame in enumerate(source.decode(video=0)):
            if i in positions:
                thumb = frame.to_image().resize((704, 396), Image.Resampling.LANCZOS)
                frames.append(thumb.quantize(colors=128, dither=Image.Dither.NONE))
            count += 1
    if count != offset or len(frames) != len(LAYOUTS) * 12:
        raise ValueError("Movie does not match the fixed room sequence")
    frames[0].save(
        out, save_all=True, append_images=frames[1:], duration=170, loop=0, optimize=True
    )
    print(f"Decoded {count} frames. Wrote {len(frames)} preview frames.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--movie", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    preview(args.root, args.movie, args.out)
