"""Plot RGB frames and their two added observer channels without image assets."""

import argparse
import base64
import io
from functools import partial
from pathlib import Path

import jax
import numpy as np
from PIL import Image

from flight import camera, shapes, sim
from zuanfeng import physics as ph

from . import actor, spatial


def chart(plans: Path, weights: Path) -> str:
    """Render the first example in each letter family at the start of camera frame 12."""
    n = 256
    sample = sim.load_plans(plans, n)
    with np.load(plans) as d:
        family = d["family"][:n]
    ids = [int(np.flatnonzero(family == k)[0]) for k in range(7, 11)]
    seed = jax.random.fold_in(jax.random.key(1403), 0)
    fly = jax.jit(partial(shapes.fly, size=n, mode="gap", domain=0.25, record_states=True))
    states = fly(actor.load(weights), seed, sample)["states"]
    scene, outline, _ = sim.setup(seed, n, sample, 0.25)
    x = states[12 * ph.TICKS - 1]
    rgb = camera.render_led(
        x[:, :3], ph.rotation(x), scene.roll, outline[2], scene.sensor_keys[12], outline[3]
    )
    feature = np.asarray(spatial.features(rgb, ph.angles(x))).reshape(n, 16, 16, 2)
    rgb = np.asarray(rgb)
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 480">',
        '<rect width="1000" height="480" fill="#f7fafc" rx="10"/>',
        '<g font-family="sans-serif" fill="#173349" font-size="17">',
        '<text x="18" y="31" font-size="20" font-weight="bold">机载相机与局部视觉观测</text>',
        '<text x="978" y="31" text-anchor="end">同一时刻　·　起飞后 0.48 s</text>',
    ]
    for y, title in ((127, "RGB 图像"), (260, "局部轮廓"), (397, "四向亮度支撑")):
        lines.append(f'<text x="19" y="{y}">{title}</text>')
    for i, idx in enumerate(ids):
        xx = 260 + 200 * i
        lines.append(f'<text x="{xx}" y="62" text-anchor="middle">样本 {idx}</text>')
        views = [
            rgb[idx],
            feature[idx, :, :, 0, None] * [0.29, 0.93, 0.95],
            feature[idx, :, :, 1, None] * [1.0, 0.73, 0.24],
        ]
        for j, z in enumerate(views):
            width, height = (152, 114) if j == 0 else (120, 120)
            color = (np.clip(z, 0.0, 1.0) * 255).round().astype(np.uint8)
            img = Image.fromarray(color).resize((width * 2, height * 2), Image.Resampling.NEAREST)
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            uri = base64.b64encode(buf.getvalue()).decode("ascii")
            lines.append(
                f'<image href="data:image/png;base64,{uri}" x="{xx - width // 2}" '
                f'y="{75 + 134 * j}" width="{width}" height="{height}"/>'
            )
    return "\n".join([*lines, "</g>", "</svg>", ""])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plans", type=Path, default=Path("outputs/osjg/blind.npz"))
    p.add_argument("--actor", type=Path, default=Path("flight/results/osjg/jepa-extra-63.npz"))
    p.add_argument("--out", type=Path, default=Path("outputs/observer.svg"))
    args = p.parse_args()
    args.out.write_text(chart(args.plans, args.actor))
