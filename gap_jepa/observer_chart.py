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


def chart(plans: Path, weights: Path, *, body: bool = False) -> str:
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
    features = np.asarray(spatial.features(rgb, ph.angles(x), body=body))
    feature = features[:, : spatial.N_FEATURES].reshape(n, 16, 16, 2)
    if body:
        support = features[:, spatial.N_FEATURES :].reshape(n, 16, 16, 3)
    height = 620 if body else 480
    title = "近壁与机身方向支撑" if body else "机载相机与局部视觉观测"
    labels = (
        ("局部轮廓", "通行支撑", "水平 / 竖直", "右下 / 右上")
        if body
        else ("RGB 图像", "局部轮廓", "四向亮度支撑")
    )
    rgb = np.asarray(rgb)
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 {height}">',
        f'<rect width="1000" height="{height}" fill="#f7fafc" rx="10"/>',
        '<g font-family="sans-serif" fill="#173349" font-size="17">',
        f'<text x="18" y="31" font-size="20" font-weight="bold">{title}</text>',
        '<text x="978" y="31" text-anchor="end">同一时刻　·　起飞后 0.48 s</text>',
    ]
    for y, title in zip((127, 260, 397, 531), labels, strict=False):
        lines.append(f'<text x="19" y="{y}">{title}</text>')
    for i, idx in enumerate(ids):
        xx = 260 + 200 * i
        lines.append(f'<text x="{xx}" y="62" text-anchor="middle">样本 {idx}</text>')
        views = [
            rgb[idx],
            feature[idx, :, :, 0, None] * [0.29, 0.93, 0.95],
            feature[idx, :, :, 1, None] * [1.0, 0.73, 0.24],
        ]
        if body:

            def signed(value: np.ndarray) -> np.ndarray:
                return np.maximum(0, value) * [1.0, 0.54, 0.15] + np.maximum(0, -value) * [
                    0.18,
                    0.68,
                    1.0,
                ]

            views = [
                views[1],
                support[idx, :, :, 0, None] * [0.42, 0.96, 0.52],
                signed(support[idx, :, :, 1, None]),
                signed(support[idx, :, :, 2, None]),
            ]
        for j, z in enumerate(views):
            width, height = (152, 114) if j == 0 and not body else (120, 120)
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
    p.add_argument("--body", action="store_true")
    args = p.parse_args()
    args.out.write_text(chart(args.plans, args.actor, body=args.body))
