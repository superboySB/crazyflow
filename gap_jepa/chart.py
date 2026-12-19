"""Render a static comparison using actual representative polygons and aggregate scores."""

import argparse
import json
from pathlib import Path

import numpy as np

from .report import SPLITS

HEADINGS = ("原凸多边形", "训练族非凸", "未见族非凸", "偏心星形", "深凹字形", "新轮廓")
METHODS = (
    ("mixed-bc", "示教 BC", "#78889e"),
    ("wm-cem", "视觉 WM + CEM", "#b36523"),
    ("bc-wing", "BC + 闭环与侧翼", "#5078b2"),
    ("jepa-wing", "JEPA + 闭环与侧翼", "#007462"),
)


def draw(data: Path, scores: dict) -> str:
    """Draw the first case for each split, fitted individually to a fixed-size view."""
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1160 406">',
        '<rect width="1160" height="406" rx="14" fill="#f8fafc"/>',
        '<g fill="#172c46" font-family="sans-serif">',
        '<text x="23" y="35" font-size="21" font-weight="bold">单次闭环穿越成功率</text>',
        '<text x="1136" y="34" font-size="15" text-anchor="end">'
        "每组 5 × 2,048 场　·　名义扰动　·　轮廓取各组首例，缩放展示</text>",
    ]
    for j, (_, label, color) in enumerate(METHODS):
        y = 207 + j * 53
        lines.extend(
            [
                f'<rect x="22" y="{y - 9}" width="9" height="9" rx="2" fill="{color}"/>',
                f'<text x="40" y="{y}" font-size="16">{label}</text>',
            ]
        )
    for i, split in enumerate(SPLITS):
        x = 270 + 155 * i
        file = (
            Path("trajectory/data/test.npz")
            if split == "orig"
            else data / ("shapes" if split in {"test", "heldout"} else "osjg") / (split + ".npz")
        )
        with np.load(file) as d:
            shape = d["vertices"][0, : d["nverts"][0]]
        shape = shape - 0.5 * (shape.max(0) + shape.min(0))
        xy = shape * np.array([1, -1]) * min(
            111 / np.ptp(shape[:, 0]), 77 / np.ptp(shape[:, 1])
        ) + [x, 97]
        points = " ".join(f"{a:.1f},{b:.1f}" for a, b in xy)
        lines.extend(
            [
                f'<polygon points="{points}" fill="#dce7ef" stroke="#254560" '
                'stroke-width="1.6" stroke-linejoin="round"/>',
                f'<text x="{x}" y="165" font-size="16" text-anchor="middle">{HEADINGS[i]}</text>',
            ]
        )
        for j, (name, _, color) in enumerate(METHODS):
            y = 207 + j * 53
            rate = scores[split]["metrics"][name]["rate"]
            lines.extend(
                [
                    f'<text x="{x}" y="{y}" font-size="18" text-anchor="middle">'
                    f"{100 * rate:.1f}%</text>",
                    f'<rect x="{x - 58}" y="{y + 7}" width="116" '
                    'height="6" rx="3" fill="#e1e7ec"/>',
                    f'<rect x="{x - 58}" y="{y + 7}" width="{116 * rate:.1f}" '
                    f'height="6" rx="3" fill="{color}"/>',
                ]
            )
    return "\n".join([*lines, "</g>", "</svg>", ""])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("outputs"))
    p.add_argument("--scores", type=Path, default=Path("gap_jepa/summary.json"))
    p.add_argument("--out", type=Path, default=Path("outputs/flight.svg"))
    args = p.parse_args()
    args.out.write_text(draw(args.data, json.loads(args.scores.read_text())))
