"""Draw a static timing histogram directly from the audited JSON."""

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    """Draw one group of bars per sampled time relative to first overlap."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=HERE / "evidence/summary.json")
    stats = json.loads(p.parse_args().source.read_text())
    normal, steep = [
        stats[b]["cues"]["outer"]["frame_tick_minus_overlap_histogram"] for b in ("normal", "steep")
    ]
    ticks = range(-5, 3)
    assert set(normal) | set(steep) <= set(map(str, ticks))
    scale = max(max(normal.values()), max(steep.values()))
    maximum = 200 * ((scale + 199) // 200)
    ink = "#192b42"
    gray = "#41536a"
    blue = "#2566ac"
    amber = "#bb511e"
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1030 540" '
        'width="1030" height="540" role="img">',
        "<title>灯条外沿首次出画相对机身与门板首次重叠的时刻</title>",
        '<rect width="1030" height="540" rx="14" fill="#fafcff"/>',
        '<g font-family="Noto Sans CJK SC, Microsoft YaHei, sans-serif">',
    ]

    def text(
        x: float,
        y: float,
        s: str,
        size: int = 18,
        color: str = gray,
        anchor: str = "middle",
        weight: int = 400,
    ) -> None:
        out.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
            f'font-weight="{weight}" fill="{color}">{s}</text>'
        )

    def rect(x: float, y: float, w: float, h: float, c: str) -> None:
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="3" fill="{c}"/>')

    text(36, 44, "灯条外沿首次出画，离机身进入门板还有多久？", 27, ink, "start", 700)
    text(36, 82, "每组 4,096 场，仅统计出现截断的回合。每个物理步约 6.67 ms。", 17, gray, "start")
    for j, (label, color) in enumerate([("门倾角 0–30°", blue), ("门倾角 65–70°", amber)]):
        rect(656 + j * 170, 63, 20, 20, color)
        text(686 + j * 170, 80, label, 17, ink, "start")
    rect(82, 126, 107, 291, "#dcf3ef")
    rect(630, 126, 330, 291, "#f4ebea")
    text(136, 115, "可赶上重叠", 16, "#076758")
    text(795, 115, "已开始重叠", 16, "#89401d")
    for tick in range(0, maximum + 1, 200):
        y = 417 - tick / maximum * 270
        out.append(f'<path d="M82 {y}H960" stroke="#c8d4de"/>')
        text(68, y + 5, str(tick), 15, gray, "end")
    text(62, 120, "回合数", 15, gray)
    for i, tick in enumerate(ticks):
        x = 135 + i * 110
        for j, (mapping, c) in enumerate(((normal, blue), (steep, amber))):
            n = mapping.get(str(tick), 0)
            y = 417 - n / maximum * 270
            left = x - 37 + 39 * j
            rect(left, y, 34, 417 - y, c)
            text(left + 17, y - 7, str(n), 16, c, weight=600)
        text(x, 447, str(tick), 18, ink, weight=600)
    text(520, 482, "相对物理步数，0 为机身与门板首次重叠，负数表示提前", 18, ink)
    text(
        520,
        517,
        "新指令最早在采样后第 5 个物理步改变姿态。晚于 −5 看到截断时，已赶不上首次重叠。",
        17,
    )
    print("\n".join([*out, "</g>", "</svg>"]))


if __name__ == "__main__":
    main()
