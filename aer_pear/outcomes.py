"""Render matched evaluation and STOP attribution summaries as a standalone README figure."""

import argparse
import json
import re
from pathlib import Path
from xml.etree import ElementTree as ET

MODELS = {"pear": "PEAR", "bc": "BC", "qwen": "Qwen3.8-27B", "straight": "直行规则"}
PANELS = {"novel": "合成留出场景", "test": "官方测试场景"}
COLUMNS = (
    (778, "成功停车", "#007E78"),
    (932, "错过停车", "#EDA945"),
    (1086, "从未可停", "#B6C6DA"),
)
INK, MUTED = "#142B46", "#425B74"


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _hash(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)


def _counts(*values):
    return all(type(x) is int and x >= 0 for x in values)


def _matched(standard, arrival):
    """Check both raw log identities and summary arithmetic before drawing any bars."""
    digest = arrival["tasks_sha256"]
    boot = standard["bootstrap"]
    _require(
        _hash(digest)
        and standard["primary"] == "pear"
        and arrival["scope"] == "offline hypothetical STOP at turns[].start only"
        and boot["method"] == "paired_room_percentile"
        and boot["confidence"] == 0.95
        and _counts(boot["draws"])
        and boot["draws"] > 0,
        "Unexpected report protocol",
    )
    _require(
        standard["splits"].keys() == arrival["splits"].keys() == PANELS.keys(),
        "Expected novel and test",
    )
    for name in MODELS:
        run = standard["runs"][name]
        ck = run["checkpoint_sha256"]
        _require(
            run == arrival["runs"][name]
            and run["tasks_sha256"] == digest
            and _hash(run["logs_sha256"])
            and (ck is None or _hash(ck)),
            f"Run mismatch: {name}",
        )
    for panel in PANELS:
        s, a = standard["splits"][panel], arrival["splits"][panel]
        n = s["n"]
        _require(
            _counts(n, s["total"], a["n"], a["total"], s["rooms"])
            and 0 < s["rooms"] <= n == s["total"] == a["n"] == a["total"]
            and s["complete"] is a["complete"] is True
            and _hash(s["ids_sha256"])
            and s["ids_sha256"] == a["ids_sha256"],
            f"Panel mismatch: {panel}",
        )
        rows = {}
        for name in MODELS:
            f, g = s["scores"][name], a["scores"][name]
            ok, miss, never = rows[name] = g["successes"], g["missed_stop"], g["never_stoppable"]
            _require(
                _counts(ok, miss, never, g["ever_stoppable"], f["successes"])
                and ok + miss + never == n
                and ok + miss == g["ever_stoppable"]
                and ok == f["successes"]
                and type(f["success_rate"]) in (int, float)
                and abs(f["success_rate"] - ok / n) < 1e-6,
                f"Outcome mismatch: {panel}/{name}",
            )
        delta = s["delta"]["bc"]["success_pp"]
        diff, ci = delta["diff"], delta["ci95"]
        _require(
            type(diff) in (int, float)
            and abs(diff - 100 * (rows["pear"][0] - rows["bc"][0]) / n) < 1e-6
            and (
                ci is None
                if s["rooms"] == 1
                else isinstance(ci, list)
                and len(ci) == 2
                and all(type(x) in (int, float) for x in ci)
                and -100 <= ci[0] <= ci[1] <= 100
            ),
            f"Invalid paired difference: {panel}",
        )
        yield panel, n, s["rooms"], rows, diff, ci


def _pp(value):
    return f"{value:+.2f}".replace("-", "−") if abs(value) >= 0.005 else "0.00"


def render(standard, arrival):
    root = ET.Element(
        "svg",
        xmlns="http://www.w3.org/2000/svg",
        width="1176",
        height="640",
        viewBox="0 0 1176 640",
        role="img",
        **{"aria-labelledby": "title desc"},
    )
    ET.SubElement(root, "title", id="title").text = "短程导航的到达与停车结果"
    ET.SubElement(root, "desc", id="desc").text = "两个测试集的任务结局，按策略统计数量和百分比。"
    page = ET.SubElement(
        root,
        "g",
        **{"font-family": "Arial, Noto Sans CJK SC, PingFang SC, Microsoft YaHei, sans-serif"},
    )

    def box(x, y, w, h, color, r=0):
        return ET.SubElement(
            page, "rect", x=str(x), y=str(y), width=str(w), height=str(h), fill=color, rx=str(r)
        )

    def text(x, y, label, size=18, color=INK, anchor="start", bold=False):
        ET.SubElement(
            page,
            "text",
            x=str(x),
            y=str(y),
            fill=color,
            **{
                "font-size": str(size),
                "font-weight": "700" if bold else "400",
                "text-anchor": anchor,
            },
        ).text = label

    box(0, 0, 1176, 640, "#FFFFFF", 15)
    text(30, 46, "飞到目标附近，能否成功停车？", 30, bold=True)
    text(1146, 44, "每项列出次数及其占该组全部任务的比例", 18, MUTED, "end")
    box(30, 65, 1116, 1, "#DCE5EF")
    text(30, 96, "策略", 17, MUTED, bold=True)
    start, width = 186, 488
    for j in range(5):
        text(start + j * width // 4, 96, f"{25 * j}%", 16, MUTED, "middle")
    for x, label, color in COLUMNS:
        box(x - 50, 82, 15, 15, color, 3)
        text(x - 26, 96, label, 17, bold=True)
    for i, (panel, n, rooms, rows, diff, ci) in enumerate(_matched(standard, arrival)):
        y = 110 + i * 230
        box(18, y, 1140, 44, "#EAF1F9", 7)
        text(30, y + 29, PANELS[panel], 20, bold=True)
        text(168, y + 29, f"{panel}   /   {rooms} 间房   /   {n} 条任务", 17, MUTED)
        interval = "单房间，无区间" if ci is None else f"95% CI  [{_pp(ci[0])}, {_pp(ci[1])}]"
        text(
            1146,
            y + 29,
            f"PEAR − BC   {_pp(diff)} 个百分点     ·     {interval}",
            18,
            anchor="end",
            bold=True,
        )
        for j, (name, values) in enumerate(rows.items()):
            cy = y + 72 + 42 * j
            text(30, cy + 6, MODELS[name], 19, bold=True)
            total = 0
            for value, (x, _, color) in zip(values, COLUMNS, strict=True):
                if value:
                    box(
                        round(start + width * total / n, 4),
                        cy - 11,
                        round(width * value / n, 4),
                        22,
                        color,
                    )
                total += value
                text(x, cy + 6, f"{value} · {value / n:.1%}", 18, anchor="middle")
        for j in range(1, 4):
            box(start + j * width // 4, y + 57, 1, 156, "#FFFFFF").set("opacity", "0.55")
    box(30, 568, 1116, 1, "#DCE5EF")
    text(
        30,
        596,
        "若某次决策时选择 STOP 即可成功，但任务最终失败，就计为“错过停车”。不统计两次决策之间经过的位置。",
        17,
        MUTED,
    )
    draws = standard["bootstrap"]["draws"]
    text(30, 622, f"成功率差为 PEAR 减 BC。95% 区间按房间配对重采样 {draws:,} 次计算。", 17, MUTED)
    ET.indent(root)
    return ET.tostring(root, encoding="unicode") + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("--standard", "--arrival", "--out"):
        p.add_argument(flag, type=Path, required=True)
    a = p.parse_args(argv)
    if (
        a.out.resolve() in (a.standard.resolve(), a.arrival.resolve())
        or a.out.suffix.lower() != ".svg"
    ):
        p.error("Choose a separate .svg output")
    try:
        figure = render(json.loads(a.standard.read_bytes()), json.loads(a.arrival.read_bytes()))
    except (KeyError, ValueError, TypeError) as e:
        p.error(f"Invalid summaries: {e}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(figure, encoding="utf-8")


if __name__ == "__main__":
    main()
