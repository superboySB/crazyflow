"""Only synthetic aggregates here. Real plots must be built from matched flight reports."""

import json
from copy import deepcopy
from xml.etree import ElementTree as ET

import pytest

from aer_pear.outcomes import main, render


def _summaries():
    digest = "a" * 64
    runs = {
        key: {
            "model": key,
            "tasks_sha256": digest,
            "logs_sha256": str(i) * 64,
            "checkpoint_sha256": "b" * 64 if i < 2 else None,
            "config": {"limit": 10},
        }
        for i, key in enumerate(("pear", "bc", "qwen", "straight"))
    }
    standard = {
        "primary": "pear",
        "runs": runs,
        "splits": {},
        "bootstrap": {"draws": 20000, "confidence": 0.95, "method": "paired_room_percentile"},
    }
    arrival = {
        "scope": "offline hypothetical STOP at turns[].start only",
        "tasks_sha256": digest,
        "runs": deepcopy(runs),
        "splits": {},
    }
    arrival["runs"]["extra"] = dict(runs["pear"], model="calibration", logs_sha256="9" * 64)
    for panel, n, room, counts in [
        ("novel", 400, 4, [(180, 72), (160, 49), (93, 100), (51, 41)]),
        ("test", 150, 30, [(20, 60), (28, 42), (15, 35), (0, 0)]),
    ]:
        report = {
            "n": n,
            "total": n,
            "complete": True,
            "ids_sha256": ("c" if panel == "test" else "d") * 64,
        }
        scores, stats = {}, {}
        for name, (success, missed) in zip(runs, counts, strict=True):
            scores[name] = {"successes": success, "success_rate": round(success / n, 6)}
            stats[name] = {
                "successes": success,
                "missed_stop": missed,
                "ever_stoppable": success + missed,
                "never_stoppable": n - success - missed,
            }
        stats["extra"] = {"successes": n}
        gap = {"diff": round(100 * (counts[0][0] - counts[1][0]) / n, 6), "ci95": [-13.12, 9.78]}
        standard["splits"][panel] = dict(
            report, scores=scores, rooms=room, delta={"bc": {"success_pp": gap}}
        )
        arrival["splits"][panel] = dict(report, scores=stats)
    return standard, arrival


def test_standalone_svg(tmp_path):
    standard, arrival = _summaries()
    s, a, out = tmp_path / "s.json", tmp_path / "a.json", tmp_path / "images/summary.svg"
    s.write_text(json.dumps(standard))
    a.write_text(json.dumps(arrival))
    main(["--standard", str(s), "--arrival", str(a), "--out", str(out)])
    assert render(standard, arrival) == out.read_text()
    root = ET.parse(out).getroot()
    labels = " ".join(root.itertext())
    assert root.tag == "{http://www.w3.org/2000/svg}svg"
    assert "+5.00 个百分点" in labels and "−5.33 个百分点" in labels
    assert "95% CI  [−13.12, +9.78]" in labels and "20,000" in labels
    assert "180 · 45.0%" in labels and "72 · 18.0%" in labels and "148 · 37.0%" in labels
    assert "150 · 100.0%" in labels and "calibration" not in labels
    bars = [b for b in root.findall(".//{*}rect") if b.get("height") == "22"]
    widths = [float(b.get("width")) for b in bars]
    assert sum(widths[:3]) == pytest.approx(widths[-1])
    assert widths[0] / widths[-1] == pytest.approx(0.45)


@pytest.mark.parametrize(
    ("fields", "wrong"),
    [
        (("tasks_sha256",), "1" * 64),
        (("runs", "pear", "logs_sha256"), "e" * 64),
        (("runs", "bc", "checkpoint_sha256"), "e" * 64),
        (("runs", "qwen", "config", "limit"), 20),
        (("splits", "test", "n"), 149),
        (("splits", "novel", "complete"), False),
        (("splits", "test", "ids_sha256"), "b" * 64),
        (("splits", "novel", "scores", "bc", "missed_stop"), -1),
        (("splits", "test", "scores", "straight", "ever_stoppable"), 2),
    ],
)
def test_reject_mismatched_sources(fields, wrong):
    standard, arrival = _summaries()
    row = arrival
    for key in fields[:-1]:
        row = row[key]
    row[fields[-1]] = wrong
    with pytest.raises(ValueError):
        render(standard, arrival)


def test_reject_inconsistent_report_values():
    standard, arrival = _summaries()
    standard["splits"]["test"]["delta"]["bc"]["success_pp"]["diff"] *= -1
    with pytest.raises(ValueError, match="paired difference"):
        render(standard, arrival)
    standard, arrival = _summaries()
    standard["splits"]["novel"]["scores"]["bc"]["successes"] += 1
    with pytest.raises(ValueError, match="Outcome mismatch"):
        render(standard, arrival)
