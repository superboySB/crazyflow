import csv
import json
from pathlib import Path

import numpy as np

from experiment.filter import load


def test_publication():
    root = Path("release")
    records = list(csv.DictReader((root / "holdout.csv").open()))
    fits = [r for r in records if r["name"].startswith("fit-")]
    assert len(fits) == 18
    winner = min(fits, key=lambda r: float(r["valid_score"]))["name"]
    assert winner == (root / "selected.txt").read_text().strip()
    assert (root / winner / "gain.npz").read_bytes() == (root / "selected.npz").read_bytes()
    for r in fits:
        src = root / r["name"]
        cfg = json.loads((src / "config.json").read_text())
        assert np.isclose(cfg["dock_range"], 0.9125)
        assert cfg["envs"] * cfg["steps"] in (33554432, 268435456)
        assert all(np.isfinite(x).all() for x in load(src / "gain.npz"))
        scores = [json.loads(row) for row in (src / "scores.jsonl").read_text().splitlines()]
        assert scores[-1]["step"] == cfg["steps"]
        assert list(src.glob("events.out.tfevents.*"))


def test_missions_and_paired_results():
    from experiment.contrast import analyze

    root = Path("release/docking")
    with (root / "landings.csv").open() as fp:
        runs = list(csv.DictReader(fp))
    assert len(runs) == 816
    assert all(int(r["first"]) <= int(r["lock"]) for r in runs)
    with (root / "summary.csv").open() as fp:
        table = list(csv.DictReader(fp))
    assert sum(int(r["n"]) for r in table) == len(runs)
    for line in table:
        group = [
            r for r in runs if all(r[k] == line[k] for k in ("model", "split", "wind", "guidance"))
        ]
        assert len(group) == int(line["n"])
        assert sum(int(r["lock"]) for r in group) == int(line["locks"])
        assert sum(int(r["first"]) for r in group) == int(line["first"])
    with (root / "contrast.csv").open() as fp:
        assert [
            {k: str(v) for k, v in row.items()} for row in analyze(root / "landings.csv")
        ] == list(csv.DictReader(fp))
    assert len(list(Path("release/videos").glob("*/*.mp4"))) == 11
    assert len(list(Path("release/missions").glob("*.csv"))) == 4
