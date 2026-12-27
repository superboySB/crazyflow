"""Rank pilot settings without consulting held-out episodes."""

import csv
import json
from pathlib import Path

import yaml

CONFIGS = {"pilot": "warm", "direct-pilot": "direct", "focus-pilot": "focus"}


def results(root):
    ranking = []
    for name, variant in CONFIGS.items():
        directory = root / name / "31"
        cfg = json.loads((directory / "config.json").read_text())
        recipe = yaml.safe_load(Path(f"config/{variant}.yaml").read_text())
        if cfg["seed"] != 31 or cfg["config"] != dict(
            recipe, updates=60, check_every=10
        ):
            raise ValueError(f"Pilot settings changed: {name}")
        history = list(
            csv.DictReader((directory / "validation.csv").read_text().splitlines())
        )
        if [int(r["step"]) for r in history] != list(range(0, 61, 10)):
            raise ValueError(f"Incomplete pilot: {name}")
        best = max(history, key=lambda row: float(row["score"]))
        ranking.append(
            dict(
                name=name,
                variant=variant,
                step=int(best["step"]),
                score=float(best["score"]),
                delivered=float(best["delivered"]),
                settled=float(best["settled"]),
                team_safe=float(best["team_safe"]),
            )
        )
    ranking.sort(key=lambda r: r["score"], reverse=True)
    return dict(winner=ranking[0]["variant"], ranking=ranking)


def select(args):
    selected = results(args.root)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "selection.json").write_text(json.dumps(selected, indent=2) + "\n")
    print(f"Selected config/{selected['winner']}.yaml")
