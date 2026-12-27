"""Choose each MAPPO actor using the fixed validation seed only."""

import argparse
import csv
import json
import shutil
from pathlib import Path


def choose(root, recipe_set="main"):
    rows = []
    recipes = [("orig", (16, 32)), ("fast", range(100, 801, 100))]
    if recipe_set == "wide":
        recipes = [("wide", range(50, 401, 50))]
    for recipe, updates in recipes:
        group = []
        for i in updates:
            label = recipe + str(i)
            result = json.loads((root / (label + "-valid") / "summary.json").read_text())
            assert result["envs"] == 256 and result["steps"] == 2000 and result["seed"] == 42910
            assert result["reset_seed"] == result["seed"] and result["mass"] == 1.4
            assert all(abs(x - 1.4) < 1e-5 for x in result["mass_range"])
            group.append(dict(recipe=recipe, updates=i, **result))
        best = max(group, key=lambda row: row["reward"])
        for row in group:
            row["selected"] = int(row is best)
        source = root / f"{recipe}{best['updates']}.pt"
        shutil.copyfile(source, root / f"{recipe}.pt")
        rows += group
        print("Selected", best)
    output = "wide.csv" if recipe_set == "wide" else "selection.csv"
    with (root / output).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("outputs/runs"))
    p.add_argument("--recipe", choices=["main", "wide"], default="main")
    a = p.parse_args()
    choose(a.root, a.recipe)
