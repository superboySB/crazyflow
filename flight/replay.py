"""Run a full suite of closed-loop checks without restarting the container per model."""

import argparse
from pathlib import Path

from . import sim
from .report import INTERVENTIONS, LONG, PILOTS, REFERENCES


def evaluate(root: Path, output: Path, group: str, mode: str, arms: tuple | list[str] = ()) -> None:
    """Evaluate a model group on its original split with the paired environment seeds."""
    gc = group.startswith("gc")
    pilot = group in PILOTS
    seed = (402 if gc else 302) + int(not pilot)
    out = output / (group if group.endswith("-references") else f"{group}-{mode}")
    args = [
        "--seed",
        str(seed),
        "--count",
        "1024" if pilot else "2048",
        "--out",
        str(out),
        "--mode",
        mode,
    ]
    if gc:
        args += ["--plans", "trajectory/data/pilot.npz" if pilot else "trajectory/data/test.npz"]
    for arm in arms:
        for train_seed in [51] if pilot else range(61, 66):
            args.append(str(root / group / f"{arm}-{train_seed}.npz"))
    sim.main(args)


def main() -> None:
    """Replay the selected portion of the experiment."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["short", "long", "references", "intervene", "all"])
    p.add_argument("--root", type=Path, default=Path("flight/results"))
    p.add_argument("--out", type=Path, default=Path("outputs"))
    a = p.parse_args()
    for stage, groups in [("short", PILOTS), ("long", LONG)]:
        if a.stage in ("all", stage):
            for group, arms in groups.items():
                evaluate(a.root, a.out, group, "student", arms)
    if a.stage in ("all", "references"):
        for task, names in REFERENCES.items():
            for name in names:
                evaluate(a.root, a.out, task + "-references", name)
    if a.stage in ("all", "intervene"):
        for group, arm in INTERVENTIONS.items():
            for mode in ["blind", "zero"]:
                evaluate(a.root, a.out, group, mode, [arm])


if __name__ == "__main__":
    main()
