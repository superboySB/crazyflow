"""One model service and one simulation client per matched experiment."""

import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# upper training, lower network, geometry, policy flags
STATIC = "transition-progress-static"
TRIALS = {
    "splat": ("sig", STATIC, "splat", ()),
    "hybrid": ("sig", STATIC, "near-field", ()),
    "aligned": ("sig", STATIC, "clearance", ()),
    "approach": ("sig", STATIC, "clearance", ("--approach-stop",)),
    "paired": ("sig", "transition-paired", "clearance", ("--approach-stop",)),
    "control": ("sig", "supervised-paired", "clearance", ("--approach-stop",)),
    "proxy": ("sig", STATIC, "clearance", ("--surface-proxy",)),
    "band": ("sig", STATIC, "clearance", ("--braking-band",)),
    "rate-hybrid": ("rate", STATIC, "near-field", ()),
    "rate-band": ("rate", STATIC, "clearance", ("--braking-band",)),
    "rate": ("rate", STATIC, "clearance", ("--surface-proxy",)),
}
NAMES = [n + suffix for n in TRIALS for suffix in ("", "-bc")]


def setting(name):
    family, lower, geo, flags = TRIALS[name.removesuffix("-bc")]
    bc = name.endswith("-bc")
    recipe = (family + "-bc") if bc else ("sig-center" if family == "sig" else family)
    asset = "metric-siglip" if recipe == "sig-center" else recipe
    return recipe, asset, lower, geo, flags


def commands(a):
    nav = a.nav
    recipe, asset, lower, geo, flags = setting(a.trial)
    runs = nav / "runs"
    upper = runs / "dec21/upper" / recipe
    text = runs / "dec20/poses"
    source = nav / "refs/ScaleNav"
    if a.stage == "train":
        extra = ["--multirate"] if recipe.startswith("rate") else []
        if recipe.endswith("-bc"):
            extra.append("--supervised-only")
        return [
            [
                "train_metric",
                "--output",
                upper,
                "--root",
                nav / "data/full",
                "--source",
                source,
                "--siglip-text",
                text / "train-siglip.pt",
                "--dual",
                "--centered",
                "--compass",
                "--seeds",
                0,
                1,
                2,
                *extra,
            ]
        ]
    if a.stage == "export":
        return [
            [
                "export_metric",
                "--checkpoints",
                upper,
                "--output",
                runs / "dec21/export" / recipe,
                "--all",
            ]
        ]
    model = runs / "dec21/export" / recipe if a.trained else ROOT / "assets" / asset
    bind = ["--checkpoints", model, "--tof-checkpoint", ROOT / "assets/tof" / (lower + ".pt")]
    if a.stage == "serve":
        t = text / "eval-siglip.pt"
        return [
            [
                "serve_metric",
                *bind,
                "--models",
                nav / "models",
                "--text",
                t,
                "--mirrored",
                t,
                "--controller",
                "transition",
                "--tracker",
                "copy",
                "--cuda-graph",
                "--port",
                a.port,
            ]
        ]
    folder = runs / a.run / a.trial / "eval"
    base = ["--source", source, "--data", nav / "data/interior", "--output", folder]
    sim = ["evaluate_waypoint", *base, *bind, "--range-geometry", geo, *flags, "--shards", a.shards]
    policies = []
    for s in range(3):
        policies += ["--policy", f"wp-net-{s}=http://127.0.0.1:{a.port + s}"]
    if a.stage == "demo":
        sim[sim.index("--shards") + 1] = 45
        sim[sim.index("--output") + 1] = folder.parent / "demo"
        return [[*sim, "--shard", 2, *policies]]
    res = [[*sim, "--shard", i, *policies] for i in range(a.shards)]
    if a.shards > 1:
        res.append([*sim, "--merge"])
    res.append(["image_goal_reach", *base, "--results", folder / "episode_results.jsonl"])
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["serve", "demo", "eval", "train", "export"])
    p.add_argument("trial", choices=NAMES)
    p.add_argument("--port", type=int, default=23200)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--shards", type=int, default=8)
    p.add_argument("--nav", type=Path, default=Path("/nav"))
    p.add_argument("--run", default="room", help="Directory below runs/ for closed-loop results")
    p.add_argument("--trained", action="store_true", help="Use your own export instead of assets/")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    if (
        not 1 <= a.jobs <= a.shards <= 45
        or not 1024 <= a.port <= 65533
        or Path(a.run).name != a.run
        or a.run in ("", "..")
    ):
        p.error("Check port, run name and 1 <= jobs <= shards <= 45")

    def execute(row):
        cmd = [sys.executable, "-u", str(ROOT / "scripts" / (row[0] + ".py")), *map(str, row[1:])]
        print(" ".join(cmd), flush=True)
        if not a.dry_run:
            subprocess.run(cmd, check=True)

    rows = commands(a)
    if a.stage == "eval":
        with ThreadPoolExecutor(max_workers=a.jobs) as pool:
            list(pool.map(execute, rows[: a.shards]))
        rows = rows[a.shards :]
    for row in rows:
        execute(row)


if __name__ == "__main__":
    main()
