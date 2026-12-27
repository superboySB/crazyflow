"""Create synchronized comparison videos, a GIF and an interactive offline replay."""

import argparse
from pathlib import Path

from . import load
from .viewer import viewer


def main() -> None:
    """Export selected videos and embed every case in one offline page."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, default=Path("release/traces.npz"))
    cli.add_argument("--out", type=Path, default=Path("outputs/videos"))
    cli.add_argument("--cases", nargs="+", help="Video case identifiers. HTML includes all cases.")
    cli.add_argument("--methods", nargs=3, type=int, default=[0, 1, 2], help="Video column indices")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--html-only", action="store_true")
    mode.add_argument("--video-only", action="store_true")
    mode.add_argument("--rate-only", action="store_true", help="50 Hz training comparison only")
    cli.add_argument("--no-gif", action="store_true")
    args = cli.parse_args()
    records = load(args.input)
    names = {r.name for r in records}
    if args.cases and set(args.cases) - names:
        cli.error(f"Available conditions: {sorted(names)}")
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.video_only and not args.rate_only:
        viewer(records, args.out / "replay.html")
        print(args.out / "replay.html", flush=True)
    if args.html_only:
        return
    from .movie import render

    if args.rate_only:
        case = next((h for h in records if h.name == "slow"), None)
        labels = ["RAPTOR", "JAX BPTT", "Rate BPTT"]
        if case is None or any(label not in case.methods for label in labels):
            cli.error("Expected a slow condition with RAPTOR, JAX BPTT and Rate BPTT")
        path = args.out / "slow-training.mp4"
        print(path, flush=True)
        render(case, path, False, [case.methods.index(label) for label in labels])
        return
    preview = not args.no_gif
    for case in records:
        if args.cases and case.name not in args.cases:
            continue
        if Path(case.name).name != case.name or not case.name:
            cli.error("Invalid video name")
        if len(set(args.methods)) < 3 or not set(args.methods) <= set(range(len(case.methods))):
            cli.error("Give three distinct, zero-based method indices")
        path = args.out / f"{case.name}.mp4"
        print(path, flush=True)
        render(case, path, preview, args.methods)
        preview = False


if __name__ == "__main__":
    main()
