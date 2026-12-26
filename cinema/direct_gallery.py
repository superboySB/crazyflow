"""Build the reproducible direct-flight video collection and offline inspector."""

import argparse
from pathlib import Path

import numpy as np

from . import direct_suite, showcase, viewer


def prepare(root, out, only=None):
    first, second = direct_suite.TEST
    out.mkdir(parents=True, exist_ok=True)
    gallery = []

    def clip(split, case, model, seed, count=0, speed=4, seconds=5, focus="start"):
        folder = root / split / f"{case}-{seed}" / "flights"
        path = folder / f"{model}-{speed}-{count}" / "0000.npz"
        with np.load(path) as data:
            n = int(data["valid"].sum())
            dt = float(data["dt"])
            end = (n - 1) * dt
            start = 0.0
            if focus == "near":
                start = data["gap"][:n].argmin() * dt - seconds / 2
            elif focus == "end":
                start = end - seconds
            elif focus == "fast":
                start = np.linalg.norm(data["x"][:n, 7:10], axis=1).argmax() * dt - seconds / 2
            start = max(0.0, min(end - seconds, start))
        if path not in gallery:
            gallery.append(path)
        return path, start, seconds

    def export(name, shots):
        files, times, lengths = map(list, zip(*shots))
        showcase.render(
            files, start=times, seconds=lengths, mp4=out / f"{name}.mp4", gif=out / f"{name}.gif"
        )

    if only in (None, "styles"):
        export(
            "styles",
            [
                clip("cut", "cut", "trust-powerloop", first, seconds=4),
                clip("style", "style", "trust-orbit", second, seconds=8),
                clip("style", "style", "trust-approach", first, seconds=5),
                clip("cut", "cut", "trust-corkscrew", second, seconds=4),
            ],
        )
        export(
            "ablation",
            [
                clip("style", "style", "amp-powerloop", second, seconds=3),
                clip("cut", "cut", "trust-powerloop", second, seconds=3),
                clip("style", "style", "amp-corkscrew", first, seconds=3),
                clip("cut", "cut", "trust-corkscrew", first, seconds=3),
            ],
        )
    if only in (None, "track"):
        export(
            "pillars",
            [
                clip("map", "map", "ppo-local", seed, count, focus="near")
                for seed, count in zip((first, second, first, second), (5, 10, 15, 20))
            ],
        )
        export(
            "fast",
            [
                clip("map", "speed", "ppo-local", seed, 20, speed, focus="fast")
                for seed in (first, second)
                for speed in (8, 12)
            ],
        )
        export(
            "transfer",
            [
                clip("transfer", case, "ppo-local", seed, 15, seconds=6, focus="fast")
                for seed, case in [(second, "eight"), (first, "climb"), (second, "stop")]
            ],
        )
        export(
            "limits",
            [
                clip("map", "map", name, first, 20, seconds=4, focus="end")
                for name in ("ppo-raw", "bp-local", "ppo-local")
            ],
        )
    if only in (None, "adapt"):
        export(
            "surge",
            [
                clip("adapt", "adapt-stop", model, seed, 15, seconds=4, focus="fast")
                for seed in direct_suite.ADAPT
                for model in ("ppo-local", "surge-ppo", "surge-grad", "surge-safe", "surge-radius")
            ],
        )
    if not only:
        viewer.build(gallery, out / "direct.html")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "root", type=Path, help="direct_suite output including map, transfer, cut, style and adapt"
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", choices=["styles", "track", "adapt"])
    a = ap.parse_args()
    prepare(a.root, a.out, a.only)


if __name__ == "__main__":
    main()
