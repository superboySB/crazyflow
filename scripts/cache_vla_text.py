"""Embed official alternate phrasings and remove only the constant initial-view suffix."""

import argparse
import re
from pathlib import Path

from scale_nav.data import load_benchmark, load_episodes
from scripts.cache_full_text import encode_umt5, load_umt5, save


def clean(instruction):
    return re.sub(
        r"\s+visible in your initial view\b", "", instruction, flags=re.IGNORECASE
    ).strip()


def sentences(source):
    # No benchmark labels in the demonstration cache. Use only the two demonstration templates.
    demo = {e.instruction for e in load_episodes(source, instructions="diverse")}
    benchmark = {e["instruction"] for e in load_benchmark(source)["episodes"]}
    return demo, benchmark


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "wan", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    encoder = load_umt5(args.wan, "cuda")
    demo, benchmark = sentences(args.source)
    for tag, keys in (("diverse", demo), ("benchmark", benchmark)):
        features, _ = encode_umt5(sorted({clean(t) for t in keys}), *encoder, 64, False)
        save({t: features[clean(t)] for t in sorted(keys)}, args.output / f"{tag}-umt5.pt")
