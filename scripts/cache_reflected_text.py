"""Cache UMT5 features for reflected commands, with separate train, test and user modes."""

import argparse
import re
from pathlib import Path

from scale_nav.data import load_benchmark, load_episodes
from scripts.cache_full_text import encode_umt5, load_umt5, save
from scripts.cache_vla_text import clean


def reflect(text):
    def swap(m):
        s = m.group()
        other = "right" if s.lower() == "left" else "left"
        return other.capitalize() if s.istitle() else other

    return re.sub(r"\b(left|right)\b", swap, text, flags=re.IGNORECASE)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path)
    for key in ("wan", "output"):
        p.add_argument("--" + key, required=True, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--instructions",
        type=Path,
        help="UTF-8, one command per line. Writes both views in --output.",
    )
    mode.add_argument(
        "--benchmark",
        action="store_true",
        help="Only the mirrored test text cache for the inference service",
    )
    mode.add_argument(
        "--validation",
        action="store_true",
        help="Original and reflected diverse validation commands",
    )
    args = p.parse_args()
    if args.instructions:
        originals = {
            s.strip()
            for s in args.instructions.read_text(encoding="utf-8").splitlines()
            if s.strip()
        }
        if not originals:
            p.error("An instruction is required")
        captions = originals | {reflect(s) for s in originals}
    elif not args.source:
        p.error("--source is required to read the official splits")
    elif args.validation:
        captions = {
            e.instruction for e in load_episodes(args.source, instructions="diverse", split="val")
        }
        captions |= {reflect(s) for s in captions}
    elif args.benchmark:
        captions = {reflect(e["instruction"]) for e in load_benchmark(args.source)["episodes"]}
    else:
        captions = {
            reflect(e.instruction)
            for template in ("goto", "diverse")
            for e in load_episodes(args.source, instructions=template, split="train")
        }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    model = load_umt5(args.wan, "cuda")
    vectors, _ = encode_umt5(sorted({clean(s) for s in captions}), *model, 64, False)
    vectors = {s: vectors[clean(s)] for s in sorted(captions)}
    save(vectors, args.output)
