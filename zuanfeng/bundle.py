"""Package RGB experts by increasing first-frame tilt, or export one for training."""

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from . import deploy


def combine(models: Sequence[str | Path], thresholds: Sequence[float]) -> dict[str, np.ndarray]:
    """Load two to four RGB actors in order from the shallowest to the steepest interval."""
    if not 2 <= len(models) <= 4 or len(thresholds) != len(models) - 1:
        raise ValueError("Provide two to four models and exactly N-1 angle thresholds")
    params = {"thresholds": np.asarray(thresholds, np.float32)}
    for i, model in enumerate(models):
        actor = deploy._load(model)
        if "thresholds" in actor:
            raise ValueError("Extract individual experts before combining bundles")
        params.update({f"expert{i}_{name}": value for name, value in actor.items()})
    deploy.validate_bundle(params)
    return params


def extract(model: str | Path, index: int) -> dict[str, np.ndarray]:
    """Return the original single actor for a zero-based routing interval."""
    params = deploy._load(model)
    if "thresholds" not in params:
        raise ValueError("Extraction requires an RGB bundle")
    actors = deploy.experts(params)
    if not 0 <= index < len(actors):
        raise ValueError(f"Expert index must be in [0, {len(actors) - 1}]")
    return actors[index]


def main() -> None:
    """Create a self-contained NPZ, retaining each expert's physical output scale."""
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--models", type=Path, nargs="+", help="Single actors in angle order")
    source.add_argument("--extract", type=Path, help="Existing bundle to extract from")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--thresholds", type=float, nargs="+", help="Angle cuts in degrees")
    parser.add_argument("--index", type=int, help="Zero-based expert index for extraction")
    args = parser.parse_args()
    try:
        if args.extract is not None:
            if args.index is None or args.thresholds is not None:
                parser.error("--extract requires --index and does not use --thresholds")
            params = extract(args.extract, args.index)
            head = deploy.head_name(params)
            kind = next(k for k, v in deploy.HEADS.items() if v == head)
        else:
            if args.thresholds is None or args.index is not None:
                parser.error("--models requires --thresholds and does not use --index")
            params = combine(args.models, args.thresholds)
            kind = "rgb_multi"
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as stream:
        np.savez(stream, kind=kind, **params)
    print(f"{args.output} ({deploy.control_name(params)})")


if __name__ == "__main__":
    main()
