"""Generate a self-contained browser for paired Crazyflow test outcomes."""

import argparse
import json
from pathlib import Path

import numpy as np


def snapshot(root: Path) -> str:
    """Encode each distinct policy set once, with four failure bits per episode."""
    scores = json.loads((root / "scores.json").read_text(encoding="utf-8"))
    seeds, n = scores["seeds"], scores["n"]
    if not seeds or len(set(seeds)) != len(seeds) or n < 1:
        raise ValueError("Expected unique training seeds and at least one episode")
    groups, masks = {}, {}
    flags = ("pair", "obstacle", "bounds", "reached")
    with np.load(root / "outcomes.npz", allow_pickle=False) as data:
        suites = data["suites"].tolist()
        shape = (len(seeds), len(suites), n)
        if data["seeds"].tolist() != seeds or suites != ["jitter", "wind", "stress"]:
            raise ValueError("Mismatched seed or scenario order")
        for budget, methods in scores["groups"].items():
            if len(methods) < 2:
                continue
            groups[budget] = {}
            for method, choice in methods.items():
                key = choice["id"]
                if len(choice["steps"]) != len(seeds):
                    raise ValueError(f"Expected one checkpoint per seed for {key}")
                if key not in masks:
                    bits = [data[f"{key}__{name}"] for name in flags]
                    if any(f.shape != shape or f.dtype != bool for f in bits):
                        raise ValueError(f"Invalid episode flags for {key}")
                    bits[-1] = ~bits[-1]
                    codes = sum(f.astype(np.uint8) << i for i, f in enumerate(bits))
                    if not np.array_equal(codes == 0, data[f"{key}__success"]):
                        raise ValueError(f"Inconsistent failure causes for {key}")
                    masks[key] = codes
                ok = masks[key] == 0
                summary = scores["results"][budget][method]
                totals = [summary["failures"][k] for k in flags[:3]] + [summary["incomplete"]]
                if (
                    not np.array_equal(ok.sum((0, 2)), summary["counts"])
                    or not np.allclose(ok.mean((1, 2)), summary["rates"], rtol=0, atol=1e-12)
                    or any(
                        np.count_nonzero(masks[key] & (1 << i)) != v for i, v in enumerate(totals)
                    )
                ):
                    raise ValueError(f"Result mismatch for {budget}/{method}")
                groups[budget][method] = {k: choice[k] for k in ("id", "steps", "last")}
    if not groups:
        raise ValueError("Expected at least two methods for a paired comparison")
    # One hex digit encodes all four flags. Flatten in seed, suite, episode order.
    alphabet = np.frombuffer(b"0123456789abcdef", dtype="S1")
    codes = {key: alphabet[mask].tobytes().decode("ascii") for key, mask in masks.items()}
    payload = dict(n=n, seeds=seeds, suites=suites, groups=groups, codes=codes)
    return json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")


def main() -> None:
    """Embed the compact snapshot in a standalone HTML file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, default=Path("docs/super/release"))
    parser.add_argument("--out", type=Path, default=Path("outputs/super/paired.html"))
    args = parser.parse_args()
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    page = template.replace("__SNAPSHOT__", snapshot(args.release))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(page, encoding="utf-8")
    print(args.out)


if __name__ == "__main__":
    main()
