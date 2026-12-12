"""Pair native-camera flights by seed and episode, pooling only within each tilt band."""

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

SEEDS = (30117, 30119, 30121, 30123)
BANDS = ("0-60", "0-65", "60-65", "65-70")
_CONTROLS = {
    "rate": {"rate", "rate10", "rate-multi"},
    "attitude": {"attitude", "attitude50", "attitude80", "attitude-multi"},
}
_PROTOCOL = (
    "camera",
    "actor",
    "height",
    "domain",
    "heading_jitter_deg",
    "blind",
    "batch",
    "episodes",
)


def _load(
    path: Path, seed: int, band: str, mode: str, expected: dict
) -> tuple[np.ndarray, np.ndarray]:
    m = json.loads((path / "metrics.json").read_text())
    if not re.fullmatch(r"\d+-\d+", band):
        raise ValueError(f"Invalid tilt band {band}")
    low, high = map(int, band.split("-"))
    if not 0 <= low <= high <= 90 or (seed, low, high) != (
        m["seed"],
        m["min_roll_deg"],
        m["max_roll_deg"],
    ):
        raise ValueError(f"Wrong seed or tilt range in {path}")
    key = tuple(m[k] for k in _PROTOCOL)
    if key != expected.setdefault("protocol", key) or m["camera"] != "mujoco":
        raise ValueError(f"Inconsistent evaluation protocol in {path}")
    if "rate_cap_rad_s" in m or "attitude_cap_deg" in m:
        raise ValueError(f"Unexpected clamped commands in {path}")
    identity = (m["control"], m["sha256"])
    if (
        m["control"] not in _CONTROLS[mode]
        or not re.fullmatch("[a-f0-9]{64}", m["sha256"])
        or expected.setdefault(mode, identity) != identity
    ):
        raise ValueError(f"Inconsistent control or checkpoint hash in {path}")
    with np.load(path / "episodes.npz", allow_pickle=False) as archive:
        roll, success = archive["roll"], archive["success"]
    n = m["episodes"]
    if (
        n <= 0
        or success.shape != (n,)
        or roll.shape != (n,)
        or success.dtype != np.bool_
        or m["success"] != success.sum()
        or m["rate"] != success.mean()
        or not np.isfinite(roll).all()
        or (np.abs(roll) < np.deg2rad(low) - 1e-6).any()
        or (np.abs(roll) > np.deg2rad(high) + 1e-6).any()
    ):
        raise ValueError(f"Invalid or incomplete episodes in {path}")
    return roll, success


def _stats(band: str, seed: int | str, rate: np.ndarray, att: np.ndarray) -> dict:
    n = len(rate)
    r, a = int(rate.sum()), int(att.sum())
    u, v = int((rate & ~att).sum()), int((att & ~rate).sum())
    # The exact McNemar test conditions on the discordant flights.
    row = dict(
        band=band,
        seed=seed,
        n=n,
        rate_success=r,
        att_success=a,
        rate_only=u,
        att_only=v,
        delta_pp=100 * (u - v) / n,
        p_exact=binomtest(u, u + v).pvalue if u + v else 1.0,
    )
    for prefix, k in (("rate", r), ("att", a)):
        ci = binomtest(k, n).proportion_ci(confidence_level=0.95, method="wilson")
        row[f"{prefix}_pct"] = 100 * k / n
        row[f"{prefix}_low_pct"] = 100 * ci.low
        row[f"{prefix}_high_pct"] = 100 * ci.high
    return row


def report(root: Path, seeds: list[int], bands: list[str]) -> list[dict]:
    """Check both arms before writing paired.csv. Rates and Wilson bounds are in percent."""
    if not seeds or len(set(seeds)) != len(seeds) or any(not 0 <= s < 2**32 for s in seeds):
        raise ValueError("Specify distinct 32-bit unsigned seeds")
    if not bands or len(set(bands)) != len(bands):
        raise ValueError("Specify distinct tilt bands")
    expected: dict = {}
    rows = []
    for band in bands:
        pairs = []
        for seed in seeds:
            base = root / str(seed)
            x, rate = _load(base / f"policy-{band}", seed, band, "rate", expected)
            y, att = _load(base / f"comparison-{band}", seed, band, "attitude", expected)
            if not np.array_equal(x, y):
                raise ValueError(f"Unpaired gate rolls for {seed} at {band}")
            pairs.append((rate, att))
            rows.append(_stats(band, seed, rate, att))
        # A seed is reused across bands, so no overall row is statistically appropriate.
        rows.append(_stats(band, "all", *np.concatenate(pairs, axis=1)))
    if expected["rate"][1] == expected["attitude"][1]:
        raise ValueError("Both control modes report the same checkpoint hash")
    for row in rows:
        row.update(rate_sha256=expected["rate"][1], att_sha256=expected["attitude"][1])
    with (root / "paired.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main() -> None:
    """Summarize all requested seeds for each paired rate and attitude comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--bands", nargs="+", default=list(BANDS))
    args = parser.parse_args()
    try:
        rows = report(args.root, args.seeds, args.bands)
    except (KeyError, OSError, ValueError) as exc:
        parser.error(str(exc))
    for row in rows:
        if row["seed"] == "all":
            print(
                "{band}° n={n} rate={rate_pct:.2f}% attitude={att_pct:.2f}% "
                "difference={delta_pp:+.2f} pp  exact McNemar p={p_exact:.4g}".format(**row)
            )
    print(args.root / "paired.csv")


if __name__ == "__main__":
    main()
