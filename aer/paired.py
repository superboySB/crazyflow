"""Compare matched policies using paired room bootstrap intervals, in percentage points."""

import argparse
import json
from pathlib import Path

import numpy as np

SEED, DRAWS = 231, 10_000
FIELDS = ("scene", "initial", "goal", "instruction", "command", "blocked")


def _index(paths: list[Path]) -> tuple[dict, str | None]:
    """Pair by split, layout and mode even when shell globs have different order."""
    index = {}
    checkpoints = set()
    for path in paths:
        sidecar = path.with_suffix(".json")
        if not sidecar.exists() and len(paths) == 1:
            return {(None, None, None): path}, None
        meta = json.loads(sidecar.read_text())
        key = meta["split"], meta["layout"], meta["mode"]
        if key in index:
            raise ValueError(f"Repeated evaluation condition {key}")
        index[key] = path
        checkpoints.add(meta["sha256"])
    if len(checkpoints) != 1 or len({key[0] for key in index}) != 1:
        raise ValueError("Each group must contain one split and one checkpoint")
    return index, checkpoints.pop()


def _load(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        data = {key: archive[key] for key in (*FIELDS, "outcome")}
    n = len(data["outcome"])
    if (
        n < 2
        or n % 2
        or data["scene"].shape not in ((n, 18), (n, 23), (n, 28))
        or data["initial"].shape != (n, 12)
        or data["goal"].shape != (n, 3)
        or any(data[key].shape != (n,) for key in ("instruction", "command", "blocked", "outcome"))
        or not np.isin(data["outcome"], list("SCFT")).all()
    ):
        raise ValueError(f"Invalid evaluation archive {path}")
    for key in ("scene", "initial"):
        if not np.array_equal(data[key][::2], data[key][1::2]):
            raise ValueError(f"Unpaired {key} in {path}")
    if len(np.unique(data["scene"][::2], axis=0)) != n // 2:
        raise ValueError(f"Repeated room in {path}")
    ids = data["instruction"]
    if (ids[::2] % 2).any() or not np.array_equal(ids[::2] + 1, ids[1::2]):
        raise ValueError(f"Expected paired red/blue instructions in {path}")
    return data


def compare(a: list[Path], b: list[Path]) -> dict:
    """Resample whole rooms, retaining both commands and every condition in each draw."""
    left, sha_a = _index(a)
    right, sha_b = _index(b)
    if left.keys() != right.keys():
        raise ValueError("Mismatched evaluation conditions")
    baseline = None
    outcomes = []
    for key in sorted(left):
        one, two = _load(left[key]), _load(right[key])
        for field in FIELDS:
            if not np.array_equal(one[field], two[field]):
                raise ValueError(f"Mismatched {field} for {key}")
        # Parallel and slalom differ only in the side occupied by cabinet two.
        scene = one["scene"].copy()
        if key[1] in ("parallel", "routes"):
            if scene.shape[1] != 23:
                raise ValueError(f"Expected two cabinets for {key}")
            mask = slice(None) if key[1] == "parallel" else np.arange(len(scene)) // 2 % 2 == 1
            scene[mask, 19] *= -1
        identity = (scene, one["initial"], one["goal"], one["instruction"])
        if baseline is None:
            baseline = identity
        elif any(not np.array_equal(x, y) for x, y in zip(identity, baseline, strict=True)):
            raise ValueError("Conditions must use the same rooms in the same order")
        outcomes.append((one["outcome"], two["outcome"]))

    # [policy, room, condition x command] retains paired observations throughout.
    first, second = np.stack(outcomes, axis=-1).reshape(2, -1, 2 * len(outcomes))
    rooms = len(first)
    result = dict(
        split=next(iter(left))[0],
        sha256_a=sha_a,
        sha256_b=sha_b,
        conditions=[dict(layout=layout, mode=mode) for _, layout, mode in sorted(left)],
        rooms=rooms,
        episodes_per_policy=first.size,
        bootstrap=dict(unit="room", method="percentile", draws=DRAWS, seed=SEED, direction="a-b"),
        only_a_success=int(((first == "S") & (second != "S")).sum()),
        only_b_success=int(((second == "S") & (first != "S")).sum()),
        all_success_rooms_a=int((first == "S").all(1).sum()),
        all_success_rooms_b=int((second == "S").all(1).sum()),
    )
    codes = np.array(["S", "C"])
    x, y = [(v[:, :, None] == codes).mean(1) * 100 for v in (first, second)]
    delta = x - y
    rng = np.random.default_rng(SEED)
    samples = np.empty((DRAWS, 2))
    for offset in range(0, DRAWS, 256):
        chunk = samples[offset : offset + 256]
        chunk[:] = delta[rng.integers(rooms, size=(len(chunk), rooms))].mean(1)
    ci = np.percentile(samples, [2.5, 97.5], axis=0)
    for i, metric in enumerate(("success", "collision")):
        result[metric] = dict(
            a_pct=float(x[:, i].mean()),
            b_pct=float(y[:, i].mean()),
            delta_pp=float(delta[:, i].mean()),
            ci95_pp=ci[:, i].tolist(),
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", type=Path, nargs="+", required=True)
    parser.add_argument("--b", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    payload = json.dumps(compare(args.a, args.b), indent=2)
    if args.out:
        if (
            args.out.resolve() in {p.with_suffix(".json").resolve() for p in args.a + args.b}
            or args.out.suffix != ".json"
        ):
            parser.error("--out must be a separate JSON file")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload + "\n")
    print(payload)
