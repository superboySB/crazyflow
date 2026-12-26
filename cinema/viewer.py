"""Build a self-contained browser replay directly from Crazyflow evaluation episodes."""

import argparse
import base64
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

HFOV, VFOV = 100.0, 76.0
HEIGHT = 3.0


def visibility(
    x: np.ndarray, target: np.ndarray, obstacles: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Test point visibility in a +X camera and line of sight to finite vertical cylinders."""
    start = x[:, :3].astype(float)
    ray = target - start
    forward, left, up = Rotation.from_quat(x[:, 3:7]).apply(ray, inverse=True).T
    tx, ty = np.tan(np.deg2rad([HFOV, VFOV]) / 2)
    in_view = (forward > 0) & (abs(left) <= forward * tx) & (abs(up) <= forward * ty)
    # Intersect the ray segment first with the pillar height slab, then with each disk.
    h, dz = start[:, 2], ray[:, 2]
    a, b = -h / np.where(dz == 0, 1, dz), (HEIGHT - h) / np.where(dz == 0, 1, dz)
    lo = np.where(dz == 0, 0, np.maximum(0, np.minimum(a, b)))
    hi = np.where(dz == 0, 1, np.minimum(1, np.maximum(a, b)))
    slab = (lo <= hi) & ((dz != 0) | ((h >= 0) & (h <= HEIGHT)))
    blocked = np.zeros(len(x), dtype=bool)
    xy = ray[:, :2]
    length2 = np.sum(xy**2, axis=1)
    for cx, cy, radius in obstacles:
        if radius <= 0:  # Empty slots in a padded obstacle batch.
            continue
        delta = np.array([cx, cy]) - start[:, :2]
        projection = np.sum(xy * delta, axis=1) / np.maximum(length2, 1e-16)
        closest = np.clip(projection, lo, hi)[:, None] * xy
        blocked |= slab & (np.sum((delta - closest) ** 2, axis=1) <= radius**2)
    return in_view, blocked


def read_flight(path: Path) -> dict:
    """Validate one NPZ, remove terminal padding, and compute visibility on all valid frames."""
    with np.load(path, allow_pickle=False) as data:
        valid = data["valid"]
        n = int(np.count_nonzero(valid))
        if valid.ndim != 1 or n == 0 or not valid[:n].all():
            raise ValueError(f"{path}: valid must start with a nonempty contiguous prefix")
        arrays = []
        fields = [("x", 17), ("u", 4), ("target", 3)]
        has_ref = "ref" in data
        if has_ref:
            fields.append(("ref", 3))
        for key, size in fields:
            array = data[key]
            if key == "u" and len(valid) > 1 and array.shape == (len(valid) - 1, size):
                # The terminal state has no next command. Hold the last command for display.
                array = np.concatenate((array, array[-1:]))
            if array.shape != (len(valid), size) or not np.isfinite(array[:n]).all():
                raise ValueError(f"{path}: expected finite {key} with shape ({len(valid)}, {size})")
            arrays.append(array[:n])
        x, _, target = arrays[:3]
        obs = data["obstacles"]
        if (
            obs.ndim != 2
            or obs.shape[1] != 3
            or not np.isfinite(obs).all()
            or (obs[:, 2] < 0).any()
        ):
            raise ValueError(f"{path}: obstacles must be finite [N,3] with nonnegative radii")
        obs = obs[obs[:, 2] > 0]
        dt = float(data["dt"].item())
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError(f"{path}: invalid sampling time")
        inside, blocked = visibility(x, target, obs)
        frames = np.column_stack([*arrays, inside, blocked]).astype("<f4")
        clearance = None
        if "gap" in data:
            gap = data["gap"][:n]
            if gap.shape != (n,) or not np.isfinite(gap).all():
                raise ValueError(f"{path}: expected one finite clearance per valid frame")
            clearance = {"step": int(gap.argmin()), "meters": float(gap.min())}
        return {
            "has_ref": has_ref,
            "policy": str(data["policy"].item()) if "policy" in data else "",
            "clearance": clearance,
            "control": bool(data["control"].item()) if "control" in data else False,
            "style": str(data["style"].item()),
            "seed": int(data["seed"].item()),
            "episode": int(data["episode"].item()),
            "label": str(data["label"].item()) if "label" in data else "",
            "dt": dt,
            "trimmed": n < len(valid),
            "obstacles": obs.tolist(),
            "frames": frames,
        }


def episode(path: Path) -> dict:
    """Encode little-endian float32 data in a portable ASCII payload."""
    flight = read_flight(path)
    flight["frames"] = base64.b64encode(flight["frames"]).decode("ascii")
    return flight


def build(paths: list[Path], out: Path) -> None:
    """Embed all episodes and rendering code into one offline HTML file."""
    if not paths:
        raise ValueError("No flights supplied")
    if out.suffix.lower() != ".html":
        raise ValueError("Use --out file.html")
    payload = {
        "flights": [episode(path) for path in paths],
        "hfov": HFOV,
        "vfov": VFOV,
        "height": HEIGHT,
    }
    js = json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(template.replace("/*__REPLAY__*/", js), encoding="utf-8")


def main() -> None:
    """Export the supplied episodes in command-line order."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episodes", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, default=Path("reports/flight.html"))
    args = parser.parse_args()
    build(args.episodes, args.out)
    print(f"{len(args.episodes)} flights → {args.out}")


if __name__ == "__main__":
    main()
