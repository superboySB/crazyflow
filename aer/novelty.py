"""Audit held-out geometry against the actual flight and action-fork archives."""

from __future__ import annotations

import argparse
import hashlib
import json
from itertools import permutations
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from aer.holdout import CONTROLS, COUNT, LAYOUTS, SEED, sample
from aer.task import contact, obstruction

TRAIN = {"reach": 20, "double": 16, "routes": 16, "paired/loft": 10, "exitbank": 6}


def digest(*arrays: np.ndarray) -> str:
    """Content fingerprint independent of compression or filesystem timestamps."""
    h = hashlib.sha256()
    for a in arrays:
        h.update(str((a.shape, a.dtype.str)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def footprints(rooms: np.ndarray) -> np.ndarray:
    """Ordered x/y box edges only. Ignore room finishes, colour, doors and heights."""
    boxes = np.stack([rooms[:, j : j + 5] for j in (8, *range(18, rooms.shape[1], 5))], 1)
    if not np.all(boxes[..., 4] > 0):
        raise ValueError("Footprints require active obstacles")
    x, y, a, b, _ = boxes.transpose(2, 0, 1).astype(float)
    return np.stack([x - a, x + a, y - b, y + b], axis=2)


def variants(boxes: np.ndarray) -> np.ndarray:
    """Allow any cabinet order and a global reflection about the room centreline."""
    mirrored = boxes.copy()
    mirrored[:, :, 2:] = -boxes[:, :, [3, 2]]
    return np.concatenate(
        [
            b[:, order, :].reshape(len(b), -1)
            for order in permutations(range(boxes.shape[1]))
            for b in (boxes, mirrored)
        ]
    )


def collect(data: Path) -> tuple[dict, dict]:
    """Require the complete curriculum. Match all branch endpoints to their source bank."""
    sources = {}
    sets = {"train": {}, "validation": {}}
    for name, batches in TRAIN.items():
        folder = data / name
        files = sorted(folder.glob("train-*.npz"))
        if [x.name for x in files] != [f"train-{i:03d}.npz" for i in range(batches)]:
            raise ValueError(f"Incomplete or mixed training bank: {name}")
        for split, paths in (("train", files), ("validation", [folder / "validation.npz"])):
            if name == "paired/loft" and split == "validation":
                continue
            scenes = []
            count = np.zeros(16, dtype=np.int64)
            content = hashlib.sha256()
            for path in paths:
                with np.load(path, allow_pickle=False) as f:
                    room = f["scene"]
                    instructions = f["instruction"]
                    if (
                        instructions.shape != (len(room),)
                        or not np.isin(instructions, np.arange(12)).all()
                    ):
                        raise ValueError(f"Invalid or reserved instruction: {path}")
                    count += np.bincount(instructions, minlength=16)
                    content.update(digest(room, instructions, f["trajectory"]).encode())
                if (
                    room.dtype != np.float32
                    or room.shape[1] not in (18, 23)
                    or not len(room)
                    or not np.isfinite(room).all()
                ):
                    raise ValueError(f"Invalid scene array: {path}")
                scenes.append(room)
            raw = np.concatenate(scenes)
            unique = np.unique(raw, axis=0)
            sets[split][name] = unique
            record = dict(
                archives=len(paths),
                examples=len(raw),
                unique=len(unique),
                sha256=digest(raw),
                instructions=count.tolist(),
                demonstrations_sha256=content.hexdigest(),
            )
            if name in ("reach", "double", "routes"):
                with np.load(folder / f"forks-{split}.npz", allow_pickle=False) as f:
                    forks = f["scene"]
                    record["transitions_sha256"] = digest(*(f[k] for k in sorted(f.files)))
                if not len(forks) or set(map(bytes, forks)) - set(map(bytes, unique)):
                    raise ValueError(f"Unaccounted action-fork rooms in {name} {split}")
                record.update(forks=len(forks), fork_sha256=digest(forks))
            sources[f"{split}/{name}"] = record
    return sets, sources


def audit(data: Path) -> dict:
    """Fail on overlap, including any novel family less than 20 cm from seen footprints."""
    groups, sources = collect(data)
    keys = {k: set().union(*(set(map(bytes, x)) for x in v.values())) for k, v in groups.items()}
    if keys["train"] & keys["validation"]:
        raise ValueError("Training and validation rooms overlap")
    trees = {}
    for split, banks in groups.items():
        for n in (1, 2):
            rooms = np.concatenate([x for x in banks.values() if x.shape[1] == 18 + 5 * (n - 1)])
            active = rooms[:, 12] > 0
            if n == 2 and not np.all(rooms[:, 22] > 0):
                raise ValueError("Unexpected inactive second cabinet")
            trees[split, n] = cKDTree(variants(footprints(rooms[active])))
    result = dict(
        seed=SEED,
        episodes_per_layout=COUNT,
        sources=sources,
        unique_train=len(keys["train"]),
        unique_validation=len(keys["validation"]),
        overlap_train_validation=0,
        shared_double_routes={
            split: len(set(map(bytes, banks["double"])) & set(map(bytes, banks["routes"])))
            for split, banks in groups.items()
        },
        layouts={},
    )
    all_rooms = set()
    for label in LAYOUTS + CONTROLS:
        cases = sample(COUNT, label)
        room, init, goal, command = cases
        np.testing.assert_array_equal(room[::2], room[1::2])
        np.testing.assert_array_equal(init[::2], init[1::2])
        np.testing.assert_array_equal(command[::2] ^ 1, command[1::2])
        if contact(room, np.stack((init[:, :3], goal))).any():
            raise ValueError(f"Invalid start or goal: {label}")
        boxes = footprints(room[::2])
        n = boxes.shape[1]
        rows = set(map(bytes, room[::2]))
        if len(rows) != COUNT // 2 or rows & all_rooms:
            raise ValueError(f"Repeated room: {label}")
        all_rooms |= rows
        item = dict(
            rooms=len(rows),
            sha256=digest(*cases),
            obstacles=n,
            blocked_paths=int(obstruction(room, init, goal).sum()),
        )
        for split in groups:
            tree = trees.get((split, n))
            distance = None
            close = 0
            if tree is not None:
                gap = tree.query(boxes.reshape(len(boxes), -1), p=np.inf)[0]
                distance = float(gap.min())
                close = int((gap <= 0.20).sum())
                if gap.min() <= 1e-6 or (label in LAYOUTS and close):
                    raise ValueError(
                        f"Repeated or near-duplicate plan: {label} {split} {gap.min()}"
                    )
            overlap = len(rows & keys[split])
            if overlap:
                raise ValueError(f"Duplicate scene in {label} and {split}")
            item[split] = dict(overlap=overlap, within_20cm=close, nearest_edges_m=distance)
        result["layouts"][label] = item
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    report = audit(a.data)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["layouts"], indent=2))
