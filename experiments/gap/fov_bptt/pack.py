"""Pack native RGB results after checking that all arms share the same scenes and first frames."""

import argparse
from pathlib import Path

import numpy as np

SHARED = ("key", "index", "initial", "roll", "first", "q0")
FIELDS = ("success", "margin", "passed", "collision", "grounded")


def load_policy_rows(path: Path, tag: str) -> dict:
    """Read a single policy in either raw or packed format."""
    if path.is_dir():
        with np.load(path / f"{tag}.npz") as f:
            return dict(f)
    with np.load(path) as f:
        (i,) = np.flatnonzero(f["tags"] == tag)
        row = {name: f[name][i] for name in (*FIELDS, "sha256")}
        row.update({name: f[name] for name in SHARED})
        return row


def pack(paths: list[Path]) -> dict:
    """Join contiguous shards in order and keep one copy of the shared inputs."""
    tags = sorted(f.stem for f in paths[0].glob("*.npz"))
    assert "initial" in tags
    assert all(tags == sorted(f.stem for f in folder.glob("*.npz")) for folder in paths[1:])
    shared = {}
    outcomes = {name: [] for name in FIELDS}
    hashes = []
    for tag in tags:
        shards = [load_policy_rows(path, tag) for path in paths]
        (digest,) = {str(data["sha256"]) for data in shards}
        hashes.append(digest)
        for name in (*SHARED, *FIELDS):
            value = np.concatenate([data[name] for data in shards])
            if name in SHARED:
                np.testing.assert_array_equal(shared.setdefault(name, value), value)
            else:
                outcomes[name].append(value)
    np.testing.assert_array_equal(shared["key"], np.repeat(np.arange(946801, 946865), 16))
    assert len(tags) == len(set(hashes))
    return dict(
        tags=np.asarray(tags),
        sha256=np.asarray(hashes),
        **shared,
        **{k: np.stack(rows) for k, rows in outcomes.items()},
    )


def main() -> None:
    """Write one compact archive for the native paired evaluation."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    data = pack(args.paths)
    with args.out.open("xb") as out:
        np.savez_compressed(out, **data)
    print(
        "Native success counts",
        dict(zip(data["tags"].tolist(), data["success"].sum(1).tolist(), strict=True)),
    )


if __name__ == "__main__":
    main()
