"""Bundle one learned corrector with its frozen specialist, using just the standard library."""

import argparse
import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def pack(correction, output):
    source = Path("assets/comparison.npz")
    if (
        hashlib.sha256(source.read_bytes()).hexdigest()
        != "9703982a669664c78f0e44ca8bd1d3b99510fabe2826fadcc63d1c803899d093"
    ):
        raise ValueError("Expected comparison.npz from 150ad40")
    output.parent.mkdir(parents=True, exist_ok=True)
    with (
        ZipFile(source) as actors,
        ZipFile(correction) as model,
        ZipFile(output, "x", compression=ZIP_DEFLATED) as target,
    ):
        for k in actors.namelist():
            if k.startswith("expert3_"):
                target.writestr(k.removeprefix("expert3_"), actors.read(k))
        assert set(model.namelist()) == {
            name + ".npy" for name in ["mean", "scale", "w0", "w1", "w2", "b0", "b1", "b2"]
        }
        for k in model.namelist():
            target.writestr(k, model.read(k))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("correction", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    pack(args.correction, args.output)
