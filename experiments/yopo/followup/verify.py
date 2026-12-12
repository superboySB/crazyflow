"""Check the official bridge gradient route, frozen planner, and cross-policy pairing."""

import argparse
import hashlib
import inspect
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from official import MLP, SOURCE, Auxiliary, CanonicalCapacityMatching, SIGReg


def gradient_check() -> dict:
    """The bridge changes the gradient of H while leaving the projector gradient untouched."""
    rng = np.random.default_rng(713)
    h = 5.0 + 0.5 * rng.standard_normal((8, 3, 5, 64), dtype=np.float32)
    target = rng.standard_normal(h.shape, dtype=np.float32)
    base = Auxiliary(711, "predict")
    base_grad, _ = base.step(h, target)
    sadl = Auxiliary(711, "sadl")
    bridge_grad, stats = sadl.step(h, target)
    difference = np.linalg.norm(base_grad - bridge_grad)
    deltas = []
    for layer in ("project", "predict"):
        a, b = getattr(base, layer), getattr(sadl, layer)
        deltas.append(
            max(
                float((x.grad - y.grad).abs().max())
                for x, y in zip(a.parameters(), b.parameters(), strict=True)
            )
        )

    def injected(x: jax.Array) -> jax.Array:
        return jnp.sum((x - jax.lax.stop_gradient(x)) * jax.lax.stop_gradient(bridge_grad))

    error = float(np.abs(np.asarray(jax.grad(injected)(h)) - bridge_grad).max())
    off_grad, _ = Auxiliary(711, "task").step(h, target)
    if not (difference > 0 and max(deltas) == 0 and error == 0 and not np.count_nonzero(off_grad)):
        raise RuntimeError("Gradient path check failed")
    return dict(
        bridge_gradient_norm=float(difference),
        max_projector_gradient_change=deltas[0],
        max_prediction_gradient_change=deltas[1],
        jax_transfer_error=error,
        task_only_norm=float(np.linalg.norm(off_grad)),
        active=stats["bridge_active"],
    )


def main() -> None:
    """Check every deployed artifact, with independent hashing of the training target."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("outputs/yopo-official"))
    args = parser.parse_args()
    report = gradient_check()
    location = {c.__name__: inspect.getfile(c) for c in (MLP, SIGReg, CanonicalCapacityMatching)}
    if any(not p.startswith("/author/src/model/") for p in location.values()):
        raise RuntimeError("Expected source import from the official checkout")
    report["source_paths"] = location
    with np.load(SOURCE) as data:
        source = dict(data)
    changed = {}
    files = {"source": SOURCE, **{p.stem: p for p in args.models.glob("*.npz")}}
    for label, path in files.items():
        if label == "source":
            continue
        with np.load(path) as model:
            if set(model) != set(source):
                raise RuntimeError("Unexpected model structure")
            deltas = [k for k in source if not np.array_equal(model[k], source[k])]
        if not deltas or any(
            not k.startswith("image_backbone.") or not k.endswith((".weight", ".bias"))
            for k in deltas
        ):
            raise RuntimeError("Missing visual update or modified task head")
        changed[label] = len(deltas)
    hashes = {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in files.items()}
    if len(changed) != 9 or len(set(hashes.values())) != 10:
        raise RuntimeError("Expected three distinct groups with three seeds plus reference")
    maps = set()
    for path in sorted(args.models.glob("flight-*.json")):
        record = json.loads(path.read_text())
        if hashes != record["sha256"] or len(record["rows"]) != record["episodes"]:
            raise RuntimeError("Weights differ or evaluation incomplete")
        for row in record["rows"]:
            r = row["results"]
            if set(r) != set(files) or len({v["initial_sha256"] for v in r.values()}) != 1:
                raise RuntimeError("Unpaired start")
            if row["map_sha256"] in maps:
                raise RuntimeError("Repeated map")
            maps.add(row["map_sha256"])
    print(
        json.dumps(dict(**report, updated_visual_tensors=changed, unique_maps=len(maps)), indent=2)
    )


if __name__ == "__main__":
    main()
