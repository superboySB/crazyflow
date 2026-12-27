"""Optional upstream cross-check. Invoked in an isolated CPU container by reference.sh."""

import argparse
import hashlib
import io
import json
import re
import sys
import tarfile
import tempfile
from pathlib import Path
from urllib.request import urlopen

import h5py
import jax
import jax.numpy as jnp
import numpy as np
from scipy.spatial.transform import Rotation

from . import load_weights, policy, reset, step
from .weights import CHECKPOINT_SHA256, LAYERS, TENSOR_SHA256, export

SOURCES = {
    "python": (
        "https://files.pythonhosted.org/packages/e9/22/3540587c6aa3e43b47e2cce00611b3521c03a7603874d977112f128552cf/foundation_policy-1.0.1.tar.gz",
        "6edd925757873a69beb9808678fa3cf9a474652fda6873146c45441d1fc208d4",
    ),
    "header": (
        "https://raw.githubusercontent.com/rl-tools/foundation-policy-blob/7ed9794865fec7d93ed864013c5c09d6757ef76b/checkpoint.h",
        "4d53ea19b19f4682282dfc2ebb8f1538a30323e0298cca31ba9d386b6a9960b1",
    ),
    "px4": (
        "https://raw.githubusercontent.com/rl-tools/px4-blob/bc6683a9a2cff29bede2add18c0d7e3ac0cc9c27/policy.tar",
        "5327c83dc57f094ca1977a2533ebce318645be010e16b9354c96c337cd5c278b",
    ),
}


def fetch(name):
    url, digest = SOURCES[name]
    with urlopen(url, timeout=45) as stream:
        payload = stream.read()
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError(f"Checksum mismatch for {name}")
    return payload


def source(folder):
    # Select only two known data members, after verifying the whole Python distribution.
    pkg = folder / "foundation_policy"
    (pkg / "blob").mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(fetch("python"))) as archive:
        for name in ("__init__.py", "blob/checkpoint.h5"):
            data = archive.extractfile("foundation_policy-1.0.1/foundation_policy/" + name)
            (pkg / name).write_bytes(data.read())
    sys.path.insert(0, str(folder))
    import foundation_policy

    if Path(foundation_policy.__file__).parent != pkg:
        raise ImportError("Expected the pinned upstream Python source")
    return foundation_policy.Raptor(), pkg / "blob" / "checkpoint.h5"


def vectors(path, p):
    with h5py.File(path) as h5:
        fixture = {"h5_input": h5["example/input"][()], "h5_output": h5["example/output"][()]}
    # Check the old rl-tools header as bytes, with no C++ ABI or object layout assumptions.
    matches = re.findall(rb"unsigned char memory\[\] = \{([0-9, ]+)\}", fetch("header"))
    blocks = [bytes(map(int, literal.split(b","))) for literal in matches]
    if len(blocks) != len(LAYERS) + 2:
        raise ValueError("Unexpected C++ export")
    with tarfile.open(fileobj=io.BytesIO(fetch("px4"))) as archive:
        for i, (name, (key, _)) in enumerate(LAYERS.items()):
            data = archive.extractfile(f"actor/layers/{key}/parameters/data").read()
            if data != blocks[i] or data != np.asarray(p[name], dtype="<f4").tobytes():
                raise ValueError(f"Different parameters for {name}")
        for i, (name, size) in enumerate((("input", 22), ("output", 4))):
            data = archive.extractfile(f"example/{name}/data").read()
            if data != blocks[len(LAYERS) + i]:
                raise ValueError(f"Different self-test {name}")
            fixture["px4_" + name] = np.frombuffer(data, dtype="<f4").reshape(500, 2, size)
    return fixture


def difference(actual, expected, threshold=1e-5):
    delta = np.abs(np.asarray(actual) - np.asarray(expected))
    if not np.isfinite(delta).all() or delta.max() > threshold:
        raise ValueError(f"Maximum absolute error {delta.max()} exceeds {threshold}")
    return dict(maximum=float(delta.max()), mean=float(delta.mean()))


def compare(model, p, x, expected):
    model.reset()
    states, actions = [], []
    for obs in x:
        actions.append(model.evaluate_step(obs))
        states.append(model.layers[1].state.copy())
    actions = np.stack(actions)
    model.reset()
    independent = model.evaluate_step(x.reshape(-1, 22)).reshape(expected.shape)

    def tick(h, obs):
        h, raw = policy(p, h, obs)
        return h, (h, raw)

    _, (hidden, raw) = jax.lax.scan(tick, reset(p, (x.shape[1],)).hidden, jnp.asarray(x))
    return dict(
        steps=x.shape[0],
        batch=x.shape[1],
        outputs=expected.size,
        numpy_vs_stored=difference(actions, expected),
        jax_vs_stored=difference(raw, expected),
        jax_vs_numpy=difference(raw, actions),
        jax_hidden_vs_numpy=difference(hidden, states),
        reset_each_tick_mae=float(np.abs(independent - expected).mean()),
        raw_min=float(actions.min()),
        raw_max=float(actions.max()),
        outside_unit_interval=int(np.count_nonzero(np.abs(actions) > 1)),
    )


def clock_check(model, p, ratio, clipped):
    """Cross-check equal-time intermediate calls with a separate NumPy executor."""
    rng = np.random.default_rng(526)
    times, batch = 100, 16

    def sample(scale):
        return rng.normal(0, scale, (times, batch, 3)).astype(np.float32)

    pos, vel, rates = sample(0.7), sample(1.2), sample(3.0)
    goal, speed = sample(0.3), sample(0.4)
    rot = Rotation.from_rotvec(sample(0.4).reshape(-1, 3)).as_matrix()
    rot = rot.astype(np.float32).reshape(times, batch, 3, 3)
    yaw = rng.uniform(-np.pi, np.pi, (times, batch)).astype(np.float32)
    inv = Rotation.from_euler("z", -yaw.reshape(-1, 1)).as_matrix().astype(np.float32)
    inv = inv.reshape(times, batch, 3, 3)
    dp = np.clip(np.einsum("tbij,tbj->tbi", inv, pos - goal), -0.5, 0.5)
    dv = np.clip(np.einsum("tbij,tbj->tbi", inv, vel - speed), -1, 1)
    head = np.concatenate((dp, (inv @ rot).reshape(times, batch, 9), dv, rates), axis=-1)
    model.reset()
    buffer = [np.zeros((batch, 4), np.float32)]
    values, memories, histories = [], [], []
    gru = model.layers[1]
    for t, obs in enumerate(head):
        average = np.mean(buffer, axis=0)
        histories.append(average)
        main_state = gru.state
        raw = model.evaluate_step(np.concatenate((obs, average), axis=-1))
        if t % ratio:
            gru.state = main_state
        else:
            buffer = []
        values.append(raw)
        memories.append(gru.state.copy())
        buffer.append(np.clip(raw, -1, 1) if clipped else raw)

    def advance(state, item):
        state, a = step(p, state, *item, ratio=ratio, clip_history=clipped)
        return state, (a, state.hidden, state.history)

    _, (a, h, hist) = jax.lax.scan(
        advance, reset(p, (batch,)), (pos, rot, vel, rates, goal, speed, yaw)
    )
    return dict(
        ratio=ratio,
        steps=times,
        batch=batch,
        clipped_history=clipped,
        raw=difference(a, values, 5e-6),
        hidden=difference(h, memories, 5e-6),
        history=difference(hist, histories, 5e-6),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    out = parser.parse_args().output
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        model, path = source(Path(folder))
        dest = out / "raptor.npz"
        export(path, dest)
        p = load_weights(dest)
        for key, v in load_weights().items():
            np.testing.assert_array_equal(p[key], v)
        fixture = vectors(path, p)
        np.savez_compressed(out / "vectors.npz", **fixture)
        report = dict(
            checkpoint_sha256=CHECKPOINT_SHA256,
            tensor_sha256=TENSOR_SHA256,
            source_sha256={name: item[1] for name, item in SOURCES.items()},
            reference="foundation-policy==1.0.1",
            backend=jax.default_backend(),
            jax=jax.__version__,
            numpy=np.__version__,
            parameters=sum(v.size for v in p.values()),
            hdf5=compare(model, p, fixture["h5_input"], fixture["h5_output"]),
            px4=compare(model, p, fixture["px4_input"], fixture["px4_output"]),
            clock=[
                clock_check(model, p, r, c)
                for r, c in ((1, True), (1, False), (4, True), (5, True))
            ],
        )
    data = json.dumps(report, indent=2, allow_nan=False)
    print(data)
    (out / "parity.json").write_text(data + "\n")


if __name__ == "__main__":
    main()
