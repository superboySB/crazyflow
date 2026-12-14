"""Audit sampled geometry, policy targets and split isolation in a set of NPZ exports."""

import argparse

import numpy as np


def verify(path: str, seen: set[int]) -> None:
    """Check one split for seed reuse, valid geometry and consistent thrust."""
    with np.load(path, allow_pickle=False) as archive:
        data = dict(archive)
    seed = int(data["seed"])
    assert seed not in seen, "each split needs an independent generation seed"
    seen.add(seed)
    n = len(data["vertices"])
    assert n and all(np.isfinite(x).all() for x in data.values())
    assert np.all(np.diff(data["sample_id"]) > 0)
    assert data["vertices"].shape == (n, 8, 2)
    assert np.all((4 <= data["nverts"]) & (data["nverts"] <= 8))
    assert data["pos"].shape == data["vel"].shape == data["acc"].shape == (n, 33, 3)
    assert data["quat_xyzw"].shape == (n, 33, 4)
    assert np.isclose(data["dt"], 0.04)
    assert np.all(data["margin"] > 0)
    assert np.all(data["pos"][:, 0, 0] < 0) and np.all(data["pos"][:, -1, 0] > 0.25)
    assert np.all(np.linalg.norm(data["omega"], axis=-1) <= 6.0)
    assert np.all((0 <= data["thrust"]) & (data["thrust"] <= 0.7753))
    q = data["quat_xyzw"]
    np.testing.assert_allclose(np.linalg.norm(q, axis=-1), 1, atol=1e-6)
    for k in range(4, 9):
        v = data["vertices"][data["nverts"] == k, :k]
        side = np.roll(v, -1, axis=1) - v
        normal = np.stack([side[..., 1], -side[..., 0]], axis=-1)
        b = np.sum(normal * v, axis=-1)
        assert np.all(b > 0)
        assert np.all(v @ normal.transpose(0, 2, 1) <= b[:, None] + 1e-6)
    x, y, z, w = np.moveaxis(q, -1, 0)
    thrust_axis = np.stack(
        [2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y)], axis=-1
    )
    velocity = data["vel"]
    force = 0.0434 * (data["acc"] + [0, 0, 9.81]) + velocity * 0.021643637770852733
    drag_delta = 0.02477138502714662 - 0.021643637770852733
    thrust = data["thrust"] - drag_delta * (thrust_axis * velocity).sum(-1)
    np.testing.assert_allclose(thrust[..., None] * thrust_axis, force, atol=2e-7)
    print(
        f"{path} n={n} seed={seed} candidates={data['sample_id'][-1] + 1} "
        f"4..8 vertices={np.bincount(data['nverts'], minlength=9)[4:]} "
        f"median clearance={np.median(data['margin']) * 1000:.2f} mm"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+")
    seen = set()
    for path in p.parse_args().files:
        verify(path, seen)
