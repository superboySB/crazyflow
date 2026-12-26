"""Release checks for shared geometry, first-event scoring and training/test separation."""

import json
from hashlib import sha256

import jax
import numpy as np
import pytest

from crazyflow import physics
from rgb_yopo import (
    analyze,
    compare,
    data,
    depth_yopo,
    evaluate,
    model,
    ppo_tof,
    ranging,
    routes,
    scale_tof,
    scorecard,
    world,
)


def test_route_partitions():
    all_maps, all_names = set(), set(world.SCENES)
    for split, digest in (
        ("dev", "d49d23cd67c19f6d1b7467fba38a73a24fc0de9fb25d6a94ae3e6c9a2fad1d94"),
        ("test", "7b2cf3d70b7ae40422e91fe65e7a0df8b3f9c6fc15be78aac74ff4dc45151be2"),
        ("confirm", "0971a9feb5782955bd22159d5c86b7a8697943d2703dc8d4a996545adc7dbf8d"),
    ):
        maps = routes.routes(split)
        assert sha256("".join(r.fingerprint for r in maps).encode()).hexdigest() == digest
        for r in maps:
            assert r.fingerprint not in all_maps
            all_maps.add(r.fingerprint)
            np.testing.assert_array_equal(r.witness[[0, -1]], np.stack([r.start, r.goal]))
            assert np.all(r.witness[:, 2] == r.start[2])
            assert r.seconds == (25 if r.short else 50)
        for family in {r.family for r in maps}:
            assert family not in all_names
            all_names.add(family)
            group = [r for r in maps if r.family == family]
            assert len(group) == 32 and sum(r.blocked for r in group) == 16
            assert len({r.short for r in group}) == 1


def test_first_event_precedence_and_success_weighted_efficiency():
    r = routes.route("kiosk", 920000)
    delta = r.goal - r.start
    distance = np.linalg.norm(delta)
    ticks = np.zeros((4, 17), "f")
    ticks[:, :3] = r.start + np.array([0.1, 0.9, 1, 1])[:, None] * delta
    d = np.array([0.1, 0.1, -0.1, -0.1])
    row = compare.score(r, ticks, d)
    assert row["ticks"] == 2 and row["result"] == "success"
    assert row["efficiency"] == pytest.approx((distance - 0.75) / (0.9 * distance))
    d[1] = 0
    hit = compare.score(r, ticks, d)
    assert hit["result"] == "collision" and hit["efficiency"] == 0
    with pytest.raises(ValueError, match="Incomplete"):
        compare.score(r, ticks[:1], d[:1])
    timeout = compare.score(r, np.repeat(ticks[:1], 3750, axis=0), np.ones(3750))
    assert timeout["result"] == "timeout" and timeout["efficiency"] == 0
    overall = scorecard.summarize({"example": [row, hit, timeout]})[0]
    assert overall["weighted_eff"] == pytest.approx(row["efficiency"] / 3)
    assert overall["success_eff"] == pytest.approx(row["efficiency"])


def test_render_variants_are_registered():
    r = routes.route("kiosk", 920001)
    cameras = [world.render, world.shade, world.untextured]
    views = [fn(r.boxes, r.start, np.eye(3, dtype="f")) for fn in cameras]
    for rgb, depth in views[1:]:
        np.testing.assert_array_equal(depth, views[0][1])
        assert not np.allclose(rgb, views[0][0])
    np.testing.assert_array_equal(views[2][0][..., 0], views[2][0][..., 2])
    rays = world.RAYS.reshape(-1, 3)
    ranges = ranging.cast(r.boxes, r.start, rays, world.FAR)
    np.testing.assert_allclose(ranges.reshape(world.HEIGHT, world.WIDTH), views[0][1], atol=1e-5)


def test_material_randomization_changes_only_images():
    key = jax.random.key(170)
    a, b = [
        jax.jit(lambda k: data.sample(k, 8, robust=True, materials=m))(key) for m in (False, True)
    ]
    for name in a:
        if name == "images":
            assert float(abs(a[name] - b[name]).mean()) > 0.01
        else:
            np.testing.assert_allclose(a[name], b[name], atol=1e-5)


@pytest.mark.parametrize(
    "folder,split,names",
    [("compare", "test", compare.CASES), ("confirm", "confirm", compare.CONFIRM)],
)
def test_release_pairing_and_weights(folder, split, names, tmp_path):
    root = compare.ROOT / folder
    panels = scorecard.load(root / "episodes.csv", split)
    manifest = json.loads((root / "protocol.json").read_text())
    assert tuple(panels) == tuple(manifest["weights"]) == names
    assert manifest["physics"] == evaluate.digest(physics.PARAM_FILE)
    assert manifest["split"] == split
    assert manifest["seconds"] == [25, 50]
    assert manifest["tolerance"] == routes.TOLERANCE and manifest["radius"] == world.RADIUS
    assert manifest["batch"] == compare.BATCH and manifest["ticks_hz"] == round(1 / physics.H)
    external = {
        "ppo": ppo_tof.WEIGHT,
        "scale": scale_tof.WEIGHT,
        "jepa": scale_tof.PAIRED,
        "bc": scale_tof.BC,
    }
    for name, sha in manifest["weights"].items():
        if name in compare.DEPTH:
            epoch, _, _ = compare.DEPTH[name]
            path = depth_yopo.WEIGHT if epoch else depth_yopo.DEFAULT
            assert sha == depth_yopo._DIGEST[path]
        else:
            path = external[name] if name in external else compare.VISUAL[name][0]
            assert sha == evaluate.digest(path)
    for filename, entries in (
        ("summary.csv", scorecard.summarize(panels)),
        ("paired.csv", scorecard.paired(panels)),
    ):
        analyze.write(tmp_path / filename, entries)
        assert (tmp_path / filename).read_bytes() == (root / filename).read_bytes()


def test_development_selection(tmp_path):
    root = compare.ROOT / "development"
    panels = scorecard.load(root / "episodes.csv", "dev")
    analyze.write(tmp_path / "summary.csv", scorecard.summarize(panels))
    assert (tmp_path / "summary.csv").read_bytes() == (root / "summary.csv").read_bytes()
    for folder in ("robust", "material"):
        params = model.load(compare.ROOT / folder / "policy.npz", ("rgb", "plan"))
        assert sum(x.size for x in jax.tree.leaves(params)) == 169094
