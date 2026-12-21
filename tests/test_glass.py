"""Geometry, projected-body collision and camera agreement for the five real profiles."""

import jax.numpy as jnp
import numpy as np
import pytest

from flight import camera, shapes, sim
from gap_jepa import glass_data as d
from gap_jepa import pulse


@pytest.mark.parametrize("split", ["train", "pilot", "test"])
def test_all_shapes_feasible(split: str) -> None:
    """Every family is feasible at the aligned pose, on the complete aperture."""
    data = d.plans(split)
    n = len(data["family"])
    np.testing.assert_array_equal(np.bincount(data["family"]), [n // 5] * 5)
    for i in range(0, n, 512):
        b = {k: jnp.asarray(a[i : i + 512]) for k, a in data.items() if a.ndim > 0}
        x = (
            jnp.zeros((512, 17))
            .at[:, 1:3]
            .set(b["safe_center"])
            .at[:, 3]
            .set(jnp.sin(0.5 * b["safe_roll"]))
            .at[:, 6]
            .set(jnp.cos(0.5 * b["safe_roll"]))
        )
        outline = sim.polygon_outline(b["vertices"], b["nverts"])
        overlap, gap = shapes.boundary(x, jnp.zeros(512), outline, b["disc"])
        assert np.isfinite(outline[2]).all()
        assert np.all(overlap)
        np.testing.assert_allclose(gap, b["target_margin"], atol=1e-6)
        assert float(gap.min()) > 0.01199


def test_five_boundaries_and_topology() -> None:
    """Strictly convex shards and two deep re-entrant cuts, no straight extensions."""
    previous = set()
    for split in ("pilot", "test", "train"):
        b = d.plans(split)
        starts = pulse.starts(b)
        assert len(starts) == d.COUNTS[split]
        assert previous.isdisjoint(starts)
        previous.update(starts)
        for count in np.unique(b["nverts"]):
            i = b["nverts"] == count
            v = b["vertices"][i, :count].astype(float)
            a = v - b["safe_center"][i, None, :]
            e = np.roll(a, -1, axis=1) - a
            # A strictly positive angle increment and one winding around the origin
            # give simple radial polygons, independent of the drone witness.
            cross = a[..., 0] * e[..., 1] - a[..., 1] * e[..., 0]
            assert np.all(cross > 0)
            angle = np.arctan2(cross, (a * (a + e)).sum(-1))
            np.testing.assert_allclose(angle.sum(-1), 2 * np.pi)
            turns = e[..., 0] * np.roll(e[..., 1], -1, axis=1) - e[..., 1] * np.roll(
                e[..., 0], -1, axis=1
            )
            if count == 4:
                assert np.all(b["family"][i] == 2)
                assert np.max(np.ptp(np.linalg.norm(e, axis=-1), axis=1)) < 1e-6
                assert np.max(np.abs((e * np.roll(e, 1, axis=1)).sum(-1))) < 1e-6
            if count == 3:
                assert np.all(b["family"][i] == 0)
            if count == d.WIDTH:
                assert np.all(b["family"][i] == 1)
                r = b["disc"][i, 2, None]
                np.testing.assert_allclose(np.linalg.norm(a, axis=-1) - r, 0.0, atol=1e-7)
            if 10 <= count <= 15:
                assert np.all(b["family"][i] == 4)
                assert np.all((turns < 0).sum(-1) >= 2)
                chord = np.roll(v, -2, axis=1) - v
                deepest = (-turns / np.linalg.norm(chord, axis=-1)).max(-1)
                assert deepest.min() > 0.019
            else:
                assert np.all(turns > 0)


def test_round_bore_uses_exact_radius_in_image_and_score() -> None:
    """Change the preview vertices arbitrarily while keeping the circular bore fixed."""
    disc = jnp.array([[0.0, 0.0, 0.09]])
    empty = jnp.zeros(1)
    points = jnp.array([[[-0.05, -0.04], [0.05, -0.04], [0.0, 0.08]]])
    v1 = sim.polygon_outline(points, jnp.array([3]))
    v2 = sim.polygon_outline(2.5 * points, jnp.array([3]))

    def picture(v: tuple, disc: jnp.ndarray | None) -> jnp.ndarray:
        return camera.render_led(
            jnp.array([[-1.0, 0.0, 0.0]]), jnp.eye(3)[None], empty, v[2], None, v[3], disc
        )

    img = picture(v1, disc)
    assert float(img.max()) > 0.5
    np.testing.assert_array_equal(img, picture(v2, disc))
    assert not np.allclose(img, picture(v1, None))
    np.testing.assert_allclose(img, img[:, ::-1], atol=1e-6)
    np.testing.assert_allclose(img, img[:, :, ::-1], atol=1e-6)
    x = jnp.zeros((1, 17)).at[:, 6].set(1.0)
    expected = 0.09 - np.hypot(0.07, 0.02)
    for v in (v1, v2):
        np.testing.assert_allclose(shapes.boundary(x, empty, v, disc)[1], expected, atol=1e-7)
        assert float(shapes.boundary(x.at[:, 1].set(0.02), empty, v, disc)[1][0]) < 0.0
    assert float(shapes.boundary(x, empty, v1)[1][0]) < 0.0


def test_inward_cut_blocks_side_of_vehicle() -> None:
    """A reflex tip can hit the projected box even with all four corners inside."""
    v = jnp.array(
        [
            [
                [-0.13, -0.09],
                [0.13, -0.09],
                [0.11, 0.11],
                [0.04, 0.10],
                [0.0, 0.012],
                [-0.04, 0.1],
                [-0.11, 0.11],
            ]
        ]
    )
    x = jnp.zeros((1, 17)).at[:, 6].set(1.0)

    def margin(v: jnp.ndarray) -> float:
        outline = sim.polygon_outline(v, jnp.array([v.shape[1]]))
        return float(shapes.boundary(x, jnp.zeros(1), outline, jnp.zeros((1, 3)))[1][0])

    assert margin(v) < 0.0
    assert margin(v[:, [0, 1, 2, 6]]) > 0.0


def test_inclined_slab_and_camera() -> None:
    """Turning a wall in 3-D changes the image and preserves a body-sized static opening."""
    from flight import section
    from gap_jepa import incline_data

    data = incline_data.plans("test")
    assert pulse.starts(data).isdisjoint(pulse.starts(d.plans("test")))
    gate = jnp.asarray(data["to_gate"])
    np.testing.assert_allclose(gate @ gate.swapaxes(-1, -2) - jnp.eye(3), 0.0, atol=2.0e-7)
    assert np.all(np.linalg.det(gate) > 0.99999)
    size = len(gate)
    x = (
        jnp.zeros((size, 17))
        .at[:, :3]
        .set(jnp.einsum("bij,bi->bj", gate[:, 1:], data["safe_center"]))
        .at[:, 3]
        .set(jnp.sin(0.5 * data["safe_roll"]))
        .at[:, 6]
        .set(jnp.cos(0.5 * data["safe_roll"]))
    )
    v = sim.polygon_outline(jnp.array(data["vertices"]), jnp.array(data["nverts"]))
    disc = jnp.asarray(data["disc"])
    roll = jnp.zeros(size)
    overlap, whole = shapes.boundary(x, roll, v, disc, gate)
    assert np.all(overlap)
    np.testing.assert_allclose(whole, data["target_margin"], atol=1e-6)
    exact = section.signed_margin(x, roll, v, disc, gate)
    assert np.all(exact >= whole - 1.0e-6)
    # At the wall entry and exit only a small part of the box may intersect.
    x = x.at[:, 0].set(-0.075)
    overlap, whole = shapes.boundary(x, roll, v, disc, gate)
    exact = section.signed_margin(x, roll, v, disc, gate)
    assert np.all(np.isfinite(exact) == np.asarray(overlap))
    assert np.all(exact >= whole - 1.0e-6)
    assert np.any(overlap & (whole < 0) & (exact > 0))
    pos = jnp.tile(jnp.array([[-1.0, 0.0, 0.0]]), (5, 1))
    identity = jnp.broadcast_to(jnp.eye(3), (5, 3, 3))
    args = (roll[:5], v[2][:5], None, v[3][:5], disc[:5])
    a = camera.render_led(pos, identity, *args, gate[:5])
    b = camera.render_led((gate[:5] @ pos[..., None])[..., 0], gate[:5], *args)
    np.testing.assert_allclose(a, b, atol=1.0e-6)
    assert np.all(np.abs(a - camera.render_led(pos, identity, *args)).max((1, 2, 3)) > 0.03)


def test_slab_section_has_correct_extent() -> None:
    """Analytic head-on section is constant until the trailing face clears the wall."""
    from flight import section
    from zuanfeng import task

    g = jnp.diag(task.BOX)
    for x in (-0.074, 0.0, 0.074, 0.075):
        pts, valid = section.clipped(jnp.array([x, 0.0, 0.0]), g)
        if abs(x) < float(task.BOX[0] + task.WALL_HALF):
            np.testing.assert_allclose(
                np.abs(pts[valid]).max(0), np.array([0.07, 0.02]), atol=1.0e-7
            )
        else:
            assert not np.any(valid)
