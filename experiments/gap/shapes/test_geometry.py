"""Cross-check the six aperture profiles and draw their actual 80x60 camera observations."""

import argparse
from itertools import product
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

from experiments.gap.shapes import geometry as geo
from zuanfeng import physics, task, vision

SHAPES = range(len(geo.SHAPES))
HALF = np.array([task.WIDTH, task.HEIGHT], dtype=np.float32) / 2
NOMINAL_MM = [7.5, 5.33513, 7.5, 7.5, 2.65113, 7.5]
CORNERS = np.asarray(list(product((-1.0, 1.0), repeat=3))) * [0.07, 0.07, 0.02]


def reference(x: np.ndarray, roll: float, polygon: np.ndarray) -> tuple[bool, float]:
    """Independent check by explicitly rotating every box vertex into the gate frame."""
    points = Rotation.from_quat(x[3:7]).apply(CORNERS) + x[:3]
    points = Rotation.from_euler("x", -roll).apply(points)
    overlap = points[:, 0].min() <= task.WALL_HALF and points[:, 0].max() >= -task.WALL_HALF
    edge = np.roll(polygon, -1, axis=0) - polygon
    delta = points[:, None, 1:] - polygon
    signed = (edge[:, 0] * delta[:, :, 1] - edge[:, 1] * delta[:, :, 0]) / np.linalg.norm(
        edge, axis=1
    )
    return bool(overlap), float(signed.min())


def observation(shape: int) -> tuple[np.ndarray, np.ndarray]:
    """Known camera poses. Angles vary but the physical opening and lens remain fixed."""
    angle = np.deg2rad(67.0)
    distance = np.array([0.185, 0.105, 0.055, -0.025])
    loc = np.zeros((4, 3), dtype=np.float32)
    loc[:, 0] = -distance - vision.OFFSET
    rot = Rotation.from_euler("x", [[32.0], [67.0], [67.0], [67.0]], degrees=True).as_matrix()
    images = geo.render(
        jnp.asarray(loc), jnp.asarray(rot), jnp.full(4, angle), jnp.tile(HALF, (4, 1)), None, shape
    )
    return np.asarray(images), np.asarray(geo.vertices(HALF, shape))


def test_identical_rectangle() -> None:
    """Restore the upstream camera, clearance, termination and one-based event semantics."""
    s = task.sample(jax.random.key(7), 4, min_roll=65, max_roll=70)
    obs = (s.initial[:, :3], physics.rotation(s.initial), s.roll, s.half, s.sensor_keys[0])
    np.testing.assert_array_equal(geo.render(*obs, 0), vision.render(*obs))
    ticks = jnp.broadcast_to(s.initial, (32, 6, 4, 17))
    ticks = ticks.at[:, :, 0:2, 0].set(jnp.linspace(-1.0, 0.5, 192).reshape(32, 6, 1))
    for a, b in zip(
        geo.geometry(ticks, s.roll, s.half, 0), task.geometry(ticks, s.roll, s.half), strict=True
    ):
        np.testing.assert_array_equal(a, b)
    original = task.assess(ticks, s)
    measured = geo.assess(ticks, s, 0)
    assert original.keys() == measured.keys()
    for name in original:
        np.testing.assert_array_equal(original[name], measured[name])


@pytest.mark.parametrize("shape", SHAPES)
def test_box_projections(shape: int) -> None:
    """Validate exact projected supports for arbitrary roll, pitch, yaw, offsets and sizes."""
    rng = np.random.default_rng(4813)
    T, B = 11, 9
    angles = np.deg2rad(rng.uniform(65.0, 70.0, B) * rng.choice([-1.0, 1.0], B)).astype(np.float32)
    half = HALF * rng.uniform(0.955, 1.025, (B, 2)).astype(np.float32)
    x = np.zeros((T, B, 17), dtype=np.float32)
    x[..., :3] = rng.uniform(-1.0, 1.0, (T, B, 3)) * [0.15, 0.045, 0.035]
    axes = rng.normal(size=(T * B, 3)) * 0.1
    axes[:, 0] += np.tile(angles, T)
    x[..., 3:7] = Rotation.from_euler("xyz", axes).as_quat().reshape(T, B, 4)
    mask, margin = jax.jit(geo.geometry, static_argnums=3)(x, angles, half, shape)
    polygon = np.asarray(geo.vertices(half, shape), dtype=float)
    np.testing.assert_allclose(polygon.min(1), -half, atol=2e-7)
    np.testing.assert_allclose(polygon.max(1), half, atol=2e-7)
    expected = [
        reference(x[t, b], float(angles[b]), polygon[b]) for t, b in product(range(T), range(B))
    ]
    expected_mask, expected_margin = zip(*expected, strict=True)
    np.testing.assert_array_equal(np.asarray(mask).ravel(), expected_mask)
    np.testing.assert_allclose(np.asarray(margin).ravel(), expected_margin, atol=1.0e-7)


@pytest.mark.parametrize("shape", SHAPES)
def test_pass_collision_and_timing(shape: int) -> None:
    """The centred case is feasible. Reject offset, ground, nonfinite and missed openings."""
    s = task.sample(jax.random.key(19), 6, min_roll=65, max_roll=70)
    aligned = (
        s.initial.at[:, :3]
        .set(0.0)
        .at[:, 3]
        .set(jnp.sin(s.roll / 2))
        .at[:, 6]
        .set(jnp.cos(s.roll / 2))
    )
    local = geo.geometry(aligned, s.roll, s.half, shape)[1]
    np.testing.assert_allclose(np.asarray(local) * 1000, NOMINAL_MM[shape], atol=0.0001)
    for height in (0.0535, 0.0555):
        assert (geo.geometry(aligned, s.roll, s.half.at[:, 1].set(height / 2), shape)[1] > 0).all()
    ticks = (
        jnp.broadcast_to(aligned, (12, 6, 17)).at[:, :, 0].set(jnp.linspace(-0.5, 0.5, 12)[:, None])
    )
    # Offset a box 9 mm along the local short axis while passing.
    ticks = (
        ticks.at[:, 1, 1]
        .set(-0.009 * jnp.sin(s.roll[1]))
        .at[:, 1, 2]
        .set(0.009 * jnp.cos(s.roll[1]))
    )
    ticks = ticks.at[0, 2, 2].set(-1.6).at[0, 3, 7].set(jnp.nan)
    ticks = ticks.at[:, 4, 0].set(-1.0).at[-1, 5, 0].set(0.2)
    out = geo.assess(ticks.reshape((2, 6, 6, 17)), s, shape)
    np.testing.assert_array_equal(out["success"], [1, 0, 0, 0, 0, 0])
    np.testing.assert_array_equal(out["collision"], [0, 1, 0, 0, 0, 0])
    assert out["grounded"][2] and not out["valid"][3]
    assert out["event_tick"][0] == 6 and out["event_frame"][0] == 1
    assert out["event_tick"][4] == -1 and np.isinf(out["margin"][4])


@pytest.mark.parametrize("shape", SHAPES)
def test_visual_alignment(shape: int) -> None:
    """Check LED offsets and locate light along the projected contour in the actual RGB frame."""
    image, corners = observation(shape)
    assert image.shape == (4, 60, 80, 3)
    assert not image[3].any() and np.isfinite(image).all()
    assert image[2, :, 0, 2].max() > 0.1 and image[2, :, -1, 2].max() > 0.1
    led = np.asarray(geo.led_centers(corners))
    n = np.asarray(geo.normals(corners))
    for shift in (0, -1):
        delta = np.roll(led, shift, axis=0) - corners
        np.testing.assert_allclose((delta * n).sum(1), 0.004, atol=1.0e-7)
    # Aligned camera with f=40/tan(60 deg), sample nearest pixel to each edge midpoint.
    mid = (led + np.roll(led, -1, axis=0)) * 0.5
    uv = np.rint(np.array([39.5, 29.5]) - mid * (40 / np.sqrt(3) / 0.105)).astype(int)
    assert image[1, uv[:, 1], uv[:, 0], 2].min() > 0.25
    assert image[1, 30, 40, 2] < 0.01


@pytest.mark.parametrize("shape", SHAPES)
def test_differentiable(shape: int) -> None:
    """Exercise batched camera and clearance gradients under jit."""

    def loss(x: jax.Array, roll: jax.Array, half: jax.Array) -> jax.Array:
        rgb = geo.render(x[:, :3], physics.rotation(x), roll, half, jax.random.key(1), shape)
        _, margin = geo.geometry(x, roll, half, shape)
        return jnp.square(vision.features(rgb)).sum() + margin.sum()

    initial = jnp.zeros((2, 17)).at[:, 6].set(1.0).at[:, 0].set(-0.36)
    data = (initial, jnp.array([-1.17, 1.14]), jnp.tile(HALF, (2, 1)))
    g = jax.jit(jax.grad(loss, (0, 1, 2)))(*data)
    for v in g:
        assert np.isfinite(v).all() and np.linalg.norm(v) > 1e-8


def draw(path: Path) -> None:
    """Show one common physical opening scale and three rendered camera poses per shape."""
    result = Image.new("RGB", (1560, 1512), "#111d28")
    d = ImageDraw.Draw(result)

    def label(x: int, y: int, s: str, size: int = 20, color: str = "#e6f0f4") -> None:
        d.text((x, y), s, font=ImageFont.load_default(size=size), fill=color, anchor="lt")

    label(28, 22, "Six slit profiles at a common aperture size", 34)
    label(
        28,
        75,
        "Gate roll +67 deg     /     263.53 x 55 mm envelope     /     "
        "Orange shows the aligned body projection     /     RGB images are 80 x 60 pixels",
        18,
        "#b4c6d4",
    )
    for x, s in zip(
        (28, 680, 975, 1270),
        (
            "Gate coordinates",
            "185 mm    Roll +32 deg",
            "105 mm    Roll +67 deg",
            "55 mm    Roll +67 deg",
        ),
        strict=True,
    ):
        label(x, 125, s)
    for row, name in enumerate(geo.SHAPES):
        images, corners = observation(row)
        y = 165 + row * 222
        d.rectangle((20, y, 658, y + 207), fill="#203141")
        label(37, y + 21, name.capitalize(), 24)
        label(37, y + 66, f"{len(corners)} edges", 17, "#adbfcd")
        label(37, y + 103, "Clearance", 16, "#adbfcd")
        label(37, y + 130, f"{NOMINAL_MM[row]:.3f} mm", 21, "#ffbf6c")

        def projected(p: np.ndarray) -> list[tuple[float, float]]:
            return [tuple(a) for a in np.array([420, y + 104]) - p * 1600]

        d.polygon(projected(corners), fill="#0e1821", outline="#58e9ef", width=3)
        box = np.array([[-0.07, -0.02], [0.07, -0.02], [0.07, 0.02], [-0.07, 0.02]])
        d.polygon(projected(box), fill="#875020", outline="#ffc376", width=2)
        for j, rgb in enumerate(images[:3]):
            image = Image.fromarray(np.rint(255 * rgb).astype(np.uint8))
            result.paste(image.resize((276, 207), Image.Resampling.NEAREST), (680 + 295 * j, y))
    result.save(path, optimize=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    draw(ap.parse_args().output)
