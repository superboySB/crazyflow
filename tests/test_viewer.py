"""Verify that recording preserves the reference scores, RGB, and exact overlap samples."""

import json
import subprocess
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from PIL import Image

from flight import camera, sealed3, sim, viewer
from zuanfeng import physics


@pytest.fixture(scope="module")
def scenes() -> list[dict]:
    """Use a released actor and two scenes with different outcomes from the same batch."""
    return viewer.record(Path("flight/results/body/body-jepa-63.npz"), [3, 4], 0.25, "previous")


def test_replay_matches_closed_loop(scenes: list[dict]) -> None:
    """Both a successful and a colliding run should agree with the archived unrecorded flights."""
    with np.load("flight/results/holdout/paired.npz") as f:
        for d in scenes:
            i = d["id"]
            assert d["success"] == f["body-jepa_success"][0, 2, i]
            reference = f["body-jepa_clearance"][0, 2, i] * 1000
            np.testing.assert_allclose(d["minimum"], reference, atol=0.05)
            assert d["worst"] in d["active"]
            assert d["state"].shape == (193, 17)
            assert d["camera"].shape == (32, 60, 80, 3)
    assert [s["success"] for s in scenes] == [True, False]


def test_flight_camera_is_onboard_observation(scenes: list[dict]) -> None:
    """The first saved image comes directly from the policy sensor stream."""
    cohort = sealed3.gates()
    plans = {k: jnp.asarray(cohort[k][:256]) for k in ("vertices", "nverts", "pos", "vel")}
    key = jax.random.fold_in(jax.random.key(4403), 0)
    scene, outline, _ = sim.setup(key, 256, plans, 0.25)
    rgb = camera.render_led(
        scene.initial[:, :3],
        physics.rotation(scene.initial),
        scene.roll,
        outline[2],
        scene.sensor_keys[0],
        outline[3],
    )
    for d in scenes:
        np.testing.assert_allclose(d["camera"][0], np.asarray(rgb[d["id"]]) * 255, atol=0.51)


def test_portable_replay(scenes: list[dict], tmp_path: Path) -> None:
    """Check the standalone player payload and decoded animation without an X server."""
    viewer.export(scenes[:1], tmp_path, 6, True)
    blob = (tmp_path / "index.html").read_text().split("const flights=", 1)[1]
    data, _ = json.JSONDecoder().raw_decode(blob)
    assert data[0]["ticks"][0] == 0 and data[0]["ticks"][-1] == 192
    assert set(scenes[0]["active"]) <= set(data[0]["ticks"])
    assert len(data[0]["frames"]) == len(data[0]["ticks"])
    with Image.open(tmp_path / "flight.gif") as im:
        assert im.n_frames >= 31 and im.size == (608, 342)
    import imageio_ffmpeg

    movie = subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-loglevel",
            "error",
            "-i",
            str(tmp_path / "flight.mp4"),
            "-f",
            "framehash",
            "-",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert f"{viewer.W}x{viewer.H}" in movie.stdout
    assert "1/30" in movie.stdout
    frames = [row for row in movie.stdout.splitlines() if not row.startswith("#")]
    assert len(frames) == len(viewer._cadence(scenes[0]))


def test_invalid_scene_id() -> None:
    """Reject out-of-range IDs before loading weights."""
    with pytest.raises(ValueError, match="Scene IDs"):
        viewer.record(Path("unused"), [2560], 0.25)


def test_glass_mesh_areas() -> None:
    """The rendered wall excludes the opening, including every inward fracture."""
    from flight.stage import _strips
    from gap_jepa import glass_data

    def area(v: np.ndarray) -> float:
        y, z = v.astype(float).T
        return float((y @ np.roll(z, -1) - z @ np.roll(y, -1)) * 0.5)

    cohort = glass_data.plans("pilot")
    for i in range(50):
        gate = cohort["vertices"][i, : cohort["nverts"][i]]
        material = sum(area(piece) for piece in _strips(gate, 0.6))
        np.testing.assert_allclose(material + area(gate), 1.44, rtol=1e-10)


def test_glass_demo_matches_frozen_runs() -> None:
    """The demonstration uses the same scenes and seed 63 as the full test archive."""
    demos = viewer.record(viewer.DEFAULT, viewer.DEMO, 0.25)
    assert [d["family"] for d in demos] == list(viewer.FAMILY)
    with np.load("flight/results/glass/paired.npz") as archive:
        for d in demos:
            i = d["id"]
            assert d["seed"] == 8403 and d["split"] == "glass-test"
            assert d["success"] == archive["jepa_success"][0, 2, i]
            np.testing.assert_allclose(
                d["minimum"], archive["jepa_clearance"][0, 2, i] * 1000, atol=0.05
            )
            if d["family"] == "circle":
                lengths = np.linalg.norm(d["gate"] - d["disc"][:2], axis=1)
                np.testing.assert_allclose(lengths, d["disc"][2])
            assert set(d["active"]) <= set(viewer._cadence(d))
