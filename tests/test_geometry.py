import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from cinema.geometry import _similarity, measure
from cinema.priors import STYLES, fit_dmp, load_motion
from crazyflow.paths import resource_path


def _state(position: np.ndarray) -> np.ndarray:
    x = np.zeros((len(position), 17))
    x[:, :3] = position
    x[:, 6] = 1
    x[:, 7:10] = np.gradient(position, 0.02, axis=0)
    return x


def _bank() -> np.ndarray:
    with np.load(resource_path("assets/models/loops.npz"), allow_pickle=False) as data:
        return data["x"].astype(float)


def test_acrobatic_bank_and_arbitrary_heading() -> None:
    bank = _bank()
    assert bank.shape == (101, 12, 17)
    target = np.tile([4.0, 0.0, 0.4], (101, 1))
    yaw = Rotation.from_euler("z", 2.3)
    for i in range(12):
        style = "powerloop" if i < 6 else "corkscrew"
        x = bank[:, i]
        result = measure(style, x, target)
        assert result["geometry"] == 1
        assert 0.99 <= result["turns"] <= 1.01
        assert result["closure"] < 0.03
        assert result["minimum_up"] < -0.95
        assert result["sparc"] < 0 and 0 < result["similarity"] <= 1
        assert all(type(v) is float and np.isfinite(v) for v in result.values())
        x[:, :3] = yaw.apply(x[:, :3])
        x[:, 7:10] = yaw.apply(x[:, 7:10])
        x[:, 3:7] = (yaw * Rotation.from_quat(x[:, 3:7])).as_quat()
        x[::3, 3:7] *= -1
        assert measure(style, x, yaw.apply(target))["geometry"] == 1


@pytest.mark.parametrize("column", [2, 11])
def test_inversion_requires_rotation_and_closed_path(column: int) -> None:
    x = _bank()[:, column]
    target = np.tile([4.0, 0.0, 0.4], (101, 1))
    style = "powerloop" if column < 6 else "corkscrew"
    assert measure(style, x[:-1], target[:-1])["geometry"] == 0
    reverse = x.copy()
    reverse[51:, 3:7] = x[49::-1, 3:7]
    assert measure(style, reverse, target)["geometry"] == 0
    spoof = x.copy()
    spoof[:, 10:13] = 0
    assert measure(style, spoof, target)["geometry"] == 0
    straight = x.copy()
    straight[:, 1:3] = 0
    assert measure(style, straight, target)["geometry"] == 0
    assert measure(style, x, target)["geometry"] == 1


def test_orbit_requires_drone_motion_and_direction_consistency() -> None:
    phi = np.linspace(0, 2 * np.pi, 301)
    p = np.column_stack((np.cos(phi), np.sin(phi), np.ones_like(phi)))
    x = _state(p)
    target = np.zeros_like(p)
    metrics = measure("orbit", x, target)
    assert metrics["geometry"] == 1 and metrics["similarity_valid"] == 1
    assert metrics["turns"] == pytest.approx(1)
    assert measure("orbit", x[:-2], target[:-2])["geometry"] == 0
    assert measure("orbit", _state(target), p)["geometry"] == 0
    reverse = np.vstack((p, p[-2::-1]))
    assert measure("orbit", _state(reverse), np.zeros_like(reverse))["geometry"] == 0


def test_approach_and_tracking_windows() -> None:
    target = np.zeros((201, 3))
    position = target.copy()
    position[:, 0] = np.linspace(-6, -1.3, 201)
    x = _state(position)
    assert measure("approach", x, target)["geometry"] == 1
    assert measure("approach", _state(target), position)["geometry"] == 0
    assert measure("approach", x[:-1], target[:-1])["similarity_valid"] == 0
    assert measure("track", x, target)["geometry"] == 0
    assert measure("track", x, position + [1, 0, 0])["geometry"] == 1
    assert measure("track", x[:1], target[:1])["sparc_valid"] == 0


@pytest.mark.parametrize("style", STYLES)
def test_similarity_self_comparison(style: str) -> None:
    motion = fit_dmp(load_motion(style))
    x = _state(motion.position)
    x[:, 3:7] = motion.quaternion
    assert _similarity(style, x) == pytest.approx(1, abs=1e-7)


def test_short_and_invalid_inputs() -> None:
    target = np.zeros((2, 3))
    x = _state(target)
    for style in ("track", *STYLES):
        stats = measure(style, x, target)
        assert stats["geometry"] == 0
        assert all(np.isfinite(v) for v in stats.values())
    with pytest.raises(ValueError, match="state"):
        measure("orbit", x, target[:1])
    with pytest.raises(ValueError, match="unknown"):
        measure("unknown", x, target)
