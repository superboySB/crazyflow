"""Exercise the actual CUDA simulator and a repeated closed-loop flight in Docker."""

import native
import numpy as np
from evaluate import ORIGINAL, configure, preview, rollout, sha256, straight_line


def main():
    configure()
    assert (
        sha256(ORIGINAL.read_bytes())
        == "09ec31094ed83e09702efc1facf18076564ebbe1afc164960c41036e16ba229f"
    )
    aircraft = native.Aircraft()
    p, v, q = aircraft.state()
    np.testing.assert_array_equal(p, [0.0, 0.0, 2.0])
    np.testing.assert_array_equal(q, [0.0, 0.0, 0.0, 1.0])
    for tick in range(100):
        if tick % 2 == 0:
            aircraft.control(np.zeros(3), 0)
        aircraft.advance()
    p_end, v_end, q_end = aircraft.state()
    for before, after in zip((p, v, q), (p_end, v_end, q_end)):
        np.testing.assert_allclose(after, before, atol=1e-5)

    scene = native.Scene(3, 5)
    assert len(scene.digest) == 64
    assert scene.contact(p, aircraft.radius) == (False, False)
    assert scene.contact([0, 0, 0.2], aircraft.radius) == (False, True)
    assert scene.contact([0, 0, -2], aircraft.radius) == (True, True)
    assert straight_line(scene) == {"center": True, "sphere": True}
    d = scene.depth(p, q)
    assert d.shape == (90, 160) and 0 < d.min() < 2 and d.max() == 20
    preview(d, p, 0, 0, False)
    result, path = rollout(scene, ORIGINAL, 25)
    assert result["center"] == result["sphere"] == "success"
    assert 45 < result["distance_flown_m"] < 60
    repeat, trajectory = rollout(scene, ORIGINAL, 25)
    assert result == repeat
    np.testing.assert_array_equal(path, trajectory)
    print("Passed CUDA depth, collision, hover, virtual GUI and repeated original flight.", result)


if __name__ == "__main__":
    main()
