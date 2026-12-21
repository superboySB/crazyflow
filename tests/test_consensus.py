"""A fresh balanced slit suite and shared-image voting with separate recurrent memory."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from flight import shapes, sim
from gap_jepa import actor, consensus, ensemble, limit_data, narrow_data, pulse


def test_limit_witness() -> None:
    """Check the centred vehicle, not a teacher rollout, in each slit."""
    data = limit_data.plans()
    starts = pulse.starts(data)
    assert len(starts) == 2048
    assert starts.isdisjoint(pulse.starts(narrow_data.plans()))
    np.testing.assert_array_equal(np.bincount(data["family"] - 31), [512] * 4)
    assert np.all((data["half"][:, 1] >= 0.037) & (data["half"][:, 1] <= 0.052))
    x = np.zeros((2048, 17), np.float32)
    x[:, 1:3] = data["safe_center"]
    x[:, 3] = np.sin(0.5 * data["safe_roll"])
    x[:, 6] = np.cos(0.5 * data["safe_roll"])
    outline = sim.polygon_outline(jnp.asarray(data["vertices"]), jnp.asarray(data["nverts"]))
    passed, clearance = shapes.boundary(jnp.asarray(x), jnp.zeros(2048), outline)
    assert np.isfinite(outline[2]).all()
    assert np.all(passed)
    assert float(clearance.min()) > 0.0169
    with pytest.raises(ValueError):
        limit_data.plans(5)


@pytest.mark.parametrize("name", ["bc-5", "jepa-10"])
def test_mean_and_recurrence(name: str) -> None:
    """Run two steps and compare to a manual average feeding back the applied command."""
    models = [actor.load(Path(consensus.SINGLES[s])) for s in consensus.VOTES[name]]
    nets = jax.tree.map(lambda *xs: jnp.stack(xs), *models)
    rgb = jnp.ones((2, 60, 80, 3), dtype=jnp.uint8) * 100
    rp = jnp.zeros((2, 2))
    state = None
    for _ in range(2):
        reference = [
            actor.step(net, rgb, rp, None if state is None else (state[0], state[1][i]))
            for i, net in enumerate(models)
        ]
        u, state = ensemble.step(nets, rgb, rp, state)
        np.testing.assert_allclose(u, jnp.stack([r[0] for r in reference]).mean(0), atol=1e-5)
        np.testing.assert_allclose(state[1], jnp.stack([r[1][1] for r in reference]), atol=1e-5)
        np.testing.assert_array_equal(state[0], u)
