"""Exercise the single-flight boundary without a simulator or live text encoder."""

from pathlib import Path

import numpy as np
import pytest
import torch

from aer.evaluate import read_policy
from aer.language import prompts
from aer.model import Model
from aer.pilot import Pilot, benchmark, export
from aer.task import attitude, sensors


def test_pilot(tmp_path: Path) -> None:
    """Verify a real export, sensor packing, physical units and explicit action feedback."""
    torch.manual_seed(231)
    net = Model("tiny", "fork").eval()
    vectors = torch.nn.functional.normalize(torch.randn(len(prompts()), 768))
    net.set_text_mean(vectors[:12])
    path, text, bundle = (tmp_path / f"{name}.pt" for name in ("full", "text", "bundle"))
    torch.save({"commands": prompts(), "vectors": vectors}, text)
    cfg = {"variant": "tiny", "mode": "fork"}
    torch.save({"config": cfg, "step": 6, "model": net.state_dict()}, path)
    export(path, text, bundle)
    restored, step = read_policy(bundle, "cpu")
    assert step == 6 and restored.dynamics is None
    pack = torch.load(bundle, weights_only=True)
    assert pack["commands"] == prompts() and torch.equal(pack["vectors"], vectors)
    assert not any(k.startswith("dynamics.") for k in pack["model"])
    pilot = Pilot(bundle, prompts()[3])
    assert pilot.info["training_parameters"] == 1465614
    assert pilot.info["deployment_parameters"] == 1343866
    assert pilot.info["training_only_parameters"] == 121748
    assert pilot.info["text_table_bytes"] == 16 * 768 * 4
    state = np.array([2, 3, 1.4, 0.5, 0.2, 0, 0.1, 0, -0.3, 0.1, 0, 0.2], np.float32)
    rgb = np.random.default_rng(10).integers(256, size=(3, 64, 96), dtype=np.uint8)
    previous = np.zeros(4, np.float32)
    for image in (rgb, rgb.transpose(1, 2, 0)):
        command = pilot(image, state[2:], None if image is rgb else previous)
        obs = torch.from_numpy(sensors(state[None], previous[None]))
        with torch.no_grad():
            val, score, _ = net(torch.from_numpy(rgb)[None, None], obs[:, None], vectors[3:4])
        expected = val[0, 0].clamp(-1, 1).numpy()
        np.testing.assert_array_equal(command.normalized, expected)
        np.testing.assert_array_equal(command.attitude, attitude(expected))
        assert command.stop == score.sigmoid().item()
        previous = command.normalized
    assert benchmark(pilot, 1, 2)["p95_ms"] > 0
    with pytest.raises(ValueError, match="finite"):
        pilot(rgb, state)
    with pytest.raises(ValueError, match="normalized"):
        pilot(rgb, state[2:], np.full(4, np.nan))
    with pytest.raises(ValueError, match="uint8"):
        pilot(rgb.astype(np.float32), state[2:])
    with pytest.raises(ValueError, match="separate"):
        export(path, text, path)
    with pytest.raises(ValueError, match="training mean"):
        torch.save({"commands": prompts(), "vectors": -vectors}, text)
        export(path, text, bundle)
