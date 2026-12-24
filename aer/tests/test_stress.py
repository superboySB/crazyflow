"""Test matched room perturbations and time-consistent training augmentation."""

import pytest
import torch

from aer.stress import Perturbation, augment

CPU = torch.device("cpu")
SIGMA = torch.tensor([0.03, 0.03, 0.09, 0.06, 0.025, 0.025, 0.01, 0.02, 0.02, 0.02])


def test_pairs_and_replay() -> None:
    """Red and blue receive the same draw every tick, with independent draws across rooms."""
    rgb = torch.full((12, 3, 24, 32), 128, dtype=torch.uint8)
    obs = torch.zeros(12, 14)
    obs[:, 10:] = torch.arange(12)[:, None] / 12
    before = rgb.clone(), obs.clone()
    a = Perturbation(12, CPU)
    b = Perturbation(12, CPU)
    state = torch.random.get_rng_state()
    first, sensors = a(rgb, obs)
    second, other = a(rgb, obs)
    assert torch.equal(state, torch.random.get_rng_state())
    assert torch.equal(rgb, before[0]) and torch.equal(obs, before[1])
    assert not torch.equal(first, second)
    assert not torch.equal(sensors, other)
    assert not torch.equal(first, Perturbation(12, CPU, seed=1)(rgb, obs)[0])
    for image, reading in ((first, sensors), (second, other)):
        replay_rgb, replay_obs = b(rgb, obs)
        assert torch.equal(image, replay_rgb) and torch.equal(reading, replay_obs)
        assert torch.equal(image[::2], image[1::2])
        assert torch.equal(reading[::2, :10], reading[1::2, :10])
        assert not torch.equal(image[0], image[2])
        assert torch.equal(reading[:, 10:], obs[:, 10:])


def test_episode_and_window_statistics() -> None:
    """A difference across ticks cancels persistent biases but leaves independent noise."""
    n = 8192
    rgb = torch.full((n, 2, 3, 2, 3), 120, dtype=torch.uint8)
    obs = torch.zeros(n, 2, 14)
    obs[..., 10:] = torch.rand(n, 2, 4)
    torch.manual_seed(84)
    training = augment(rgb, obs, 1.0)
    perturb = Perturbation(n, CPU)
    sequence = [perturb(rgb[:, i], obs[:, i]) for i in range(2)]
    evaluation = tuple(torch.stack(items, 1) for items in zip(*sequence, strict=True))
    for frames, telemetry in (training, evaluation):
        assert frames.shape == rgb.shape and frames.dtype == torch.uint8
        assert telemetry.shape == obs.shape and telemetry.dtype == obs.dtype
        assert torch.equal(telemetry[..., 10:], obs[..., 10:])
        sensor = telemetry[..., :10] / SIGMA
        # Var(uniform[-3,3]) + Var(N(0,1)) = 4. Differencing removes the former.
        assert torch.all((sensor.std(dim=(0, 1)) - 2).abs() < 0.1)
        assert torch.all((sensor.diff(dim=1).std(dim=(0, 1)) - 2**0.5).abs() < 0.08)
        assert 15 < frames.float().std() < 20
        assert 8.2 < frames.float().diff(dim=1).std() < 8.8


def test_identity_and_validation() -> None:
    """Ablating perturbations must preserve pixels, telemetry and global training RNG."""
    rgb = torch.zeros(2, 3, 8, 8, dtype=torch.uint8)
    obs = torch.ones(2, 14)
    state = torch.random.get_rng_state()
    assert Perturbation(2, CPU, level=0)(rgb, obs) == (rgb, obs)
    inputs = rgb[:, None], obs[:, None]
    assert augment(*inputs, level=0) == inputs
    assert torch.equal(state, torch.random.get_rng_state())
    with pytest.raises(ValueError, match="even"):
        Perturbation(3, CPU)
    with pytest.raises(ValueError, match="finite"):
        augment(*inputs, level=float("nan"))
    with pytest.raises(ValueError, match="uint8"):
        Perturbation(2, CPU)(rgb.float(), obs)
    with pytest.raises(ValueError, match="14"):
        Perturbation(2, CPU)(rgb, obs[:, :10])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA graph capture")
def test_cuda_replay_draws_new_errors() -> None:
    """Replay training augmentation twice and confirm the captured RNG advances."""
    rgb = torch.full((8, 3, 3, 64, 96), 110, dtype=torch.uint8, device="cuda")
    obs = torch.rand(8, 3, 14, device="cuda")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        image, reading = augment(rgb, obs, 1.0)
    graph.replay()
    first, initial = image.clone(), reading.clone()
    graph.replay()
    assert not torch.equal(image, first) and not torch.equal(reading, initial)
    assert torch.equal(reading[..., 10:], obs[..., 10:])
