"""Quick CPU checks. Simulator integration is separately reproducible with the README smoke run."""

import pickle

import numpy as np
import pytest
import torch

from flarelab import challenge, core, parity, train
from scripts.fetch import SOURCES


def test_source_pins_and_config():
    assert {k: v[1] for k, v in SOURCES.items()} == {
        "Flare": core.VERSIONS["flare"],
        "rsl": core.VERSIONS["rsl_rl"],
        "Genesis": core.VERSIONS["genesis"],
    }
    assert (
        core.digest(core.OFFICIAL)
        == "b0d09610c5f0e3c8a4b9224ed469ad69b1014759fb6bfe415392487888110e8a"
    )
    raw = core.config()[0]
    env, obs, reward, cmd, _ = pickle.loads(
        (core.OFFICIAL.parent / "cfgs.pkl").read_bytes()
    )
    assert env == raw["env_cfg"] and obs == raw["obs_cfg"] and cmd == raw["command_cfg"]
    assert (
        env["num_of_dofs"] == 63
        and env["cable_length"] == 0.48
        and obs["num_obs"] == 26
    )
    # HoverEnv scales YAML rewards at initialization before the upstream runner serializes them.
    for key, value in raw["reward_cfg"]["reward_scales"].items():
        assert np.isclose(reward["reward_scales"][key], value * 0.01)


def test_route_separation_and_bounds():
    flights = challenge.routes(challenge.VALID, 128)
    assert np.array_equal(flights[:64], challenge.routes(challenge.VALID, 64))
    assert not np.array_equal(flights, challenge.routes(challenge.TEST, 128))
    assert not np.array_equal(flights, challenge.routes(challenge.FILM, 128))
    assert (np.abs(flights[:, :, :2]) <= 1.5).all()
    assert ((flights[:, :, 2] >= 0.5) & (flights[:, :, 2] <= 1.5)).all()


def test_separate_policies_in_single_genesis_batch():
    rng = torch.Generator().manual_seed(83)
    a = core.actor(core.OFFICIAL, "cpu")
    b = {k: -v for k, v in a.items()}
    x = torch.randn(2, 48, 26, generator=rng)
    outputs = challenge.Batch([a, b])(x.view(-1, 26))
    expected = torch.cat([core.actions(w, obs) for w, obs in zip([a, b], x)])
    torch.testing.assert_close(outputs, expected)


def test_jax_mixer_against_upstream():
    from utils.mixer import QuadXMixer

    rng = torch.Generator().manual_seed(36)
    control = torch.randn(1000, 4, generator=rng)
    rate = torch.randn(1000, 3, generator=rng) * 4
    clipped = control.clip(-1, 1)
    model = QuadXMixer(*([0.1, 0.05, 0.0001] * 3), device="cpu")
    cmd = clipped[:, 1:] * torch.tensor([15.0, 15.0, 5.0])
    correction = model.pid_attitude_command_for_mix(*rate.T, *cmd.T, dt=0.01)
    motors = model.mix(torch.sqrt(0.5 * (clipped[:, 0] + 1)), *correction)
    reference = motors * torch.sqrt(torch.tensor(3.5)) * 14468.429183500699 * 4.71
    reconstructed = parity.mixer(control.numpy(), rate.numpy())
    np.testing.assert_allclose(reconstructed, reference, rtol=1e-6, atol=0.06)


def test_schedule_isolation():
    original = core.config()[1]
    tuned = train.schedule("steady")
    assert (
        tuned["algorithm"]["gamma"] == 0.995
        and tuned["policy"]["init_noise_std"] == 0.65
    )
    assert train.schedule("official") == original
    assert train.schedule("guard") == tuned


def test_guard_penalty():
    class Monitor:
        arrivals = torch.tensor([True, True, False])
        angle = torch.tensor([0.0, torch.pi / 3, torch.pi / 2])

    reward = torch.zeros(3)
    out = train.shaped_reward(reward, Monitor, torch.tensor([False, True, False]))
    assert reward.sum() == 0
    assert out.tolist() == pytest.approx([0.08, -0.3, -0.006], abs=1e-7)
