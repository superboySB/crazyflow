"""CPU-only plant/controller checks; no learner, PPO update or Isaac runtime."""

from __future__ import annotations

import ast
import math
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.scipy.spatial.transform import Rotation

from crazyflow.sim.data import SimState
from crazyflow.tof.config import EnvConfig
from crazyflow.tof.dynamics import MAX_THRUST, controller_wrench, wrench_dynamics

if TYPE_CHECKING:
    from crazyflow.tof.env import ToFEnv


def _frozen_torch_controller() -> tuple[Any, dict[str, Any]]:
    """Execute the two original class ASTs, without importing IsaacLab.

    Classes/methods remain unedited. Only their module dependencies are supplied;
    the IsaacLab quaternion-to-Euler helper is replaced by the same standard
    wxyz conversion on nonsingular attitudes used by this test.
    """
    torch = pytest.importorskip("torch")
    source = Path(__file__).parents[1] / "sim2sim/reference/e2e_drone/utils/controller.py"
    module = ast.parse(source.read_text())
    classes = [
        node
        for node in module.body
        if isinstance(node, ast.ClassDef) and node.name in {"QuadrotorDynamics", "Quadrotor"}
    ]
    assert len(classes) == 2

    def euler_xyz_from_quat(quat: Any) -> tuple[Any, Any, Any]:
        w, x, y, z = quat.unbind(-1)
        roll = torch.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
        pitch = torch.asin(torch.clamp(2 * (w * y - z * x), -1, 1))
        yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        return roll, pitch, yaw

    namespace = dict(torch=torch, math=math, euler_xyz_from_quat=euler_xyz_from_quat)
    exec(compile(ast.Module(body=classes, type_ignores=[]), str(source), "exec"), namespace)
    return torch, namespace


def test_controller_differential_against_frozen_reference_class_ast():
    torch, namespace = _frozen_torch_controller()
    rng = np.random.default_rng(5147)
    n = 4096
    quat = np.asarray(Rotation.from_euler("xyz", jnp.array(rng.uniform(-1, 1, (n, 3)))).as_quat())
    omega = rng.uniform(-5, 5, (n, 3)).astype(np.float32)
    action = rng.uniform(-1, 1, (n, 4)).astype(np.float32)
    action[:, 3] = rng.uniform(1e-4, 1 - 1e-4, n)
    action[:32, 3] = 0
    action[32:64, 3] = 1
    mass = rng.uniform(0.049 * 0.8, 0.049 * 1.2, n).astype(np.float32)
    dynamics = namespace["QuadrotorDynamics"](
        num_envs=n,
        mass=torch.tensor(mass),
        inertia=torch.tensor(np.array([2.16e-5, 2.16e-5, 4.33e-5], np.float32))
        * torch.tensor(mass[:, None] / 0.049),
        arm_l=torch.full((n,), 0.046),
    )
    reference = namespace["Quadrotor"](
        dynamics=dynamics,
        Krp_ang=[20.0, 20.0],
        Kdrp_ang=[0.5, 0.5],
        Kinv_ang_vel_tau=[20.0, 20.0, 15.0],
    )
    state = torch.zeros((n, 19))
    state[:, 3:7] = torch.tensor(quat[:, [3, 0, 1, 2]])
    state[:, 10:13] = torch.tensor(omega)
    force_ref, torque_ref = reference.compute_control(state, torch.tensor(action), 1 / 150)
    force, torque = jax.jit(controller_wrench)(
        jnp.array(quat), jnp.array(omega), jnp.array(action), jnp.array(mass)
    )
    np.testing.assert_allclose(force, force_ref.numpy(), atol=1.5e-7, rtol=2e-6)
    np.testing.assert_allclose(torque, torque_ref.numpy(), atol=1e-8, rtol=3e-5)
    assert float(MAX_THRUST) == pytest.approx(float(dynamics.thrust_max_[0]), abs=1e-7)
    assert np.isfinite(force).all() and np.isfinite(torque).all()


def _data(
    omega: Any = (0, 0, 0),
    force: Any = (0, 0, 0),
    torque: Any = (0, 0, 0),
    quat: Any = (0, 0, 0, 1),
) -> SimpleNamespace:
    state = SimState.create(1, 1, jax.devices("cpu")[0]).replace(
        ang_vel=jnp.array([[omega]], jnp.float32),
        force=jnp.array([[force]], jnp.float32),
        torque=jnp.array([[torque]], jnp.float32),
        quat=jnp.array([[quat]], jnp.float32),
    )
    inertia = jnp.diag(jnp.array([2e-5, 3e-5, 4e-5]))
    params = SimpleNamespace(
        mass=jnp.array([[[0.0522]]]),
        J=inertia,
        J_inv=jnp.linalg.inv(inertia),
        gravity_vec=jnp.array([0.0, 0.0, -9.81]),
    )
    return SimpleNamespace(states=state, params=params)


def test_direct_wrench_has_no_motor_lag_or_linear_drag():
    data = _data(force=(0, 0, 0.0522 * 9.81))
    data.states = data.states.replace(vel=jnp.array([[[3.0, -4.0, 2.0]]]))
    deriv = wrench_dynamics(data, com=jnp.zeros(3), angular_damping=0.05)
    np.testing.assert_allclose(deriv.acc, 0, atol=1e-6)
    np.testing.assert_array_equal(deriv.rotor_acc, 0)
    np.testing.assert_array_equal(deriv.vel, data.states.vel)


def test_com_offset_torque_and_root_acceleration_are_consistent():
    com = jnp.array([0.0, 0.0, 0.002])
    data = _data(force=(0.01, 0.02, 0.0522 * 9.81))
    deriv = wrench_dynamics(data, com=com, angular_damping=0)
    expected_alpha = np.linalg.solve(
        np.asarray(data.params.J), -np.cross(np.asarray(com), np.asarray(data.states.force[0, 0]))
    )
    np.testing.assert_allclose(deriv.ang_acc[0, 0], expected_alpha, atol=2e-7)
    expected_com_accel = np.array([0.01 / 0.0522, 0.02 / 0.0522, 0])
    np.testing.assert_allclose(
        deriv.acc[0, 0] + np.cross(expected_alpha, np.asarray(com)), expected_com_accel, atol=1e-6
    )


def test_gyroscopic_and_damping_terms_use_inertia_and_body_rates():
    omega = np.array([1.0, 2.0, 3.0])
    data = _data(omega=omega)
    deriv = wrench_dynamics(data, com=jnp.zeros(3), angular_damping=0.05)
    inertia = np.asarray(data.params.J)
    expected = np.linalg.solve(inertia, -np.cross(omega, inertia @ omega)) - 0.05 * omega
    np.testing.assert_allclose(deriv.ang_acc[0, 0], expected, rtol=2e-6)


def test_profile_validation_preserves_historical_native_default():
    assert EnvConfig().dynamics_profile == "native"
    assert EnvConfig().integrator == "rk4"
    config = EnvConfig(dynamics_profile="crazyrl_wrench", integrator="symplectic_euler")
    assert config.crazyrl_mass == 0.0522
    with pytest.raises(ValueError, match="symplectic_euler"):
        EnvConfig(dynamics_profile="crazyrl_wrench")
    with pytest.raises(ValueError, match="native"):
        EnvConfig(dynamics_profile="crazyrl_wrench", integrator="symplectic_euler", model_params={})


def test_actual_sim_pipeline_uses_immediate_force_and_does_not_snap_floor():
    from crazyflow.tof.env import ToFEnv

    cfg = EnvConfig(
        dynamics_profile="crazyrl_wrench",
        integrator="symplectic_euler",
        domain_randomization=False,
        observation_noise=False,
        num_maps=1,
        map_size=4,
    )
    env = ToFEnv(cfg, num_envs=1, device="cpu")
    state = env.template.states.replace(
        pos=jnp.array([[[0.0, 0.0, -0.1]]]), force=jnp.zeros((1, 1, 3))
    )
    following = jax.jit(lambda x: env._sim_step(x, n_steps=1))(env.template.replace(states=state))
    np.testing.assert_allclose(following.states.vel[0, 0], [0, 0, -9.81 / 150], atol=1e-7)
    assert following.states.pos[0, 0, 2] < -0.1
    immediate = env._sim_step(
        env.template.replace(
            states=state.replace(force=jnp.array([[[0.0, 0.0, float(MAX_THRUST) / 2]]]))
        ),
        n_steps=1,
    )
    np.testing.assert_allclose(
        immediate.states.vel[0, 0, 2],
        (float(MAX_THRUST) / (2 * cfg.crazyrl_mass) - 9.81) / 150,
        atol=1e-7,
    )
    assert float(env.nominal_params.mass[0]) == pytest.approx(0.0522)
    frozen = env.effective_config()
    assert frozen["dynamics_profile"] == "crazyrl_wrench"
    assert frozen["model_params"] is None
    assert tuple(frozen["crazyrl_com"]) == cfg.crazyrl_com
    EnvConfig(**frozen)


@pytest.fixture
def reference_timing_env(monkeypatch: pytest.MonkeyPatch) -> ToFEnv:
    from crazyflow.tof.env import ToFEnv

    env = ToFEnv(
        EnvConfig(
            dynamics_profile="crazyrl_wrench",
            integrator="symplectic_euler",
            domain_randomization=False,
            observation_noise=False,
            num_maps=1,
            map_size=4,
        ),
        num_envs=1,
        device="cpu",
    )
    # Isolate DirectRLEnv ordering from motion/sensing. This is an environment
    # transition regression, not a learner or training smoke run.
    monkeypatch.setattr(env, "_physics", lambda state, action: (state, jnp.zeros((1,), bool)))
    monkeypatch.setattr(env, "_observe", lambda state: state)
    return env


def test_reference_success_reward_precedes_done_by_one_step(reference_timing_env: ToFEnv):
    env = reference_timing_env
    state = env._reset(jax.random.PRNGKey(914))
    state = state.replace(goal=state.sim.states.pos[:, 0])
    following, first = env._step(state, jnp.zeros((1, 4)))
    assert first.success[0] and not first.done[0]
    assert first.reward_components[0, -1] == env.cfg.reward_success
    _, second = env._step(following, jnp.zeros((1, 4)))
    assert second.success[0] and second.done[0]
    assert second.reward_components[0, -1] == 0


def test_reference_timeout_reset_keeps_fifo_and_wind_history(reference_timing_env: ToFEnv):
    env = reference_timing_env
    state = env._reset(jax.random.PRNGKey(913))
    buffer = jnp.arange(state.action_buffer.size, dtype=jnp.float32).reshape(
        state.action_buffer.shape
    )
    wind = jnp.array([[0.4, -0.2, 0.1]])
    state = state.replace(
        steps=jnp.full((1,), env.cfg.max_episode_steps - 2),
        goal=state.sim.states.pos[:, 0] + jnp.array([3, 0, 0]),
        action_buffer=buffer,
        wind=wind,
        wind_mean=wind,
    )
    following, result = env._step(state, jnp.zeros((1, 4)))
    assert result.truncated[0] and result.episode_length[0] == env.cfg.max_episode_steps - 1
    np.testing.assert_array_equal(following.action_buffer, buffer)
    np.testing.assert_array_equal(following.wind, 0)
    np.testing.assert_array_equal(following.wind_mean, wind)
    np.testing.assert_array_equal(following.critic_history[:, -1, 34:37], wind * 30)


def test_reference_instability_detected_in_observations_terminates_next_step(
    reference_timing_env: ToFEnv,
):
    env = reference_timing_env
    state = env._reset(jax.random.PRNGKey(915))
    state = state.replace(
        goal=state.sim.states.pos[:, 0] + jnp.array([3, 0, 0]),
        sim=state.sim.replace(
            states=state.sim.states.replace(ang_vel=jnp.array([[[130.0, 0.0, 0.0]]]))
        ),
    )
    following, first = env._step(state, jnp.zeros((1, 4)))
    assert first.instability[0] and not first.done[0]
    # The reason must remain attributable when the measured rate recovers
    # before the delayed reference termination is consumed.
    following = following.replace(
        sim=following.sim.replace(states=following.sim.states.replace(ang_vel=jnp.zeros((1, 1, 3))))
    )
    _, second = env._step(following, jnp.zeros((1, 4)))
    assert second.instability[0] and second.done[0]
