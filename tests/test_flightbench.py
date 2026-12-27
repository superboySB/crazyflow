"""Regression checks on the original FlightBench endpoints, scoring and CF21B dynamics."""

from pathlib import Path

import jax
import jax.numpy as j
import numpy as np
import pytest

from flightbench import difficulty, env, evaluate, maps, plant, student, train


@pytest.fixture(scope="module")
def bank():
    if not Path(maps.DEFAULT).exists():
        pytest.fail("Run ./dani maps before the flight tests")
    return env.load()


@pytest.fixture(scope="module")
def checker(bank):
    return evaluate.Checker(maps.DEFAULT)


def test_official_cases(bank):
    expected = [
        [14, 14, 2],
        [10, -12.5, 2],
        [14, -14, 2],
        [-4.2, -9.5, 2.5],
        [7, -12, 2.5],
        [10.5, 5.4, 2.5],
        [-6, -6, 4],
        [-6, -6, 1.5],
    ]
    np.testing.assert_allclose(bank["goal"], expected)
    np.testing.assert_equal(np.asarray(bank["n_gates"]), [1, 1, 1, 1, 1, 2, 2, 4])
    assert float(bank["gates"][3, 0, 1]) == -10.5
    assert float(bank["start"][6, 2]) == pytest.approx(2.07)
    np.testing.assert_equal(np.asarray(bank["sid"]), maps.MAP_ID)
    with np.load(maps.DEFAULT) as raw:
        actual = [len(maps.cloud(raw, i)) for i in range(5)]
        assert actual == [765680, 776516, 803914, 1029761, 390160]
        angles = [difficulty.aol(raw[f"polyline{i}"], raw["gates"][i]) for i in range(8)]
        np.testing.assert_allclose(
            angles, [0.00076, 0.0016, 0.0057, 0.0014, 0.01, 0.61, 0.08, 0.94], rtol=0.11
        )


def test_hover_and_batch_consistency(bank):
    model = plant.setup(plant.tables())
    f = env.spawn(bank, model, jax.random.key(1), 8, "nominal")
    cmd = j.zeros((8, 4)).at[:, 2].set(bank["yaw"]).at[:, 3].set(model[0]["mass"] * 9.81)
    b, path = plant.advance(model, f.body, cmd, f.mass, f.wind)
    assert path.shape == (40, 8, 3)
    np.testing.assert_allclose(b.pos, f.body.pos, atol=2e-5)
    np.testing.assert_allclose(b.vel, 0.0, atol=2e-5)
    f = env.spawn(bank, model, jax.random.key(12), 8, "storm")
    single = jax.tree.map(lambda x: x[3:4], f)
    many, _ = env.transition(bank, model, f, j.zeros((8, 4)))
    one, _ = env.transition(bank, model, single, j.zeros((1, 4)))
    np.testing.assert_allclose(many.body.pos[3], one.body.pos[0], atol=1e-5)
    np.testing.assert_allclose(many.body.vel[3], one.body.vel[0], atol=1e-5)


def test_student_cannot_read_reference(bank):
    model = plant.setup(plant.tables())
    f = env.spawn(bank, model, jax.random.key(2), 8, "gust")
    sparse = {k: v for k, v in bank.items() if k in ("gates", "goal", "bounds", "sid", "field")}
    x = student.observe(sparse, f, "vision")
    assert x.shape == (8, 96)
    np.testing.assert_equal(np.asarray(x), np.asarray(student.observe(bank, f, "vision")))
    np.testing.assert_allclose(env.rays(sparse, f).shape, (8, 45))
    cmd = env.command(bank, model, f, j.zeros((8, 4)))
    restored = student.decode(model, f.body, student.label(model, f.body, cmd))
    np.testing.assert_allclose(restored, cmd, atol=2e-6)


def test_exact_surface_filter(checker):
    rng = np.random.default_rng(6)
    for scene in range(8):
        sid = maps.MAP_ID[scene]
        raw = checker.trees[sid]
        xyz = raw.data[rng.integers(len(raw.data), size=256)]
        points = xyz + rng.uniform(-0.20, 0.20, xyz.shape)
        lo, hi = checker.data["bounds"][sid]
        points = np.clip(points, lo + 0.16, hi - 0.16)
        dist = raw.query(points)[0]
        order = np.argsort(-dist)
        got, limit = checker.collision(points[order], scene)
        assert limit == len(points)
        assert got == evaluate.first(dist[order] < 0.15)
        out = points.copy()
        out[0] = lo
        assert checker.collision(out, scene)[1] == 0


def test_ordered_gates_and_ros_target(checker):
    # A synthetic teleport is only used to isolate gate logic from the controller.
    # Skip the first waypoint and finish inside 1.5 m. The two scores must differ.
    data = checker.data
    launch = np.array([7.0, -8.5, 2.0])
    trace = np.zeros((40, 13))
    trace[:, 0] = np.arange(40) * 0.01
    x = np.vstack([launch, launch + [0, 0.35, 0], data["goal"][7]])
    p = np.repeat(x, [30, 70, 100], axis=0)
    r = checker.score(p, trace, 7, launch)
    assert r["benchmark"] and not r["success"] and r["passed"] == 0
    x = np.vstack([launch, data["gates"][7]])
    r = checker.score(np.repeat(x, 40, axis=0), trace, 7, launch)
    assert r["success"] and r["passed"] == 4
    # A single physical tick of contact ends the flight.
    p = np.repeat(x, 40, axis=0)
    tree = checker.trees[4]
    p[75] = tree.data[tree.query([2.9, 3.0, 3.0])[1]]
    r = checker.score(p, trace, 7, launch)
    assert r["hit"] and r["stop"] == 75 and not r["benchmark"]


def test_motion_and_credit_assignment():
    trace = np.zeros((501, 13))
    trace[:, 0] = np.arange(len(trace)) * 0.02
    trace[:, 10] = np.arange(len(trace)) * 0.01
    metrics = evaluate.motion(trace, 49, 2500)
    assert metrics["curvature"] == 0
    assert metrics["speed"] == pytest.approx(2.0, abs=0.005)
    # Upstream five-point jerk uses 0.04/5 rather than the physical 0.01 s.
    expected = (499 - 10) * 0.008 * 1.25**2 / metrics["length"]
    assert metrics["jerk"] == pytest.approx(expected)
    adv = train.gae(
        j.array([1.0, 2.0, 3.0]), j.array([False, True, False]), j.zeros(3), j.array(1.0)
    )
    np.testing.assert_allclose(adv, [1 + 0.992 * 0.95 * 2, 2, 3 + 0.992], atol=1e-6)


def test_fast_spline_gradient():
    from scipy.spatial import cKDTree

    from flightbench import fast

    rng = np.random.default_rng(55)
    controls = rng.normal(size=(16, 3)) * 0.25
    gates = np.array([[0.8, 0.3, 0.8], [0.3, 0.5, 0.2]])
    tree = cKDTree(rng.normal(size=(80, 3)) * 0.4)
    function = fast.objective(controls, gates, tree)
    x = controls[3:-3].ravel()
    _, gradient = function(x)
    for direction in rng.normal(size=(10, len(x))):
        step = direction * 1.0e-6
        difference = (function(x + step)[0] - function(x - step)[0]) / (2.0e-6)
        assert gradient @ direction == pytest.approx(difference, rel=1.0e-6, abs=1.0e-5)


def test_mpc_optimum_and_limits():
    from flightbench import mpc

    nominal = np.zeros((env.LIMIT, 9))
    nominal[:, 2] = 2.0
    qp = {k: j.asarray(v[:3]) for k, v in mpc.condense(nominal).items()}
    error = np.zeros((3, 9), np.float32)
    error[1, 1] = 0.03
    error[2, :3] = 100.0
    controls = np.asarray(mpc.solve(qp, j.asarray(error)))
    np.testing.assert_allclose(controls[0], np.tile([9.8066, 0, 0, 0], 10), atol=1e-5)
    assert (controls >= mpc.MIN - 1e-6).all() and (controls <= mpc.MAX + 1e-6).all()
    # An interior solution must have a zero condensed gradient.
    gradient = qp["h"][1] @ (controls[1] - qp["feed"][1]) + qp["g"][1] @ error[1]
    np.testing.assert_allclose(gradient, 0.0, atol=1e-6)


def test_transfer_and_residual_inputs(bank):
    from flightbench import net

    selected = train.transfer_bank(bank)
    np.testing.assert_array_equal(
        np.asarray(selected["start"]), np.asarray(bank["start"])[[0, 1, 3, 6]]
    )
    np.testing.assert_array_equal(selected["field"][2], bank["field"][3])
    assert len(selected["field"]) == 4
    model = plant.setup(plant.tables())
    f = env.spawn(selected, model, jax.random.key(12), 8, "storm")
    assert f.scene.tolist() == [0, 1, 2, 3, 0, 1, 2, 3]
    # Only the next gate and final goal are exposed to the no-depth actor.
    prior = student.init(jax.random.key(191), 51)
    minimal = {key: selected[key] for key in ("gates", "goal")}
    minimal["prior"] = prior
    obs = train.actor_input(minimal, f, "imu_rl")
    assert obs.shape == (8, 56)
    zero = net.init(jax.random.key(919), 56, 4)
    zero = zero[:-1] + ((j.zeros_like(zero[-1][0]), -net.SHIFT),)
    plain = student.command(minimal, model, f, prior, "imu")
    corrected = student.command(minimal, model, f, prior + zero, "imu_rl")
    np.testing.assert_allclose(corrected, plain, atol=1.0e-6)


def test_delayed_actuation_and_parametric_shift(bank):
    from flightbench import shifts

    model = plant.setup(plant.tables())
    f = env.spawn(bank, model, jax.random.key(16), 8, "gust")
    cmd = env.command(bank, model, f, j.zeros_like(f.previous))
    old = f.previous
    delayed = shifts.schedule(old, cmd, 20)
    assert delayed.shape == (40, 8, 4)
    np.testing.assert_equal(np.asarray(delayed[:10]), np.broadcast_to(old, (10, 8, 4)))
    np.testing.assert_equal(np.asarray(delayed[10:]), np.broadcast_to(cmd, (30, 8, 4)))
    b, _ = plant.advance(model, f.body, cmd, f.mass, f.wind)
    c, _ = plant.advance(model, f.body, shifts.schedule(old, cmd, 0), f.mass, f.wind)
    np.testing.assert_allclose(c.pos, b.pos, atol=1e-6)
    np.testing.assert_allclose(c.vel, b.vel, atol=1e-6)
    varied, control = shifts.perturb(model, 0.75, 1.25)
    assert control is model[1]
    np.testing.assert_allclose(varied["J_inv"] @ varied["J"], np.eye(3), atol=1e-6)
    np.testing.assert_allclose(varied["drag_matrix"], 0.75 * model[0]["drag_matrix"])


def test_predictor_cannot_read_actual_disturbance(bank):
    from flightbench import shifts

    model = plant.setup(plant.tables())
    f = env.spawn(bank, model, jax.random.key(42), 8, "gust")
    wrong = f._replace(wind=f.wind + 1.0, mass=f.mass * 2, gust=-f.gust)
    last = env.command(bank, model, f, f.previous)
    weights = student.init(jax.random.key(1024), 96)
    sparse = {key: bank[key] for key in ("sid", "bounds", "field", "gates", "goal")}
    a = shifts.predict(sparse, model, weights, f, "vision", last)
    b = shifts.predict(sparse, model, weights, wrong, "vision", last)
    np.testing.assert_array_equal(a[1], b[1])


def test_speed_cap_only_changes_velocity(bank):
    from flightbench import net

    model = plant.setup(plant.tables())
    f = env.spawn(bank, model, jax.random.key(99), 8, "gust")
    actor = net.init(jax.random.key(26), 58, 4)
    actor = actor[:-1] + ((actor[-1][0], j.array([4.0, 0.1, 0.2, -0.1])),)
    original, _ = evaluate.policy(bank, model, actor, f, "route")
    limited, _ = evaluate.policy(bank, model, actor, f, "guard")
    plan = evaluate.planner(bank, f, "bend")
    np.testing.assert_allclose(limited[:, 0], np.minimum(original[:, 0], plan[:, 0]))
    np.testing.assert_array_equal(limited[:, 1:], original[:, 1:])
    centered, _ = evaluate.policy(bank, model, actor, f, "center_guard")
    np.testing.assert_array_equal(centered[:, 1:3], j.zeros((8, 2)))
    np.testing.assert_array_equal(centered[:, [0, 3]], limited[:, [0, 3]])
