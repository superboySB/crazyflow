"""Check deployment boundaries, gradient paths and exact stage freezing."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rgb_yopo import data, infer, model, train, world


def test_geometry_shared_by_two_renderers_and_contact():
    boxes = jnp.array([[3.0, 0, 0, 1, 1, 1, 0.8, 0.2, 0.1], [5, 0, 0, 0.5, 2, 2, 0.1, 0.5, 0.3]])
    rgb, depth = world.render(boxes, jnp.zeros(3), jnp.eye(3))
    np.testing.assert_allclose(depth[23, 39], 2.0)
    assert depth[0, 0] == world.FAR and rgb[23, 39, 0] > rgb[23, 39, 1]
    points = jnp.array([[0.0, 0, 0], [1.9, 0, 0], [3.0, 0, 0], [3.0, 1.3, 1.4]])
    np.testing.assert_allclose(world.clearance(boxes, points), [1.9, 0, -1.1, 0.4], atol=2e-6)
    for name in world.SCENES:
        a, start, goal = world.scene(name, 13)
        assert (a[:, 3:6] > 0).all()
        np.testing.assert_array_equal(world.scene(name, 13)[0], a)
        assert world.clearance(a, np.stack((start, goal))).min() > 0


def test_registered_splats_do_not_change_offline_labels():
    key = jax.random.key(140)
    ray = jax.jit(lambda k: data.sample(k, 2))(key)
    mixed = jax.jit(lambda k: data.sample(k, 2, splat_count=1))(key)
    for key in ("boxes", "obs", "pose", "pos", "rot", "depth"):
        np.testing.assert_allclose(ray[key], mixed[key], atol=1e-5)
    np.testing.assert_allclose(ray["images"][1], mixed["images"][1], atol=1e-5)
    assert jnp.mean(jnp.abs(ray["images"][0] - mixed["images"][0])) > 0.01


def test_training_partitions_and_backpropagation():
    batch = jax.jit(lambda key: data.sample(key, 2))(jax.random.key(8))
    params = jax.device_put(model.initialize(37))
    params["rgb"]["cnn"] = model.transfer(params["depth"])
    for stage, wanted in (
        ("expert", {"plan", "depth"}),
        ("transfer", {"rgb", "auxiliary"}),
        ("adapt", {"plan"}),
    ):
        learn, fixed = train.partition(stage, params)
        assert set(learn) == wanted and set(fixed) == set(params) - wanted

        def loss(p, frozen, values):
            return train.objective(stage, {**p, **frozen}, values)[0]

        value, grad = jax.jit(jax.value_and_grad(loss))(learn, fixed, batch)
        assert np.isfinite(value)
        for tree in grad.values():
            delta = np.concatenate([np.asarray(x).ravel() for x in jax.tree.leaves(tree)])
            assert np.isfinite(delta).all() and np.linalg.norm(delta) > 1e-6
        if stage == "transfer":
            assert np.linalg.norm(np.asarray(grad["rgb"]["pose"]["w"])) > 1e-6


def test_exported_policy_caches_only_pre_pose_features(tmp_path):
    params = model.initialize(8)
    rgb = {k: params[k] for k in ("rgb", "plan")}
    path = tmp_path / "policy.npz"
    model.save(path, rgb)
    with pytest.raises(ValueError):
        model.load(path, ("depth", "plan"))
    policy = model.load(path, ("rgb", "plan"))
    batch = jax.jit(lambda key: data.sample(key, 2))(jax.random.key(13))
    images, pose, obs = (batch[k] for k in ("images", "pose", "obs"))
    result = jax.jit(infer.infer)(policy, images, pose, obs)
    current = jax.jit(model.encode)(policy["rgb"], images[:, 1])
    previous = jax.jit(model.encode)(policy["rgb"], images[:, 0])
    cached = jax.jit(infer.cached)(policy, previous, current, pose, obs)
    for key in result:
        np.testing.assert_allclose(result[key], cached[key], atol=5e-5, rtol=1e-5)
    assert set(policy) == {"rgb", "plan"}
    changed = jax.jit(infer.cached)(policy, current, current, pose, obs)
    assert not np.allclose(cached["scores"], changed["scores"])
    ratio = 1.2
    scaled = jax.jit(infer.cached)(
        policy, previous, current, pose, obs * jnp.array([ratio, ratio**2, 1])[:, None], ratio
    )
    np.testing.assert_allclose(cached["costs"], scaled["costs"], atol=3e-5)
    np.testing.assert_allclose(
        cached["endpoints"] * infer.scale(ratio), scaled["endpoints"], atol=3e-5
    )
