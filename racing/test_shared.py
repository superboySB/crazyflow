"""Exact common-prefix reuse changes only the outer actor learning-rate recipe."""

import json
from dataclasses import fields, replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from racing.config import Config
from racing.experiment import (
    file_sha,
    load_checkpoint,
    prepare_shared,
    save_checkpoint,
    shared_identity,
    tree_sha,
)
from racing.networks import norm_init
from racing.ppo import PolicyState, optimizer


def assert_same_tree(left, right):
    assert jax.tree.structure(left) == jax.tree.structure(right)
    for old, new in zip(jax.tree.leaves(left), jax.tree.leaves(right), strict=True):
        np.testing.assert_array_equal(old, new)


@pytest.fixture
def source_shared(tmp_path):
    # No physics or reference parser is involved in the reuse branch. A local
    # byte fixture still exercises the actual reference identity check.
    reference = tmp_path / "reference.npz"
    reference.write_bytes(b"tiny trusted reference fixture\x00\x01")
    cfg = replace(
        Config(),
        reference=str(reference),
        num_envs=2,
        warmup_steps=8,
        wm_only_steps=0,
        replay_steps=8,
    )
    params = {
        "net": {"params": {"kernel": jnp.arange(8, dtype=jnp.float32).reshape(2, 4)}},
        "log_std": jnp.array([-1.0, -2.0, -3.0, -4.0]),
    }
    opt = optimizer(cfg.actor_lr, cfg.grad_clip)
    gradients = jax.tree.map(jnp.ones_like, params)
    _, opt_state = opt.update(gradients, opt.init(params), params)
    actor = PolicyState(params, opt_state)
    prefix = {
        "x": jnp.arange(68, dtype=jnp.float32).reshape(2, 2, 17),
        "u": jnp.arange(16, dtype=jnp.float32).reshape(2, 2, 4),
        "done": jnp.array([[False, True], [True, False]]),
    }
    env = {
        "x": prefix["x"][-1],
        "f": jnp.array([5, 8], dtype=jnp.int32),
        "prev_a": jnp.full((2, 4), 0.125),
    }
    evaluation_state = {
        "x": jnp.arange(51, dtype=jnp.float32).reshape(3, 17),
        "f": jnp.zeros(3, dtype=jnp.int32),
        "prev_a": jnp.zeros((3, 4)),
    }
    payload = {
        "identity": shared_identity(cfg),
        "initial_actor": actor,
        "actor_initial_hash": tree_sha(actor.params),
        "norm": norm_init(77).replace(
            mean=jnp.linspace(-1.0, 1.0, 77), var=jnp.linspace(0.1, 2.0, 77), count=jnp.array(123.0)
        ),
        "prefix": prefix,
        "env": env,
        "collection_key": jax.random.PRNGKey(7),
        "evaluation_state": evaluation_state,
        "eval_initial_hash": tree_sha(evaluation_state),
        "prefix_hash": tree_sha(prefix),
        "warmup_transitions": 16,
        "compilation_seconds": 1.25,
        "collection_seconds": 0.5,
        "preparation_seconds": 1.875,
    }
    source = tmp_path / "source"
    save_checkpoint(source / "shared.pkl", payload)
    return cfg, source, payload


@pytest.mark.parametrize("source_is_file", [False, True])
def test_reuse_preserves_all_data_adam_and_charged_preparation(
    source_shared, tmp_path, source_is_file
):
    cfg, source, original = source_shared
    new_cfg = replace(cfg, actor_lr_final=3e-5)
    source_file = source / "shared.pkl"
    source_bytes = source_file.read_bytes()
    old_identity = shared_identity(cfg)
    target = tmp_path / "target"
    reused = prepare_shared(
        new_cfg, None, target, reuse_prefix_from=source_file if source_is_file else source
    )

    assert reused["identity"] == shared_identity(new_cfg)
    old_config = reused["reused_initialization"]["original_identity"]["config"]
    new_config = reused["identity"]["config"].copy()
    assert "actor_lr_final" not in new_config
    assert new_config == old_config
    assert new_cfg.dictionary()["actor_lr_final"] == 3e-5
    assert old_identity == original["identity"] == shared_identity(cfg)
    assert "actor_lr_final" not in original["identity"]["config"]
    assert source_file.read_bytes() == source_bytes
    assert reused["reused_initialization"]["source_sha256"] == file_sha(source_file)
    assert reused["reused_initialization"]["original_identity"] == old_identity

    for key, old in original.items():
        if key == "identity":
            continue
        assert_same_tree(reused[key], old)
    for key in ("initial_actor", "norm", "prefix", "env", "collection_key", "evaluation_state"):
        assert tree_sha(reused[key]) == tree_sha(original[key])
    assert_same_tree(reused["initial_actor"].opt_state, original["initial_actor"].opt_state)
    assert reused["preparation_seconds"] == original["preparation_seconds"]

    record = json.loads((target / "shared.json").read_text())
    assert record["preparation_seconds"] == original["preparation_seconds"]
    assert record["compilation_seconds"] == original["compilation_seconds"]
    assert record["collection_seconds"] == original["collection_seconds"]
    assert record["reused_initialization"]["source_sha256"] == file_sha(source_file)
    # Loading an already cloned target without reuse remains the normal API;
    # task=None ensures no collector or environment is invoked by accident.
    loaded = prepare_shared(new_cfg, None, target)
    assert_same_tree(loaded, reused)
    assert_same_tree(load_checkpoint(target / "shared.pkl"), reused)


def test_reuse_refuses_existing_target_without_overwriting(source_shared, tmp_path):
    cfg, source, _ = source_shared
    cfg = replace(cfg, actor_lr_final=3e-5)
    target = tmp_path / "target"
    prepare_shared(cfg, None, target, reuse_prefix_from=source)
    before = (target / "shared.pkl").read_bytes()
    with pytest.raises(FileExistsError):
        prepare_shared(cfg, None, target, reuse_prefix_from=source)
    assert (target / "shared.pkl").read_bytes() == before


@pytest.mark.parametrize(
    "field_name", [f.name for f in fields(Config) if f.name != "actor_lr_final"]
)
def test_reuse_rejects_every_other_configuration_change(source_shared, tmp_path, field_name):
    cfg, source, _ = source_shared
    previous = getattr(cfg, field_name)
    if isinstance(previous, tuple):
        different = (previous[0] + 1, *previous[1:])
    elif isinstance(previous, str):
        different = previous + ".changed"
        if field_name == "reference":
            # Even a different path containing identical bytes is a recipe
            # change; reference-content mutation is tested independently.
            Path(different).write_bytes(Path(previous).read_bytes())
    else:
        different = previous + 1
    changed = replace(cfg, actor_lr_final=3e-5, **{field_name: different})
    target = tmp_path / "target"
    with pytest.raises(ValueError):
        prepare_shared(changed, None, target, reuse_prefix_from=source)
    assert not (target / "shared.pkl").exists()


def test_reuse_rejects_changed_reference_bytes(source_shared, tmp_path):
    cfg, source, _ = source_shared
    Path(cfg.reference).write_bytes(b"different reference contents")
    target = tmp_path / "target"
    with pytest.raises(ValueError):
        prepare_shared(replace(cfg, actor_lr_final=3e-5), None, target, reuse_prefix_from=source)
    assert not (target / "shared.pkl").exists()


@pytest.mark.parametrize("name", ["initial_actor", "prefix", "evaluation_state"])
def test_reuse_rejects_tampered_hashed_data(source_shared, tmp_path, name):
    cfg, source, _ = source_shared
    payload = load_checkpoint(source / "shared.pkl")
    if name == "initial_actor":
        actor = payload[name]
        params = {**actor.params, "log_std": actor.params["log_std"].at[0].add(1.0)}
        payload[name] = actor.replace(params=params)
    else:
        payload[name] = {**payload[name], "x": payload[name]["x"].at[0].add(1.0)}
    save_checkpoint(source / "shared.pkl", payload)
    target = tmp_path / "target"
    with pytest.raises(ValueError):
        prepare_shared(replace(cfg, actor_lr_final=3e-5), None, target, reuse_prefix_from=source)
    assert not (target / "shared.pkl").exists()
