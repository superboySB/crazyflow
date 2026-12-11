"""Recipe inheritance and the boundary between shared data and actor schedules."""

from dataclasses import replace

import pytest

from racing.config import Config, load_config
from racing.experiment import shared_identity


def test_all_method_files_resolve_to_the_same_shared_protocol():
    recipes = {
        name: load_config(f"racing/configs/{name}.toml")
        for name in ("ppo", "bptt", "supertrack", "supermimic")
    }
    first = recipes["ppo"]
    assert first.actor_lr_final is None
    for name, cfg in recipes.items():
        assert cfg.common_dictionary() == first.common_dictionary()
        assert cfg.save_every == 0
        assert (cfg.warmup_steps + cfg.wm_only_steps + cfg.iterations * cfg.collect_steps) * (
            cfg.num_envs
        ) == 2_182_144
        if name != "ppo":
            assert cfg.actor_lr_final == 3e-5


def test_nested_configuration_resolves_relative_to_its_file(tmp_path):
    nested = tmp_path / "recipes"
    nested.mkdir()
    (tmp_path / "common.toml").write_text("actor_lr = 0.0002\n")
    (nested / "method.toml").write_text('base = "../common.toml"\nactor_lr_final = 0.00002\n')
    cfg = load_config(nested / "method.toml")
    assert cfg.actor_lr == 2e-4
    assert cfg.actor_lr_final == 2e-5


def test_configuration_inheritance_rejects_cycles_and_unknown_keys(tmp_path):
    first, second = tmp_path / "a.toml", tmp_path / "b.toml"
    first.write_text('base = "b.toml"\n')
    second.write_text('base = "a.toml"\n')
    with pytest.raises(ValueError, match="cycle"):
        load_config(first)
    second.write_text("not_a_setting = 1\n")
    with pytest.raises(ValueError, match="Unknown settings"):
        load_config(first)


def test_shared_identity_excludes_schedule_but_retains_task_and_budget():
    cfg = Config()
    assert shared_identity(cfg) == shared_identity(replace(cfg, actor_lr_final=3e-5))
    assert shared_identity(cfg) != shared_identity(replace(cfg, seed=1))
    assert shared_identity(cfg) != shared_identity(replace(cfg, iterations=1024))
