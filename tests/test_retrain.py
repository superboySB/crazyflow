"""Check dependency resolution without running a training job."""

import hashlib
import json
import sys
from pathlib import Path

import pytest

from cinema import retrain

COMMON = dict(seed=4, pool=20, batch=10, horizon=100, steps=60, interval=10, lr=0.001)
TRACK = dict(COMMON, mode="local", count=5, speed=4.0, end_speed=12.0, stages=3)
PPO = dict(TRACK, style="track", std=0.12, init=None, continuous=False)
BPTT = dict(TRACK, radius=0.8, decay=0.98, safety=1.0, init=None)


def run(path, cfg, **options):
    path.mkdir(exist_ok=True)
    contents = dict(cfg, out="outputs/not-used", device="cuda:0", update_names=[], **options)
    (path / "config.json").write_text(json.dumps(contents))
    return path


def test_shared_stage_graph_and_cli(tmp_path, monkeypatch, capsys):
    source = run(tmp_path / "ppo-local", PPO)
    child = run(tmp_path / "near", BPTT, guard=True, init="outputs/ppo-local/stage1.npz")
    other = run(tmp_path / "extra", PPO, init="outputs/ppo-local/actor.npz", continuous=True)
    tip = run(tmp_path / "tip", PPO, init="outputs/near/actor.npz")
    out = tmp_path / "refit"
    requests = [tip, other, source, child]
    commands = retrain.plan(requests, out)
    assert [Path(c[-1]) for c in commands] == [
        out / n for n in ("ppo-local", "near", "tip", "extra")
    ]
    assert "--end-speed" in commands[0] and "--continuous" not in commands[0]
    assert "--guard" in commands[1] and "--continuous" in commands[3]
    assert commands[1][2] == "cinema.direct_bptt"
    assert str(out / "ppo-local/stage1.npz") in commands[1]
    assert str(out / "near/actor.npz") in commands[2]
    assert not out.exists()

    calls = []
    monkeypatch.setattr(retrain.subprocess, "run", lambda cmd, check: calls.append((cmd, check)))
    argv = ["cinema.retrain", *map(str, requests), "--out", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    retrain.main()
    assert len(capsys.readouterr().out.splitlines()) == 4
    assert not calls and not out.exists()
    monkeypatch.setattr(sys, "argv", [*argv, "--execute"])
    retrain.main()
    assert calls == [(cmd, True) for cmd in commands]
    assert all(Path(c[-1]).is_dir() for c in commands)
    with pytest.raises(FileExistsError):
        retrain.plan(requests, out)


@pytest.mark.parametrize("flag", ["init", "refine"])
def test_frozen_parent_and_teacher_hashes(tmp_path, flag):
    teacher = tmp_path / "teacher.npz"
    teacher.write_bytes(b"teacher")
    cfg = dict(
        COMMON,
        teacher=str(teacher),
        teacher_sha256=hashlib.sha256(b"teacher").hexdigest(),
        style="powerloop",
        mode="body",
        fit=40,
        stress=1.0,
    )
    parent = run(tmp_path / "il", cfg)
    frozen = parent / "actor.npz"
    frozen.write_bytes(b"frozen")
    child_cfg = cfg if flag == "refine" else dict(PPO, style="powerloop", mode="body")
    options = {
        flag: "outputs/il/actor.npz",
        flag + "_sha256": hashlib.sha256(b"frozen").hexdigest(),
    }
    child = run(tmp_path / "child", child_cfg, **options)
    out = tmp_path / "refit"
    (command,) = retrain.plan([child], out, frozen_parents=True)
    assert command[command.index("--" + flag) + 1] == str(frozen)
    frozen.write_bytes(b"different")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        retrain.plan([child], out, frozen_parents=True)
    # A freshly trained ancestor need not match the old binary.
    first, second = retrain.plan([child], out)
    assert first[2] == "cinema.style_init" and "--mode" not in first
    assert str(teacher) in first
    assert second[second.index("--" + flag) + 1] == str(out / "il/actor.npz")
    teacher.write_bytes(b"changed")
    with pytest.raises(ValueError, match="teacher.npz"):
        retrain.plan([child], out)


def test_invalid_or_ambiguous_graph(tmp_path):
    out = tmp_path / "refit"
    a = run(tmp_path / "a", PPO, init="outputs/b/actor.npz")
    b = run(tmp_path / "b", PPO, init="outputs/a/actor.npz")
    with pytest.raises(ValueError, match="cycle"):
        retrain.plan([a, b], out)
    run(b, BPTT)
    second = run(a / "b", BPTT)
    with pytest.raises(ValueError, match="Conflicting"):
        retrain.plan([a, second], out)
    for bad in (
        dict(module="other"),
        dict(seed="--bad"),
        dict(mode="--bad"),
        dict(init="../bad/actor.npz"),
        dict(continuous=1),
    ):
        run(b, PPO, **bad)
        with pytest.raises(ValueError):
            retrain.plan([b], out)
    assert not out.exists()
