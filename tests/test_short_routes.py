"""Training-only selection, geometry diagnostics and deployment parity."""

import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scale_nav.data import Episode, recover_actions
from scale_nav.short_vln import frame_labels
from scripts.short_routes import audit, clear_ray, describe, in_camera, restrict, summary
from scripts.short_suite import commands


def route(name="short", distance=3.0, bend=0.0, angles=None, split="train"):
    yaw = np.deg2rad(np.zeros(10) if angles is None else angles)
    w, y = np.cos(yaw / 2), np.sin(yaw / 2)
    quats = np.stack([w, 0 * w, y, 0 * w], axis=-1)
    x = np.zeros(len(yaw))
    x[3] = bend
    positions = np.stack([x, x * 0, np.linspace(0, -distance, len(yaw))], axis=-1)
    actions = recover_actions(positions, quats)
    return Episode(name, name, split, "go", positions, quats, actions, 70, 0)


def test_keep_local_detours_but_reject_long_and_oblique_paths():
    bent = describe(route(bend=0.30))
    assert bent["keep"] and bent["lateral_m"] == pytest.approx(0.30)
    assert not describe(route(distance=4.51))["keep"]
    assert not describe(route(bend=1.5))["keep"]
    assert not describe(route(angles=[40] * 10))["keep"]
    assert not describe(route(angles=[0, 30, 0, 30, 0, 30, 0, 0, 0, 0]))["keep"]
    with pytest.raises(ValueError, match="Duplicate"):
        summary([bent, bent])


def test_contiguous_camera_excursions_and_near_goal_exemption():
    brief = describe(route(angles=[0, 40, 40, 40, 40, 0, 0, 0, 0, 0]))
    assert brief["keep"] and brief["longest_outside"] == 4
    long = describe(route(angles=[0, 40, 40, 40, 40, 40, 0, 0, 0, 0]))
    assert not long["keep"] and long["longest_outside"] == 5
    close = describe(route(angles=[0, 0, 0, 0, 0, 0, 0, 80, 80, 80]))
    assert close["keep"] and close["longest_outside"] == 0


def test_projection_and_visibility_are_independent_of_selection():
    ep = route()
    assert in_camera(ep)
    elevated = ep.positions.copy()
    elevated[-1, 1] = 2.0
    high = replace(ep, positions=elevated)
    assert not in_camera(high) and describe(high)["keep"]
    sensor = SimpleNamespace(
        _origin=np.array([-1, -1, -80]),
        _columns=np.zeros((3, 82), dtype=int),
        _occupied=np.zeros((2, 3), dtype=bool),
    )
    sensor._columns[1, 55] = 1
    assert clear_ray(ep, sensor)
    sensor._occupied[1, 1] = True
    assert not clear_ray(ep, sensor)
    assert describe(ep)["keep"]


def test_rebuild_windows_and_action_statistics_without_changing_validation(tmp_path):
    torch = pytest.importorskip("torch")
    keep = route(bend=0.30, angles=[0, 15, 10, 0, 0, 0, 0, 0, 0, 0])
    episodes = [route("long", distance=8), keep, route("val", split="val")]
    ids = torch.arange(3).repeat_interleave(10)
    rows = [
        {"key": e.episode_id, "split": e.split, "frames": 10, "start": 10 * i}
        for i, e in enumerate(episodes)
    ]
    data = SimpleNamespace(root=tmp_path, ids=ids, rows=rows, train=[0, 1], val=[2], device="cpu")
    (tmp_path / "pack").mkdir()
    labels = [frame_labels(ep.actions) for ep in episodes]
    prev, current, _ = [np.concatenate(x) for x in zip(*labels, strict=True)]
    np.savez(tmp_path / "pack/labels.npz", prev=prev, action=current)
    restrict(data, episodes)
    assert data.train == [1] and data.val == [2] and data.train_ids.tolist() == [1]
    assert len(data.windows) == 7 and torch.all(data.ids[data.windows] == 1)
    np.testing.assert_allclose(data.mean, keep.actions.mean(0), atol=1e-7)
    np.testing.assert_allclose(data.std, keep.actions.std(0))
    np.testing.assert_allclose(data.prev * data.std + data.mean, prev, atol=1e-7)
    np.testing.assert_allclose(data.actions * data.std + data.mean, current, atol=1e-7)
    with pytest.raises(ValueError, match="mismatch"):
        restrict(data, episodes[::-1])


def test_matching_braking_protocol_and_bc_ablation():
    args = SimpleNamespace(
        root=Path("/runs"),
        nav=Path("/nav"),
        stage="train",
        method="bc",
        seeds=[0, 2],
        port=24912,
        published=False,
        shards=2,
    )
    train = commands(args)[0]
    assert "--short-routes" in train and "--supervised-only" in train
    args.method = "jepa"
    assert "--supervised-only" not in commands(args)[0]
    args.stage, args.published = "eval", True
    first, second, merge = commands(args)
    for cmd in (first, second, merge):
        assert "--braking-band" in cmd
        assert cmd[cmd.index("--range-geometry") + 1] == "clearance"
        assert str(cmd[cmd.index("--checkpoints") + 1]).endswith("/assets/short/jepa")
    assert "--merge" in merge
    assert "wp-net-2=http://127.0.0.1:24913" in first


@pytest.mark.skipif("SCALENAV_ROOT" not in os.environ, reason="Requires pinned ScaleNav checkout")
def test_ordered_short_training_keys():
    report = audit(Path(os.environ["SCALENAV_ROOT"]), None)
    assert len(report["episodes"]) == 2460
    stats = report["summary"]
    assert (stats["train"], stats["frames"], stats["windows"]) == (1164, 41665, 38173)
    assert stats["ids_sha256"] == "fa289a0c57383f173d1aea3b5412947c551018790624d27473e3c4d7312fae7c"
    assert all(e["projected"] for e in report["episodes"] if e["keep"])
