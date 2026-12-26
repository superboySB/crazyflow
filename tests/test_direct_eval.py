"""Direct-shot handoff, replay accounting and frozen evaluation splits."""

import json
import sys

import numpy as np
import pytest

from cinema import direct, direct_eval, direct_suite, flight, scenes
from cinema import physics as ph


def _zeros():
    p = {}
    for i, (a, b) in enumerate(zip(direct.DIMS, direct.DIMS[1:])):
        p[f"w{i}"] = np.zeros((a, b), np.float32)
        p[f"b{i}"] = np.zeros(b, np.float32)
    return p


@pytest.fixture(scope="module")
def actors(tmp_path_factory):
    root = tmp_path_factory.mktemp("actors")
    shot = root / "orbit" / "actor.npz"
    follow = root / "follow" / "actor.npz"
    shot.parent.mkdir()
    follow.parent.mkdir()
    base = _zeros()
    base["b2"][:4] = [0.08, 0.05, -0.06, 0.04]
    direct.save(shot, base, "local", "orbit", 1)
    # Four separate paths carry current velocity, previous thrust, the difference
    # between newest and oldest subject measurements, and current roll rate.
    p = _zeros()
    p["w0"][7, 0] = p["w0"][12, 1] = p["w0"][10, 3] = 1.0
    p["w0"][16:19, 2] = [1.5, -2.0, 1.0]
    p["w0"][25:28, 2] = -p["w0"][16:19, 2]
    p["w1"][:4, :4] = p["w2"][:4, :4] = np.eye(4)
    direct.save(follow, p, "raw", "track", 2)
    return shot, follow


@pytest.fixture(scope="module")
def evaluated(tmp_path_factory, actors):
    shot, follow = actors
    out = tmp_path_factory.mktemp("run") / "cut"
    direct_eval.main(
        [
            str(shot),
            "--follow",
            str(follow),
            "--cut",
            "0.1",
            "--path",
            "random",
            "--seconds",
            "0.24",
            "--count",
            "0",
            "--seed",
            "71",
            "--episodes",
            "2",
            "--batch",
            "1",
            "--offset",
            "3",
            "--save",
            "4",
            "--out",
            str(out),
        ]
    )
    return out


def test_cut_preserves_state_previous_command_and_history(evaluated, actors):
    shot, follow = actors
    base, base_mode, style = direct.load(shot)
    p, mode, _ = direct.load(follow)
    manifest = json.loads((evaluated / "manifest.json").read_text())
    assert manifest["weights"] == {"orbit": direct_eval.digest(shot)}
    assert manifest["follow_sha256"] == direct_eval.digest(follow)
    assert manifest["physics"] == direct_eval.digest(ph.PARAM_FILE)
    files = list((evaluated / "flights").rglob("*.npz"))
    assert len(files) == 1 and files[0].name == "0004.npz"
    with np.load(files[0], allow_pickle=False) as replay:
        assert replay["episode"] == 4 and replay["seed"] == 71
        assert replay["dt"] == ph.DT and replay["valid"].all()
        x, u, target = replay["x"], replay["u"], replay["target"]
    # Recreate the same offset without a cut. At 0.10 s the first actor has
    # executed commands 0..4. State 5 and its motor speeds must be unchanged.
    s = scenes.batch(style, 71, 1, 0.24, offset=4)._replace(ref=None)
    x0, u0, _ = direct.fly(base, s, base_mode)
    t = 5
    np.testing.assert_allclose(x[: t + 1], x0[: t + 1, 0], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(u[:t], u0[:t, 0], atol=1e-6)
    np.testing.assert_array_equal(target, s.target[:, 0])
    prev = u0[t - 1]
    h = (s.target[t - 3 : t + 1] - x0[t - 3 : t + 1, :, :3])[::-1].swapaxes(0, 1)

    def command(previous, history):
        z = direct.observe(x0[t], previous, history, s.obstacles, mode)
        return direct.action(p, z, mode)[0]

    expected = command(prev, h)
    np.testing.assert_allclose(u[t], expected, atol=2e-6)
    assert not np.allclose(expected, u0[t, 0])
    after_cut, _ = flight.advance(
        x0[t], expected[None], s.domain, s.target[t], s.target[t + 1], s.obstacles
    )
    np.testing.assert_allclose(x[t + 1], after_cut[0], rtol=1e-5, atol=2e-6)
    # Guard against a degenerate fixture that cannot detect either reset.
    _, hover, repeated = direct.initialize(x0[t], s.target[t])
    assert not np.allclose(expected, command(hover, h))
    assert not np.allclose(expected, command(prev, repeated))


@pytest.mark.parametrize(
    ("actor", "cut", "error"),
    [
        (None, "0.1", "--cut requires --follow"),
        (0, "0.1", "track policy"),
        (1, None, "--cut within this flight"),
        (1, "0", "--cut within this flight"),
        (1, "0.24", "--cut within this flight"),
        (1, "0.11", "50 Hz tick"),
    ],
)
def test_cut_requires_track_actor_and_interior_tick(actors, tmp_path, capsys, actor, cut, error):
    args = [str(actors[0]), "--out", str(tmp_path / "out"), "--seconds", "0.24"]
    if actor is not None:
        args.extend(["--follow", str(actors[actor])])
    if cut is not None:
        args.extend(["--cut", cut])
    with pytest.raises(SystemExit) as exc:
        direct_eval.main(args)
    assert exc.value.code == 2
    assert error in capsys.readouterr().err


def test_csv_roundtrip_and_split_isolation(evaluated, tmp_path, monkeypatch):
    rows = direct_suite.read(evaluated / "episodes.csv")
    assert [r["episode"] for r in rows] == [3, 4]
    first = rows[0]
    assert first["model"] == "orbit+follow@0.1s"
    assert first["valid"] == first["planned"] == 12
    meta = {k: first[k] for k in direct_suite.META}
    assert direct_suite.read(evaluated / "summary.csv") == [{**meta, **direct_eval.summarize(rows)}]

    # Reuse the same episode ID across seeds. The two test seeds may be pooled
    # together, while development remains separate even for identical settings.
    dev = dict(first, suite="dev-map", seed=direct_suite.DEV, distance=20.0)
    a = dict(first, suite="map", seed=direct_suite.TEST[0], distance=1.0, missed=0)
    b = dict(
        first, suite="map", seed=direct_suite.TEST[1], distance=3.0, valid=4, missed=2, complete=0
    )
    log = tmp_path / "episodes.csv"
    direct_eval.write_csv(log, [dev, a, b])
    assert direct_suite.read(log) == [dev, a, b]
    out = tmp_path / "tables"
    monkeypatch.setattr(sys, "argv", ["direct_suite", "--summarize", str(log), "--out", str(out)])
    direct_suite.main()
    summary = direct_suite.read(out / "summary.csv")
    assert {r["seed"] for r in summary} == {direct_suite.DEV, *direct_suite.TEST}
    pooled = direct_suite.read(out / "pooled.csv")
    assert len(pooled) == 2
    by_suite = {r["suite"]: r for r in pooled}
    assert by_suite["dev-map"]["distance"] == 20.0
    test = by_suite["map"]
    assert test["episodes"] == 2 and test["complete"] == 1
    assert test["valid"] == 16 and test["planned"] == 24
    assert test["distance"] == 1.5
    assert test["missed_pct"] == 12.5
    assert test["visible_budget_pct"] == pytest.approx(100 * 14 / 24)
    for pooled in (True, False):
        with pytest.raises(ValueError, match="duplicate flight"):
            direct_suite.aggregate([dev, a, b, a], pooled=pooled)


def test_suite_plan_uses_only_held_out_seeds_for_blind_runs(actors):
    _, follow = actors
    dev = list(direct_suite.plan("dev", follow))
    assert {seed for _, seed, _ in dev} == {direct_suite.DEV}
    assert direct_suite.DEV not in direct_suite.TEST
    for split in ("map", "transfer", "style", "cut"):
        runs = list(direct_suite.plan(split, follow))
        assert {seed for _, seed, _ in runs} == set(direct_suite.TEST)
        assert {suite for suite, _, _ in runs}.isdisjoint(suite for suite, _, _ in dev)
        for _, _, options in runs:
            if split == "cut":
                assert options[options.index("--follow") + 1] == str(follow)
                assert float(options[options.index("--cut") + 1]) == 2.0
            else:
                assert "--follow" not in options and "--cut" not in options


@pytest.mark.parametrize("issue", ("weight changed", "missing weight digests", "airframe differs"))
def test_suite_rejects_invalid_protocol(actors, tmp_path, monkeypatch, capsys, issue):
    shot, follow = map(str, actors)
    protocol = tmp_path / "protocol.json"
    cfg = {
        "physics": direct_eval.digest(ph.PARAM_FILE),
        "weights": {str(path): direct_eval.digest(path) for path in actors},
        "cut": [shot],
        "selected": follow,
        "follow": follow,
    }
    if issue == "weight changed":
        cfg["weights"][shot] = cfg["weights"][follow]
    elif issue == "missing weight digests":
        del cfg["weights"][follow]
    else:
        cfg["physics"] = "other-airframe"
    protocol.write_text(json.dumps(cfg))
    out = tmp_path / "invalid"
    monkeypatch.setattr(
        sys,
        "argv",
        ["direct_suite", "--split", "cut", "--protocol", str(protocol), "--out", str(out)],
    )
    with pytest.raises(SystemExit) as exc:
        direct_suite.main()
    assert exc.value.code == 2 and issue in capsys.readouterr().err
    assert not out.exists()
