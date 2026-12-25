"""Audit the interventions with deterministic tapes, including collision/deadline ties."""

from pathlib import Path

import numpy as np
import pytest

from aer import boundary as b


def test_repaint() -> None:
    """Only door colours and hover targets change. The original batch stays intact."""
    original = b.sample(8, "switchback")
    scene, initial, goal, words = (field.copy() for field in original)
    changed, reset, target, commands = b.repaint(original)
    np.testing.assert_array_equal(reset, initial)
    np.testing.assert_array_equal(commands, words)
    np.testing.assert_array_equal(target, goal[np.arange(8) ^ 1])
    np.testing.assert_array_equal(original[0], scene)
    scene[:, 7] = 1 - scene[:, 7]
    np.testing.assert_array_equal(changed, scene)


def test_hover_deadlines_and_wrong_door() -> None:
    """Collision on the tenth tick wins. A late correction need not be the first door visited."""
    goal = b.sample(6, "gate")[2]
    state = np.zeros((6, 241, 12), np.float32)
    state[0, 161:171, :3] = goal[0]
    state[1, 1:21, :3] = goal[1]
    state[1, 6, 3] = 0.45
    state[2, 41:, :3] = goal[2]
    state[3, 41:51, :3] = goal[2]
    state[3, 171:181, :3] = goal[3]
    state[4:, 231:, :3] = goal[4:, None]
    free = dict(
        outcome=np.array(list("TTCTTT")),
        length=np.array([240, 240, 50, 240, 240, 240]),
        state=state,
    )
    np.testing.assert_array_equal(b.first_hover(free, goal), [170, 16, 241, 180, 240, 240])
    original = dict(
        outcome=np.array(list("SSCFTS")), length=np.array([170, 16, 50, 50, 240, 240]), goal=goal
    )
    painted = dict(
        outcome=np.array(list("SSSCTT")), length=np.array([100, 150, 100, 110, 240, 240])
    )
    blank = dict(outcome=np.array(list("SFCCTT")), length=np.array([110, 110, 90, 90, 240, 240]))
    report = b.counts(original, painted, blank, free)
    short, long = report["170"], report["240"]
    assert short["normal_success"] == 2 and long["normal_success"] == 3
    assert short["same_command_both_paints"] == 2 and long["all_four_rooms"] == 1
    assert short["blank_success"] == 1 and short["blank_both"] == 0
    assert short["no_stop_reached"] == 2 and long["no_stop_reached"] == 5
    assert long["no_stop_both"] == 2 and long["no_stop_collision_before_target"] == 1
    assert short["no_stop_after_false_stop"] == 0 and long["no_stop_after_false_stop"] == 1
    assert long["no_stop_opposite_first"] == 1 and long["no_stop_correct_first"] == 4


def test_prefix_ignores_only_post_terminal_padding() -> None:
    """Compare the terminal action and post-action pose while allowing continuation."""
    original = dict(
        length=np.array([10, 12]),
        outcome=np.array(["S", "C"]),
        state=np.zeros((2, 13, 12)),
        action=np.zeros((2, 12, 4)),
        stop=np.zeros((2, 12)),
    )
    free = {key: val.copy() for key, val in original.items()}
    free["length"][0] = 12
    free["outcome"][0] = "T"
    free["state"][0, 11:] = 1
    free["action"][0, 10:] = 1
    free["stop"][0, 10:] = 1
    assert max(b._prefix(original, free, free["stop"]).values()) == 0
    for key, tick in (("state", 10), ("action", 9), ("stop", 9)):
        free[key][0, tick] = 1
        with pytest.raises(ValueError, match=key):
            b._prefix(original, free, free["stop"])
        free[key][0, tick] = 0
    free["length"][1] = 11
    with pytest.raises(ValueError, match="Contact"):
        b._prefix(original, free, free["stop"])


def test_package_and_summary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Match run metadata to the manifest, room identity and original tape bytes."""
    monkeypatch.setattr(b, "COUNT", 2)
    monkeypatch.setattr(b, "LAYOUTS", ("pillar", "islands"))
    seeds = [0, 1]
    prompt = tmp_path / "prompts.pt"
    prompt.write_bytes(b"prompts")
    manifest = dict(prompts=b._sha(prompt), weights={})
    for p in b.POLICIES:
        manifest["weights"][p] = []
        for seed in seeds:
            model = tmp_path / f"{p}-s{seed}.pt"
            model.write_bytes(f"{p}{seed}".encode())
            manifest["weights"][p].append(b._sha(model))
            for name in b.LAYOUTS:
                path, out, cases, identity = b._job(tmp_path, manifest, p, seed, name)
                path.parent.mkdir(exist_ok=True)
                codes = np.full(2, "T")
                times = np.full(2, 240)
                scene, initial, goal, words = cases
                log = dict(
                    scene=scene,
                    initial=initial,
                    goal=goal,
                    instruction=words,
                    command=words,
                    state=np.repeat(initial[:, None], 241, axis=1),
                    action=np.zeros((2, 240, 4)),
                    stop=np.zeros((2, 240)),
                    outcome=codes,
                    length=times,
                )
                np.savez(path, **log)
                b._write(
                    path.with_suffix(".json"), dict(**identity, curve=b.score(codes, times, 240))
                )
                original = b._normal(path, identity)
                counts = b.counts(original, log, log, log)
                b._write(
                    out,
                    dict(
                        source=identity,
                        normal_sha256=b._sha(path),
                        prefix_max_abs_error=dict(action=0.0),
                        blank_pair_max_abs_error=dict(state=0.0),
                        **counts,
                    ),
                )
    from aer.novelty import digest

    plan = {layout: dict(sha256=digest(*b.sample(b.COUNT, layout))) for layout in b.LAYOUTS}
    audit = tmp_path / "audit.json"
    b._write(audit, dict(layouts=plan))
    manifest["audit"] = b._sha(audit)
    b._write(tmp_path / "manifest.json", manifest)
    assert b._assets(tmp_path, list(b.POLICIES), seeds) == manifest
    result = b.summarize(tmp_path, manifest, seeds)
    assert result["170"]["pooled"]["jepa"]["normal_timeout"] == 8
    assert result["240"]["per_layout"]["pillar"]["bc"]["n"] == 4
    assert result["240"]["per_seed"]["1"]["bc"]["rooms"] == 2
    log["scene"][0, 8] += 0.1
    np.savez(path, **log)
    with pytest.raises(ValueError, match="Unmatched"):
        b._normal(path, identity)
    with pytest.raises(ValueError, match="Stale"):
        b.summarize(tmp_path, manifest, seeds)
    model.write_bytes(b"other")
    with pytest.raises(ValueError, match="Checkpoint"):
        b._assets(tmp_path, list(b.POLICIES), seeds)

    audit.write_text("{}")
    with pytest.raises(ValueError, match="Room audit"):
        b._assets(tmp_path, list(b.POLICIES), seeds)
