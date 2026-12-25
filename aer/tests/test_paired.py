"""Exercise whole-room resampling and condition matching with tiny paired archives."""

import json
import subprocess
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from aer.paired import compare
from aer.task import obstruction, sample


def _flight(root: Path, model: str, layout: str, mode: str, index: int = 0) -> Path:
    scene, initial, goal, words = sample(4, "validation", index, layout=layout)
    path = root / f"{model}-{layout}-{mode}.npz"
    codes = "SSCT" if model == "a" else "CCST"
    np.savez(
        path,
        scene=scene,
        initial=initial,
        goal=goal,
        instruction=words,
        command=words,
        blocked=obstruction(scene, initial, goal),
        outcome=list(codes),
    )
    meta = dict(split="validation", layout=layout, mode=mode, sha256=model)
    path.with_suffix(".json").write_text(json.dumps(meta))
    return path


def test_room_bootstrap(tmp_path: Path) -> None:
    """Repeating the same outcomes in four conditions cannot shrink the paired interval."""
    conditions = list(product(("slalom", "parallel"), ("normal", "stack")))
    a = [_flight(tmp_path, "a", *key) for key in conditions]
    b = [_flight(tmp_path, "b", *key) for key in conditions]
    result = compare(a, b[::-1])
    assert result["rooms"] == 2 and result["episodes_per_policy"] == 16
    assert result["only_a_success"] == 8 and result["only_b_success"] == 4
    assert result["all_success_rooms_a"] == 1 and result["all_success_rooms_b"] == 0
    assert result["success"] == dict(a_pct=50, b_pct=25, delta_pp=25, ci95_pp=[-50, 100])
    assert result["collision"] == dict(a_pct=25, b_pct=50, delta_pp=-25, ci95_pp=[-100, 50])
    assert result["success"] == compare(a[:1], b[:1])["success"]


def test_reject_mismatched_archives(tmp_path: Path) -> None:
    """Guard against comparing unrelated rooms or counting the same experiment twice."""
    a = _flight(tmp_path, "a", "slalom", "normal")
    b = _flight(tmp_path, "b", "slalom", "normal", 1)
    with pytest.raises(ValueError, match="Mismatched scene"):
        compare([a], [b])
    other = _flight(tmp_path, "b", "slalom", "stack")
    with pytest.raises(ValueError, match="Mismatched evaluation conditions"):
        compare([a], [other])
    with pytest.raises(ValueError, match="Repeated evaluation condition"):
        compare([a, a], [b, b])
    b = _flight(tmp_path, "b", "slalom", "normal")
    stack = [_flight(tmp_path, model, "slalom", "stack", 1) for model in ("a", "b")]
    with pytest.raises(ValueError, match="same rooms"):
        compare([a, stack[0]], [b, stack[1]])


def test_single_file_cli(tmp_path: Path) -> None:
    """A single pair without metadata prints and writes the same JSON."""
    a, b = (_flight(tmp_path, m, "mixed", "normal") for m in ("a", "b"))
    for path in (a, b):
        path.with_suffix(".json").unlink()
    out = tmp_path / "compare.json"
    stdout = subprocess.check_output(
        [sys.executable, "-m", "aer.paired", "--a", a, "--b", b, "--out", out]
    )
    assert json.loads(stdout) == json.loads(out.read_text())
    assert json.loads(stdout)["only_a_success"] == 2


def test_paired_three_obstacles(tmp_path: Path) -> None:
    """A fixed holdout with a third obstacle can be compared without truncating its geometry."""
    from aer.holdout import sample as held_out

    scene, initial, goal, ids = held_out(8, "switchback")
    p = tmp_path / "three.npz"
    np.savez(
        p,
        scene=scene,
        initial=initial,
        goal=goal,
        instruction=ids,
        command=ids,
        blocked=obstruction(scene, initial, goal),
        outcome=list("SSCCFFTT"),
    )
    assert compare([p], [p])["success"]["delta_pp"] == 0
