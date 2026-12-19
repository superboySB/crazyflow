"""Exercise the exact command-line bindings without GPUs or simulator assets."""

from pathlib import Path
from types import SimpleNamespace

from scripts.metric_suite import UPDATED_REPLAY, UPDATES, commands


def get(stage, name):
    args = SimpleNamespace(
        stage=stage, trial=name, root=Path("/nav"), port=20000, shard=5, seeds=[0, 1, 2]
    )
    return next(commands(args))


def value(row, option):
    return row[row.index(option) + 1]


def test_no_umt5_training_dependency_for_siglip():
    for name in ("sig-center", "sig-bc"):
        row = get("train", name)
        assert value(row, "--siglip-text").name == "train-siglip.pt"
        assert set(row).isdisjoint({"--text", "--reflected", "--pretrained"})
        assert ("--supervised-only" in row) == name.endswith("-bc")
    assert "--pretrained" in get("train", "centered")


def test_correct_trials_and_assets():
    for name in [*UPDATES, *UPDATED_REPLAY]:
        model, controller, tracker = UPDATES[UPDATED_REPLAY.get(name, name)]
        serve = get("serve", name)
        assert value(serve, "--controller") == "transition"
        if tracker != "carry":
            assert value(serve, "--tracker") == tracker
        assert (value(serve, "--text") == value(serve, "--mirrored")) == model.startswith("sig-")
        assert ("--shuffle" in serve) == name.endswith("-shuffle")
        evaluate = get("eval", name)
        merge = get("merge", name)
        for row in (evaluate, merge):
            assert ("--sensor-noise" in row) == name.startswith("noise-")
        assert value(evaluate, "--shard") == 5 and "--merge" in merge
        for option in ("--checkpoints", "--tof-checkpoint"):
            assert value(serve, option) == value(evaluate, option) == value(merge, option)
        if name in UPDATED_REPLAY:
            assert value(serve, "--tof-checkpoint").is_file()
            assert value(serve, "--checkpoints").name == (
                "metric-siglip" if model == "sig-center" else "metric"
            )
            primary = 1 if model == "sig-center" else 0
            assert value(serve, "--seeds") == primary and "--ensemble" in serve
            assert [value(evaluate, "--policy"), evaluate[-1]] == [
                f"wp-net-{primary}=http://127.0.0.1:20000",
                "wp-net-3=http://127.0.0.1:20001",
            ]
        else:
            assert value(serve, "--tof-checkpoint").parent.name == controller
            assert evaluate.count("--policy") == 3


def test_all_seeds_of_held_scene_excluded_from_selection():
    from scripts.summarize_updates import select_without_scene

    records = {"a": ["SSSFF"] * 3, "b": ["FFCSS"] * 3}
    result = select_without_scene(records, [3, 2])
    assert [r["chosen"] for r in result["folds"]] == ["b", "a"]
    assert (result["successes"], result["collisions"], result["episodes"]) == (0, 3, 15)
    # On the second scene the training successes tie. The safer arm wins on scene one.
    records["a"] = ["FFFTT"] * 3
    assert select_without_scene(records, [3, 2])["folds"][1]["chosen"] == "a"


def test_family_bands_resample_whole_scenes():
    from scripts.summarize_updates import UPPER_CONTROLS, family_intervals

    # Unequal scene sizes, no between-seed variation. Within-scene task order is irrelevant.
    a = {n: ["SSF"] * 3 for n in UPPER_CONTROLS}
    b = {n: ["FFF"] * 3 for n in (*UPPER_CONTROLS.values(), "recovery")}
    bands = family_intervals(a | b, [2, 1])
    for part in bands.values():
        assert abs(part["margin"] - 2 / 3) < 1e-10
        assert abs(part["pairs"][next(iter(part["pairs"]))][0]) < 1e-10
    same = family_intervals(dict.fromkeys(a | b, ["SSF"] * 3), [2, 1])
    assert all(v["margin"] == 0 for v in same.values())
