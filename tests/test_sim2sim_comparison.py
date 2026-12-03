"""Audit the three-policy Isaac comparison without launching a simulator."""

import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from sim2sim import run
from sim2sim.summarize_comparison import summarize


def scene(seed: int) -> dict:
    payload = {
        "seed": seed,
        "root_state_w": [[0, 0, 1]],
        "goal_positions_w": [[10, 0, 1]],
        "desired_speed": [2],
        "controller_mass": [0.0434],
        "controller_inertia": [[1, 1, 1]],
        "wind_acceleration": [[0, 0, 0]],
        "thrust_effectiveness": [[1, 1, 1, 1]],
        "thrust_degradation_rate": [[0, 0, 0, 0]],
        "map_occupied_points_sha256": str(seed),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    payload["scene_sha256"] = hashlib.sha256(canonical.encode()).hexdigest()
    return payload


def write_evaluation(directory: Path, name: str, seed: int, num_envs: int = 2) -> dict:
    directory.mkdir(parents=True)
    (directory / "initial_scene.json").write_text(json.dumps(scene(seed)))
    rows = [
        {
            "env_id": index,
            "episode_index": 1,
            "success": index == 0 or name == "appo",
            "collision": index != 0 and name != "appo",
            "numerical_instability": False,
            "timeout": False,
            "outcome": "success" if index == 0 or name == "appo" else "collision",
            "duration_s": 5.0,
            "mean_speed_m_s": 2.0,
            "max_speed_m_s": 2.5,
            "path_length_m": 10.0,
            "start_goal_distance_m": 10.0,
            "commanded_speed_m_s": 2.0,
        }
        for index in range(num_envs)
    ]
    with (directory / "policy.episodes.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return {
        "checkpoint_sha256": hashlib.sha256(name.encode()).hexdigest(),
        "num_envs": num_envs,
        "episodes_per_env": 1,
        "num_episodes": num_envs,
        "success_rate": sum(row["success"] for row in rows) / num_envs,
        "collision_rate": sum(row["collision"] for row in rows) / num_envs,
        "cruising_speed_m_s": {"samples": 10, "time_weighted_mean": 2.0},
        "evaluation_wall_time_s": 1.0,
    }


def write_comparison(directory: Path, seed: int, policies: list[str]) -> None:
    reports = {name: write_evaluation(directory / name, name, seed) for name in policies}
    report = {"seed": seed, "policies": policies, **reports}
    (directory / "comparison.json").write_text(json.dumps(report))


@pytest.mark.parametrize(
    "policies",
    [
        ["baseline", "crazyflow"],
        ["baseline", "crazyflow", "appo"],
        ["baseline", "crazyflow", "appo", "candidate"],
    ],
)
def test_all_policies_share_episode_quota_and_pair_by_environment(
    tmp_path: Path, policies: list[str]
):
    source, output = tmp_path / "source", tmp_path / "result"
    for seed in (42, 43):
        write_comparison(source / f"seed_{seed}", seed, policies)
    report = summarize(source, output, [42, 43], 2)
    assert report["episodes_per_policy"] == 4
    assert report["baseline"]["success_count"] == 2
    assert report["crazyflow"]["collision_count"] == 2
    assert report["paired_success_outcomes"]["baseline_vs_crazyflow"]["both_failure"] == 2
    if "appo" in policies:
        assert report["appo"]["success_count"] == 4
        assert report["appo_delta_percentage_points"]["crazyflow"]["success_rate"] == 50
        assert report["paired_success_outcomes"]["crazyflow_vs_appo"]["appo_only_success"] == 2
    with (output / "episodes.csv").open() as stream:
        assert len(list(csv.DictReader(stream))) == 4 * len(policies)


@pytest.mark.parametrize(
    ("differences", "expected_p"), [([1] * 8, 1 / 256), ([1, 1, 0, -1], 0.5), ([0, 0], 1.0)]
)
def test_four_policy_candidate_uses_paired_maps_and_excludes_ties(
    tmp_path: Path, differences: list[int], expected_p: float
):
    source = tmp_path / "source"
    policies = ["baseline", "crazyflow", "appo", "candidate"]
    seeds = list(range(100, 100 + len(differences)))
    for seed, difference in zip(seeds, differences):
        directory = source / f"seed_{seed}"
        write_comparison(directory, seed, policies)
        for policy, success_count in (("appo", 1), ("candidate", 1 + difference)):
            path = directory / policy / "policy.episodes.csv"
            with path.open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            for index, row in enumerate(rows):
                row["success"] = str(index < success_count)
                row["collision"] = str(index >= success_count)
                row["outcome"] = "success" if index < success_count else "collision"
            with path.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    report = summarize(source, tmp_path / "result", seeds, 2)
    test = report["candidate_vs_appo_map_sign_test"]
    assert test["per_map_success_count_difference"] == dict(zip(map(str, seeds), differences))
    assert test["candidate_wins"] == differences.count(1)
    assert test["incumbent_wins"] == differences.count(-1)
    assert test["ties"] == differences.count(0)
    assert test["one_sided_p_value"] == expected_p
    assert report["candidate_delta_percentage_points"]["appo"]["success_rate"] == pytest.approx(
        sum(differences) / (2 * len(seeds)) * 100
    )
    assert "appo_vs_candidate" in report["paired_success_outcomes"]


@pytest.mark.parametrize("defect", ["randomization", "hash", "quota", "checkpoint", "env_ids"])
def test_comparison_rejects_unpaired_or_incomplete_evidence(tmp_path: Path, defect: str):
    source = tmp_path / "source"
    policies = ["baseline", "crazyflow", "appo"]
    for seed in (42, 43):
        write_comparison(source / f"seed_{seed}", seed, policies)
    directory = source / "seed_43"
    if defect in ("randomization", "hash"):
        path = directory / "appo/initial_scene.json"
        altered = json.loads(path.read_text())
        altered["wind_acceleration"][0][0] = 0.1
        if defect == "randomization":
            payload = {key: value for key, value in altered.items() if key != "scene_sha256"}
            canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
            altered["scene_sha256"] = hashlib.sha256(canonical.encode()).hexdigest()
        path.write_text(json.dumps(altered))
    elif defect == "env_ids":
        path = directory / "appo/policy.episodes.csv"
        text = path.read_text()
        path.write_text(text.replace("1,1,True", "0,1,True"))
    else:
        path = directory / "comparison.json"
        altered = json.loads(path.read_text())
        if defect == "quota":
            altered["appo"]["num_episodes"] = 1
        else:
            altered["appo"]["checkpoint_sha256"] = "changed"
        path.write_text(json.dumps(altered))
    with pytest.raises(ValueError):
        summarize(source, tmp_path / "result", [42, 43], 2)


def test_compare_freezes_two_baselines_and_runs_all_three_for_every_seed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(run, "ROOT", tmp_path)
    policy = tmp_path / "policy.pt"
    policy.write_bytes(b"appo")
    provenance = {
        name: {"checkpoint_sha256": hashlib.sha256(name.encode()).hexdigest()}
        for name in ("baseline", "crazyflow")
    }
    monkeypatch.setattr(run, "baseline_provenance", lambda: provenance)
    calls = []

    def evaluate(args: SimpleNamespace, extra: list[str], value: str, output: Path) -> dict:
        name = output.name
        calls.append((args.seed, name, value, tuple(extra)))
        return write_evaluation(output, name, args.seed, args.num_envs)

    monkeypatch.setattr(run, "evaluate", evaluate)
    args = SimpleNamespace(
        policy=str(policy),
        seed=999,
        seeds=[42, 43],
        episodes=1,
        num_envs=2,
        output=str(tmp_path / "comparison"),
    )
    report = run.compare(args, ["env.debug_vis=False"])
    assert [(seed, name) for seed, name, _, _ in calls] == [
        (seed, name) for seed in (42, 43) for name in ("baseline", "crazyflow", "appo")
    ]
    assert calls[0][2] == "baseline" and calls[1][2] == "crazyflow"
    assert calls[2][2] == str(policy)
    assert all(extra == ("env.debug_vis=False",) for _, _, _, extra in calls)
    assert report["baseline_provenance"] == provenance
    assert args.seed == 999
    with pytest.raises(ValueError, match="fresh output"):
        run.compare(args, [])


def test_gui_mounts_current_xauthority_read_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    authority = tmp_path / "Xauthority"
    authority.touch()
    monkeypatch.setattr(run, "ROOT", tmp_path)
    monkeypatch.setenv("XAUTHORITY", str(authority))
    monkeypatch.delenv("CRAZYFLOW_EVAL_GPUS", raising=False)
    monkeypatch.setenv("GPU_ID", "7")
    monkeypatch.setattr(
        run.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(returncode=0)
    )
    command = run.docker_command(gui=True)
    assert f"{authority}:/tmp/crazyflow.xauthority:ro" in command
    assert "XAUTHORITY=/tmp/crazyflow.xauthority" in command
    assert command[command.index("--gpus") + 1] == "device=7"
    assert "CUDA_VISIBLE_DEVICES=0" in command


def test_both_frozen_baselines_match_their_declared_provenance():
    provenance = run.baseline_provenance()
    assert provenance["baseline"]["upstream_project"] == "CrazyRL"
    assert provenance["crazyflow"]["saved_iteration"] == 12750
    assert (
        provenance["baseline"]["checkpoint_sha256"] != provenance["crazyflow"]["checkpoint_sha256"]
    )


def test_gui_play_enables_frame_presentation_without_changing_the_task(
    monkeypatch: pytest.MonkeyPatch,
):
    commands = []
    monkeypatch.setattr(
        "sys.argv", ["sim2sim", "play", "--policy", "candidate.pt", "--gui", "--max-steps", "60"]
    )
    monkeypatch.setattr(run, "docker_command", lambda gui: ["isaac-python"])
    monkeypatch.setattr(run, "policy_path", lambda path: Path(path))
    monkeypatch.setattr(run, "container_path", str)
    monkeypatch.setattr(run, "run", lambda command: commands.append(command))
    run.main()
    command = commands[0]
    assert command[command.index("--task") + 1] == "baseline"
    assert command[command.index("--max_steps") + 1] == "60"
    assert "--headless" not in command
    kit_args = command[command.index("--kit_args") + 1]
    assert "--/exts/omni.kit.renderer.core/present/enabled=true" in kit_args
    assert "--/exts/omni.renderer.core/present/enabled=true" in kit_args
