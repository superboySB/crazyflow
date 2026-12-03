#!/usr/bin/env python3
"""Self-contained, dedicated-container Isaac evaluation and playback launcher."""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
IMAGE = os.environ.get("CRAZYFLOW_EVAL_IMAGE", "crazyflow:dani-crazyrl-eval")
BASELINE = ROOT / "assets/trained_policies/baseline/model_36825.pt"
CRAZYFLOW = ROOT / "assets/trained_policies/crazyflow/policy.pt"
APPO = ROOT / "assets/trained_policies/appo/policy.pt"
ISAAC_PYTHON = "/workspace/isaaclab/_isaac_sim/python.sh"
GUI_KIT_ARGUMENTS = (
    "--/exts/omni.kit.renderer.core/present/enabled=true "
    "--/exts/omni.renderer.core/present/enabled=true"
)


def container_path(path: str | Path) -> str:
    """Resolve an in-repository host file to the dedicated container mount."""
    return "/workspace/crazyflow/" + str(Path(path).resolve().relative_to(ROOT))


def build() -> None:
    """Build Isaac evaluation directly from its independent pinned Docker recipe."""
    subprocess.run(
        [
            "docker",
            "build",
            "--network=host",
            "--progress=plain",
            "-f",
            str(ROOT / "docker/sim2sim.Dockerfile"),
            "-t",
            IMAGE,
            str(ROOT),
        ],
        check=True,
    )


def docker_command(gui: bool = False, *, gpu: bool = True) -> list[str]:
    """Prepare an isolated container with local source, assets and ignored caches."""
    check = subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True)
    if check.returncode:
        build()
    command = [
        "docker",
        "run",
        "--rm",
        "--network",
        "host",
        "--shm-size=2g",
        "--entrypoint",
        "/bin/bash",
        "-e",
        "ACCEPT_EULA=Y",
        "-e",
        "PRIVACY_CONSENT=Y",
        "-e",
        "OMNI_KIT_ALLOW_ROOT=1",
        "-e",
        "PYTHONUNBUFFERED=1",
        "-v",
        f"{ROOT}:/workspace/crazyflow",
    ]
    if gpu:
        selection = os.environ.get("CRAZYFLOW_EVAL_GPUS", "device=" + os.environ.get("GPU_ID", "0"))
        if not selection.startswith("device=") or "," in selection or not selection[7:]:
            raise ValueError("Isaac evaluation requires one GPU, e.g. CRAZYFLOW_EVAL_GPUS=device=0")
        command += ["--gpus", selection, "-e", "CUDA_VISIBLE_DEVICES=0"]
    cache_dirs = {
        "kit": "/isaac-sim/kit/cache",
        "ov": "/root/.cache/ov",
        "pip": "/root/.cache/pip",
        "glcache": "/root/.cache/nvidia/GLCache",
        "computecache": "/root/.nv/ComputeCache",
    }
    for name, destination in cache_dirs.items():
        path = ROOT / "outputs/sim2sim/cache" / name
        path.mkdir(parents=True, exist_ok=True)
        command += ["-v", f"{path}:{destination}:rw"]
    if gui:
        command += [
            "-e",
            "DISPLAY=" + os.environ.get("DISPLAY", ":0"),
            "-e",
            "QT_X11_NO_MITSHM=1",
            "-v",
            "/tmp/.X11-unix:/tmp/.X11-unix:rw",
        ]
        authority = Path(os.environ.get("XAUTHORITY", str(Path.home() / ".Xauthority")))
        if authority.is_file():
            command += [
                "-e",
                "XAUTHORITY=/tmp/crazyflow.xauthority",
                "-v",
                f"{authority.resolve()}:/tmp/crazyflow.xauthority:ro",
            ]
    return command + [IMAGE, ISAAC_PYTHON]


def run(
    command: list[str], output: Path | None = None, policy: Path | None = None
) -> subprocess.CompletedProcess[Any] | None:
    """Execute inference and preserve its exact command, image and console log."""
    if output is None:
        return subprocess.run(command, cwd=ROOT, check=True)
    output.mkdir(parents=True, exist_ok=True)
    info = {
        "command": command,
        "image": IMAGE,
        "evaluation_source_sha256": hashlib.sha256(
            b"".join(p.read_bytes() for p in sorted((ROOT / "sim2sim").glob("*.py")))
            + (ROOT / "sim2sim/provenance.json").read_bytes()
        ).hexdigest(),
        "image_id": subprocess.check_output(
            ["docker", "image", "inspect", "-f", "{{.Id}}", IMAGE], text=True
        ).strip(),
        "checkpoint_sha256": hashlib.sha256(policy.read_bytes()).hexdigest() if policy else None,
        "started_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    with (output / "console.log").open("w") as logfile:
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        for line in process.stdout:
            logfile.write(line)
            logfile.flush()
            print(line, end="", flush=True)
        info["exit_code"] = process.wait()
    info["finished_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    (output / "invocation.json").write_text(json.dumps(info, indent=2) + "\n")
    if info["exit_code"]:
        raise subprocess.CalledProcessError(info["exit_code"], command)


def policy_path(value: str) -> Path:
    """Resolve a bundled policy alias or another in-repository checkpoint."""
    aliases = {"baseline": BASELINE, "crazyflow": CRAZYFLOW, "appo": APPO}
    path = aliases.get(value, Path(value).expanduser().resolve())
    path.relative_to(ROOT)
    if not path.is_file():
        raise FileNotFoundError(f"Missing in-repository policy: {path}")
    return path


def evaluate(
    args: argparse.Namespace, extra: list[str], value: str | None = None, output: Path | None = None
) -> dict[str, Any]:
    """Evaluate a checkpoint and require a completed per-episode metric summary."""
    policy = policy_path(value or args.policy)
    output = (output or Path(args.output)).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Evaluation requires a fresh output directory: {output}")
    command = docker_command(args.gui) + [
        "/workspace/crazyflow/sim2sim/evaluate.py",
        "--task",
        "baseline",
        "--num_envs",
        str(args.num_envs),
        "--seed",
        str(args.seed),
        "--checkpoint_path",
        container_path(policy),
        "--max_episodes_per_env",
        str(args.episodes),
        "--metrics_dir",
        container_path(output),
        "--output_csv",
        container_path(output / "success.csv"),
    ]
    if not args.gui:
        command += ["--headless"]
    else:
        command += ["--kit_args", GUI_KIT_ARGUMENTS]
    # Keep the registered CrazyRL task defaults, including its curriculum.
    # The candidate checkpoint supplies weights and normalization only.
    command += extra
    run(command, output, policy)
    summaries = list(output.glob("*.summary.json"))
    if len(summaries) != 1:
        raise RuntimeError(
            "Expected exactly one completed evaluation summary; use a fresh output directory"
        )
    return json.loads(summaries[0].read_text())


def baseline_provenance() -> dict[str, Any]:
    """Identify both immutable comparison baselines and verify their source hashes."""
    native_path = ROOT / "assets/trained_policies/crazyflow/source.json"
    official_path = ROOT / "assets/trained_policies/baseline/evidence/manifest.json"
    native = json.loads(native_path.read_text())
    official = json.loads(official_path.read_text())
    official_model = next(
        record
        for record in official["files"]
        if record.get("versioned_path") == str(BASELINE.relative_to(ROOT))
    )
    sources = {
        "baseline": {
            "description": "Official CrazyRL Isaac Lab PPO checkpoint",
            "checkpoint": BASELINE,
            "checkpoint_sha256": official_model["sha256"],
            "source": official_path,
            "upstream_project": official["upstream_project"],
            "upstream_revision": official["upstream_revision"],
        },
        "crazyflow": {
            "description": "Frozen native Crazyflow synchronous PPO checkpoint",
            "checkpoint": CRAZYFLOW,
            "checkpoint_sha256": native["files"]["policy.pt"]["sha256"],
            "source": native_path,
            "saved_iteration": native["saved_iteration"],
            "environment_interactions": native["environment_interactions"],
        },
    }
    for record in sources.values():
        if (
            hashlib.sha256(record["checkpoint"].read_bytes()).hexdigest()
            != record["checkpoint_sha256"]
        ):
            raise ValueError(f"Frozen baseline differs from its provenance: {record['checkpoint']}")
        record["checkpoint"] = str(record["checkpoint"].relative_to(ROOT))
        record["source_sha256"] = hashlib.sha256(record["source"].read_bytes()).hexdigest()
        record["source"] = str(record["source"].relative_to(ROOT))
    return sources


def compare(args: argparse.Namespace, extra: list[str]) -> dict[str, Any]:
    """Compare APPO with both frozen baselines on identical seeded Isaac episodes."""
    if __package__:
        from .summarize_comparison import summarize
    else:
        from summarize_comparison import summarize

    if args.episodes != 1:
        raise ValueError("Paired comparison requires one episode per environment")
    candidate = policy_path(args.policy)
    sources = baseline_provenance()
    candidate_hash = hashlib.sha256(candidate.read_bytes()).hexdigest()
    if candidate_hash in {record["checkpoint_sha256"] for record in sources.values()}:
        raise ValueError("APPO candidate must differ from both frozen comparison baselines")
    seeds = args.seeds if args.seeds is not None else [args.seed]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Comparison seeds must be nonempty and unique")
    output = Path(args.output).resolve()
    output.relative_to(ROOT)
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Comparison requires a fresh output directory: {output}")
    checkpoint_paths = {"baseline": "baseline", "crazyflow": "crazyflow", "appo": str(candidate)}
    expected_hashes = {name: record["checkpoint_sha256"] for name, record in sources.items()}
    expected_hashes["appo"] = candidate_hash
    original_seed = args.seed
    try:
        for seed in seeds:
            args.seed = seed
            directory = output / f"seed_{seed}"
            reports = {}
            scene = None
            for name, path in checkpoint_paths.items():
                reports[name] = evaluate(args, extra, path, directory / name)
                if reports[name]["checkpoint_sha256"] != expected_hashes[name]:
                    raise RuntimeError(f"Checkpoint changed during comparison: {name}")
                current = json.loads((directory / name / "initial_scene.json").read_text())
                if scene is not None and current != scene:
                    raise RuntimeError(
                        f"Initial scenes differ for seed {seed}; comparison rejected"
                    )
                scene = current
            report = {
                "seed": seed,
                "policies": list(checkpoint_paths),
                "scene_sha256": scene["scene_sha256"],
                "protocol": "Identical frozen Isaac task, generated map, initial state, goal, "
                "speed and domain randomization; deterministic means; one episode per environment",
                "baseline_provenance": sources,
                **reports,
            }
            (directory / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    finally:
        args.seed = original_seed
    result = summarize(output, output / "aggregate", seeds, args.num_envs, copy_audit=False)
    (output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({name: result[name] for name in checkpoint_paths}, indent=2))
    return result


def main() -> None:
    """Launch evaluation, paired comparison, playback or baseline TensorBoard."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["build", "evaluate", "compare", "play", "tensorboard"])
    parser.add_argument(
        "--policy",
        default="appo",
        help="policy alias appo (default), baseline, crazyflow, or in-repository .pt/.npz path",
    )
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261127)
    parser.add_argument(
        "--seeds",
        type=lambda value: [int(seed) for seed in value.split(",")],
        help="comma-separated map seeds for three-policy compare; overrides --seed",
    )
    parser.add_argument("--output", default="outputs/sim2sim/evaluation")
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--max-steps", type=int, default=450)
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--port", type=int, default=6006)
    args, extra = parser.parse_known_args()
    if args.num_envs <= 0 or args.episodes <= 0 or args.max_steps <= 0:
        parser.error("Environment count, episode count and step limit must be positive")
    if args.mode == "build":
        build()
    elif args.mode == "evaluate":
        evaluate(args, extra)
    elif args.mode == "compare":
        compare(args, extra)
    elif args.mode == "tensorboard":
        run(
            docker_command(gpu=False)
            + [
                "-m",
                "tensorboard.main",
                "--logdir",
                "/workspace/crazyflow/outputs/sim2sim/tensorboard",
                "--host",
                "127.0.0.1",
                "--port",
                str(args.port),
            ]
        )
    elif args.mode == "play":
        policy = policy_path(args.policy)
        command = docker_command(args.gui) + [
            "/workspace/crazyflow/sim2sim/play.py",
            "--task",
            "baseline",
            "--num_envs",
            str(args.num_envs),
            "--seed",
            str(args.seed),
            "--checkpoint",
            container_path(policy),
            "--skip_export",
            "--max_steps",
            str(args.max_steps),
            "env.debug_vis=False",
            "env.viewer.eye=[12.0,1.6,16.0]",
            "env.viewer.lookat=[0.0,12.8,1.0]",
        ]
        if not args.gui:
            command += ["--headless"]
        else:
            command += ["--kit_args", GUI_KIT_ARGUMENTS]
        if args.video:
            command += ["--video", "--video_length", str(args.max_steps)]
        run(command + extra)


if __name__ == "__main__":
    main()
