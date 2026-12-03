"""Every JAX probe, training container and GUI exposes one selected physical GPU."""

import json
import os
import signal
import subprocess
from pathlib import Path

import pytest

from scripts import guard_gpu

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("gpu", [None, "4", "7"])
def test_probe_and_inference_launchers_select_exactly_one_gpu(tmp_path: Path, gpu: str | None):
    shell = r"""
set -euo pipefail
source "$1/scripts/common.sh"
CF_OUTPUTS=$2
CF_DEVICE_REQUEST=gpu
CF_GUARD_GPU=0
docker() {
  python3 -c 'import json,sys; print(json.dumps(sys.argv[1:]))' "$@" >> "$GPU_COMMAND_LOG"
  printf 'mock GPU probe\n'
}
export -f docker
cf_select_device
cf_container true
DISPLAY=:0 cf_container_gui true
"""
    log = tmp_path / "commands.jsonl"
    env = dict(os.environ, GPU_COMMAND_LOG=str(log))
    if gpu is None:
        env.pop("CRAZYFLOW_GPU_ID", None)
    else:
        env["CRAZYFLOW_GPU_ID"] = gpu
    subprocess.run(
        ["bash", "-c", shell, "test-gpu-launchers", str(ROOT), str(tmp_path)],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    commands = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(commands) == 3
    for command in commands:
        assert command[command.index("--gpus") + 1] == f"device={gpu or '0'}"
        assert "CUDA_VISIBLE_DEVICES=0" in command
        assert "all" not in command
    for command in commands[1:]:
        assert (
            f"JAX_COMPILATION_CACHE_DIR=/outputs/.cache/jax-{os.getuid()}-gpu-{gpu or '0'}"
            in command
        )


@pytest.mark.parametrize("gpu", ["4,7", "all", "device=4", "-1"])
def test_multi_gpu_or_malformed_selection_is_rejected(gpu: str):
    result = subprocess.run(
        [
            "bash",
            "-c",
            'source "$1/scripts/common.sh"; cf_select_device',
            "test-gpu-launchers",
            str(ROOT),
        ],
        env=dict(os.environ, CRAZYFLOW_GPU_ID=gpu),
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "CRAZYFLOW_GPU_ID" in result.stderr


def test_memory_guard_queries_only_its_selected_gpu(monkeypatch: pytest.MonkeyPatch):
    calls = []

    def query(command: list[str], **kwargs: object) -> str:
        calls.append(command)
        return "100\n200\nN/A\n"

    monkeypatch.setattr(guard_gpu.subprocess, "check_output", query)
    assert guard_gpu.memory("7") == 300
    assert calls[0][1] == "--id=7"


def test_memory_guard_records_single_gpu_scope(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    report = tmp_path / "guard.json"
    monkeypatch.setattr(
        "sys.argv",
        ["guard_gpu", "--name", "owned-trial", "--gpu", "4", "--output", str(report), "--", "true"],
    )

    def memory(gpu: str) -> float:
        assert gpu == "4"
        return 0

    class Process:
        def poll(self) -> int:
            return 0

        def wait(self) -> int:
            return 0

    monkeypatch.setattr(guard_gpu, "memory", memory)
    monkeypatch.setattr(guard_gpu.subprocess, "Popen", lambda command: Process())
    with pytest.raises(SystemExit) as result:
        guard_gpu.main()
    assert result.value.code == 0
    assert json.loads(report.read_text())["physical_gpu_id"] == "4"


def test_memory_guard_stops_only_its_owned_container(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    report = tmp_path / "guard.json"
    monkeypatch.setattr(
        "sys.argv",
        [
            "guard_gpu",
            "--name",
            "owned-gpu7-trial",
            "--gpu",
            "7",
            "--output",
            str(report),
            "--",
            "true",
        ],
    )
    samples, stopped = iter([0, 10000]), []

    def memory(gpu: str) -> float:
        assert gpu == "7"
        return next(samples)

    class Process:
        def poll(self) -> None:
            return None

        def wait(self) -> int:
            return 137

    monkeypatch.setattr(guard_gpu, "memory", memory)
    monkeypatch.setattr(guard_gpu.subprocess, "Popen", lambda command: Process())
    monkeypatch.setattr(
        guard_gpu.subprocess, "run", lambda command, **kwargs: stopped.append(command)
    )
    with pytest.raises(SystemExit) as result:
        guard_gpu.main()
    assert result.value.code == 137
    assert stopped == [["docker", "stop", "-t", "120", "owned-gpu7-trial"]]
    assert json.loads(report.read_text())["watchdog_stopped"]


def test_failed_toolkit_probe_falls_back_to_one_cdi_gpu(tmp_path: Path):
    shell = r"""
set -euo pipefail
source "$1/scripts/common.sh"
CF_OUTPUTS=$2
CF_DEVICE_REQUEST=gpu
docker() {
  python3 -c 'import json,sys; print(json.dumps(sys.argv[1:]))' "$@" >> "$GPU_COMMAND_LOG"
  if [[ " $* " == *" --gpus "* ]]; then return 1; fi
  printf 'one CDI GPU\n'
}
cf_select_device
cf_container true
DISPLAY=:0 cf_container_gui true
"""
    log = tmp_path / "commands.jsonl"
    subprocess.run(
        ["bash", "-c", shell, "test-cdi", str(ROOT), str(tmp_path)],
        env=dict(os.environ, CRAZYFLOW_GPU_ID="5", GPU_COMMAND_LOG=str(log)),
        check=True,
        capture_output=True,
        text=True,
    )
    commands = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(commands) == 4
    assert "--gpus" in commands[0]
    for command in commands[1:]:
        assert "--gpus" not in command
        assert command[command.index("--device") + 1] == "nvidia.com/gpu=5"
        assert "NVIDIA_VISIBLE_DEVICES=void" in command
        assert "CUDA_VISIBLE_DEVICES=0" in command


def test_cdi_memory_probe_and_sampling_stay_on_owned_device(monkeypatch: pytest.MonkeyPatch):
    calls = []

    def query(command: list[str], **kwargs: object) -> str:
        calls.append(command)
        return "17\n23\nN/A\n"

    monkeypatch.setattr(guard_gpu.subprocess, "check_output", query)
    assert guard_gpu.cdi_memory("6", "training:image") == 40
    assert guard_gpu.cdi_memory("6", "training:image", "owned-trial") == 40
    assert "nvidia.com/gpu=6" in calls[0]
    assert "NVIDIA_VISIBLE_DEVICES=void" in calls[0]
    assert calls[1][:4] == ["docker", "exec", "owned-trial", "nvidia-smi"]


def test_cdi_monitor_tolerates_container_creation_and_rm_teardown_races(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    report = tmp_path / "guard.json"
    monkeypatch.setattr(
        "sys.argv",
        [
            "guard_gpu",
            "--name",
            "owned-trial",
            "--gpu",
            "4",
            "--output",
            str(report),
            "--cdi-image",
            "training:image",
            "--",
            "true",
        ],
    )

    def host_memory(gpu: str) -> float:
        raise subprocess.CalledProcessError(18, ["nvidia-smi"])

    samples = iter([0, None, 500, None])

    def container_memory(gpu: str, image: str, container: str | None = None) -> float:
        assert gpu == "4" and image == "training:image"
        value = next(samples)
        if value is None:
            raise subprocess.CalledProcessError(1, ["docker", "exec", "owned-trial"])
        return value

    statuses = iter([None, None, None, None, None, 0])

    class Process:
        def poll(self) -> int | None:
            return next(statuses)

        def wait(self) -> int:
            return 0

    stopped = []
    monkeypatch.setattr(guard_gpu, "memory", host_memory)
    monkeypatch.setattr(guard_gpu, "cdi_memory", container_memory)
    monkeypatch.setattr(guard_gpu.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(guard_gpu.subprocess, "Popen", lambda command: Process())
    monkeypatch.setattr(guard_gpu.subprocess, "run", lambda command, **kw: stopped.append(command))
    with pytest.raises(SystemExit) as result:
        guard_gpu.main()
    assert result.value.code == 0
    assert not stopped
    evidence = json.loads(report.read_text())
    assert evidence["memory_monitor"] == "cdi_container"
    assert evidence["sampled_compute_peak_mib"] == 500


def test_sigterm_stops_owned_container_and_records_interruption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    report = tmp_path / "guard.json"
    stopped = []
    monkeypatch.setattr(
        "sys.argv",
        ["guard_gpu", "--name", "owned-trial", "--gpu", "4", "--output", str(report), "--", "true"],
    )
    monkeypatch.setattr(guard_gpu, "memory", lambda gpu: 0)

    class Process:
        def poll(self):
            os.kill(os.getpid(), signal.SIGTERM)

        def wait(self) -> int:
            return 0

    monkeypatch.setattr(guard_gpu.subprocess, "Popen", lambda command: Process())
    monkeypatch.setattr(guard_gpu.subprocess, "run", lambda command, **kw: stopped.append(command))
    with pytest.raises(SystemExit) as result:
        guard_gpu.main()
    assert result.value.code == 143
    assert stopped == [["docker", "stop", "-t", "120", "owned-trial"]]
    assert json.loads(report.read_text())["interrupted_signal"] == signal.SIGTERM


@pytest.mark.parametrize("equals", [False, True])
def test_train_output_option_maps_container_path_and_latest_pointer(tmp_path: Path, equals: bool):
    # Exercise the production argument parser without starting Docker or JAX.
    root = tmp_path / "repo"
    (root / "scripts").mkdir(parents=True)
    (root / "scripts/train.sh").write_bytes((ROOT / "scripts/train.sh").read_bytes())
    common = (ROOT / "scripts/common.sh").read_text()
    common += r"""
cf_runtime() { CF_DEVICE=cpu; }
cf_container() { python3 -c 'import json,sys; print(json.dumps(sys.argv[1:]))' "$@"; }
"""
    (root / "scripts/common.sh").write_text(common)
    option = ["--output=outputs/custom run"] if equals else ["--output", "outputs/custom run"]
    result = subprocess.run(
        ["bash", str(root / "scripts/train.sh"), *option, "--device=cpu"],
        check=True,
        text=True,
        capture_output=True,
    )
    command = json.loads(result.stdout.splitlines()[0])
    assert command.count("--output") == 1
    assert command[command.index("--output") + 1] == "/outputs/custom run"
    assert (root / "outputs/.latest-policy").read_text().strip() == "custom run"
