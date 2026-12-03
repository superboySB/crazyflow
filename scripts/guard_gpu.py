#!/usr/bin/env python3
"""Run one named training container and record/limit sampled CUDA process memory."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import time
from pathlib import Path


def memory(gpu: str) -> float:
    """Read CUDA compute memory on the selected physical GPU only."""
    output = subprocess.check_output(
        [
            "nvidia-smi",
            "--id=" + gpu,
            "--query-compute-apps=used_gpu_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        stderr=subprocess.PIPE,
    )
    return sum(float(x) for x in output.splitlines() if x.strip().isdigit())


def cdi_memory(gpu: str, image: str, container: str | None = None) -> float:
    """Use the selected GPU's matching driver inside its CDI container."""
    if container is None:
        command = [
            "docker",
            "run",
            "--rm",
            "--device",
            f"nvidia.com/gpu={gpu}",
            "-e",
            "NVIDIA_VISIBLE_DEVICES=void",
            "--entrypoint",
            "nvidia-smi",
            image,
        ]
    else:
        command = ["docker", "exec", container, "nvidia-smi"]
    output = subprocess.check_output(
        command + ["--query-compute-apps=used_gpu_memory", "--format=csv,noheader,nounits"],
        text=True,
        stderr=subprocess.PIPE,
    )
    return sum(float(x) for x in output.splitlines() if x.strip().isdigit())


class GuardInterrupted(Exception):
    """A supervisor asked the guard to stop its own trial."""

    def __init__(self, signum: int):
        """Remember the supervisor's signal for the exit code and report."""
        self.signum = signum


def stop_container(name: str) -> None:
    """Allow an APPO committed checkpoint and paired export to finish."""
    subprocess.run(["docker", "stop", "-t", "120", name], check=False, timeout=135)


def main() -> None:
    """Terminate the named Docker container if its allocation approaches 10 GiB."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--gpu", default=os.environ.get("CRAZYFLOW_GPU_ID", "0"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cdi-image", help="Fall back to matching container NVML using this image")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not args.gpu.isdecimal() and not args.gpu.startswith("GPU-"):
        parser.error("--gpu requires one physical GPU index or UUID")
    if "," in args.gpu:
        parser.error("--gpu requires exactly one GPU")
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    use_cdi_monitor = False
    try:
        baseline = memory(args.gpu)
    except (OSError, subprocess.CalledProcessError):
        if not args.cdi_image:
            raise
        baseline = cdi_memory(args.gpu, args.cdi_image)
        use_cdi_monitor = True
    if baseline > 512:
        raise SystemExit(f"GPU {args.gpu} already has an active CUDA compute job.")
    process = subprocess.Popen(command)
    peak = baseline
    stopped = False
    interrupted = None
    previous_handlers = {}
    monitor_ready = not use_cdi_monitor
    monitor_deadline = time.monotonic() + 60
    monitor_failure_since = None

    def terminate(signum: int, _frame: object) -> None:
        # A second supervisor signal must not interrupt checkpoint cleanup.
        signal.signal(signum, signal.SIG_IGN)
        raise GuardInterrupted(signum)

    try:
        for signum in (signal.SIGTERM, signal.SIGINT):
            previous_handlers[signum] = signal.signal(signum, terminate)
        while process.poll() is None:
            try:
                sampled = (
                    cdi_memory(args.gpu, args.cdi_image, args.name)
                    if use_cdi_monitor
                    else memory(args.gpu)
                )
            except subprocess.CalledProcessError:
                # --rm may remove a completed container between poll and exec.
                if process.poll() is not None:
                    break
                if not monitor_ready and time.monotonic() < monitor_deadline:
                    time.sleep(0.25)
                    continue
                if monitor_failure_since is None:
                    monitor_failure_since = time.monotonic()
                # Docker's --rm teardown can precede the attached client's
                # exit. Recheck its status before declaring a monitor fault.
                if time.monotonic() - monitor_failure_since < 5:
                    time.sleep(0.25)
                    continue
                raise
            monitor_ready = True
            monitor_failure_since = None
            peak = max(peak, sampled)
            if peak - baseline > 9728:
                stopped = True
                stop_container(args.name)
                break
            time.sleep(0.25)
        status = process.wait()
    except GuardInterrupted as exc:
        interrupted = exc.signum
        stop_container(args.name)
        process.wait()
        status = 128 + exc.signum
    except BaseException:
        stop_container(args.name)
        process.wait()
        raise
    finally:
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(
                {
                    "sampled_compute_peak_mib": peak - baseline,
                    "physical_gpu_id": args.gpu,
                    "memory_scope": "CUDA compute processes on the selected physical GPU only",
                    "baseline_compute_memory_mib": baseline,
                    "memory_limit_mib": 9728,
                    "poll_seconds": 0.25,
                    "watchdog_stopped": stopped,
                    "interrupted_signal": interrupted,
                    "memory_monitor": "cdi_container" if use_cdi_monitor else "host_nvml",
                    "command": command,
                },
                indent=2,
            )
            + "\n"
        )
    raise SystemExit(status if not stopped else 137)


if __name__ == "__main__":
    main()
