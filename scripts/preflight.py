"""Report non-sensitive version and hardware information for the current process."""

import argparse
import json
import os
import platform
import shutil
import subprocess
from importlib import metadata, util
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--storage", type=Path, required=True)
    args = parser.parse_args()
    env = {
        "python": platform.python_version(),
        "packages": {},
        "memory_gib": round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30),
        "free_gib": round(shutil.disk_usage(args.storage).free / 2**30),
    }
    for package in (
        "numpy",
        "scipy",
        "jax",
        "jaxlib",
        "flax",
        "mujoco",
        "mujoco-mjx",
        "splax",
        "warp-lang",
        "torch",
        "torchvision",
        "transformers",
        "diffusers",
        "shapely",
        "imageio",
        "av",
        "imageio-ffmpeg",
    ):
        try:
            env["packages"][package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            continue
    if os.path.isfile("versions.lock.json"):
        env["upstream"] = json.loads(Path("versions.lock.json").read_text())
    if util.find_spec("jax"):
        import jax

        env["jax_devices"] = [str(device.device_kind) for device in jax.devices()]
    if util.find_spec("torch"):
        import torch

        env["torch_cuda"] = torch.version.cuda
        env["torch_devices"] = [
            torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
        ]
    if shutil.which("nvidia-smi"):
        state = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
        )
        if state.returncode == 0:
            env["driver"] = sorted(set(state.stdout.splitlines()))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(env, indent=2) + "\n")
    print(json.dumps(env))


if __name__ == "__main__":
    main()
