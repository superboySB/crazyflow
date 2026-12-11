"""Train four fixed recipes, evaluate final models and check shared controls."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from racing.config import load_config
from racing.dynamics import CrazyfliePhysics
from racing.experiment import prepare_shared, write_json
from racing.reference import load_reference
from racing.task import RacingTask
from racing.train import METHODS, require_docker_gpu


def execute(command, log):
    print("START " + " ".join(command), flush=True)
    with Path(log).open("w") as stream:
        code = subprocess.call(command, stdout=stream, stderr=subprocess.STDOUT)
    if code:
        raise RuntimeError(f"Command exited {code}; inspect {log}")
    print("DONE " + str(log), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-dir", type=Path, default=Path("racing/configs"))
    parser.add_argument("--root", type=Path, default=Path("outputs/racing/reproduce"))
    parser.add_argument("--continue", dest="continuation", action="store_true")
    args = parser.parse_args()
    require_docker_gpu()
    configs = {name: load_config(args.config_dir / f"{name}.toml") for name in METHODS}
    common = configs[METHODS[0]]
    for method, cfg in configs.items():
        if cfg.common_dictionary() != common.common_dictionary():
            raise ValueError(f"{method}: only actor_lr_final may differ between method recipes")
        if (args.root / method).exists() and not args.continuation:
            raise FileExistsError(f"{args.root / method} exists; use a fresh --root")
    args.root.mkdir(parents=True, exist_ok=True)
    shared = args.root / "shared"
    physics = CrazyfliePhysics(common.drone, common.dt, common.substeps)
    prepare_shared(common, RacingTask(common, load_reference(common.reference), physics), shared)
    operations = []
    for method in METHODS:
        directory = args.root / method
        metadata = directory / "metadata.json"
        completed = (
            metadata.exists() and json.loads(metadata.read_text()).get("status") == "complete"
        )
        if completed and json.loads(metadata.read_text())["config"] != json.loads(
            json.dumps(configs[method].dictionary())
        ):
            raise ValueError(f"{method}: completed run belongs to another recipe")
        command = [
            sys.executable,
            "-u",
            "-m",
            "racing.train",
            "--method",
            method,
            "--config",
            str(args.config_dir / f"{method}.toml"),
            "--shared",
            str(shared),
            "--output",
            str(directory),
        ]
        operations.append({"operation": "train", "method": method, "argv": command})
        write_json(args.root / "commands.json", operations)
        if not completed:
            execute(command, args.root / f"{method}.training.log")
    for method in METHODS:
        directory = args.root / method
        output = directory / "evaluation"
        command = [
            sys.executable,
            "-u",
            "-m",
            "racing.evaluate",
            "--checkpoint",
            str(directory / "last.pkl"),
            "--shared",
            str(shared),
            "--output",
            str(output),
        ]
        operations.append({"operation": "evaluate", "method": method, "argv": command})
        write_json(args.root / "commands.json", operations)
        if not (output / "metrics.json").exists():
            execute(command, args.root / f"{method}.evaluation.log")
    command = [sys.executable, "-m", "racing.summary", "--root", str(args.root)]
    operations.append({"operation": "summary", "argv": command})
    write_json(args.root / "commands.json", operations)
    execute(command, args.root / "summary.log")
    print(json.dumps({"status": "complete", "methods": METHODS, "root": str(args.root)}))


if __name__ == "__main__":
    main()
