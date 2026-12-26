"""Rebuild direct policy training commands from saved configs, in dependency order."""

import argparse
import hashlib
import json
import math
import re
import shlex
import subprocess
import sys
from pathlib import Path

# Only these entry points and flags can reach subprocess.run. Old runs may predate
# --guard and --refine, which are both disabled when absent from config.json.
_COMMON = ("seed", "pool", "batch", "horizon", "steps", "interval", "lr")
_TRACK = ("mode", "count", "speed", "end_speed", "stages")
_OPTIONS = {
    "direct_ppo": _COMMON + _TRACK + ("style", "std"),
    "direct_bptt": _COMMON + _TRACK + ("radius", "safety", "decay"),
    "style_init": _COMMON + ("style", "stress", "fit"),
}
_SWITCHES = {"direct_ppo": "continuous", "direct_bptt": "guard"}
_FLOATS = {"anchor", "lr", "speed", "end_speed", "std", "radius", "safety", "decay", "stress"}
_CHOICES = {
    "mode": ("raw", "local", "range", "body", "decode"),
    "style": ("track", "orbit", "approach", "powerloop", "corkscrew"),
}


def _verify(path: Path, expected: str) -> None:
    if path.suffix != ".npz":
        raise ValueError(f"Expected an NPZ checkpoint, got {path}")
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch: {path}")


def _arguments(cfg: dict) -> tuple[list[str], str]:
    """Translate trainer options, discarding logged paths, device and telemetry metadata."""
    if not isinstance(cfg, dict):
        raise ValueError("Expected a JSON object in config.json")
    if "teacher" in cfg:
        module, parent = "style_init", "refine"
    else:
        module, parent = ("direct_ppo" if "std" in cfg else "direct_bptt"), "init"
    options = _OPTIONS[module]
    if module == "direct_ppo" and "anchor" in cfg:
        options += ("anchor",)
    switch = _SWITCHES.get(module)
    allowed = {*options, "out", "device", "update_names", parent, parent + "_sha256"}
    if switch:
        allowed.update([switch, "surge"])
    else:
        allowed.update(["mode", "teacher", "teacher_sha256"])
        if cfg.get("mode") != "body":
            raise ValueError("Expected body mode for style_init")
    missing, unknown = set(options) - cfg.keys(), cfg.keys() - allowed
    if missing or unknown:
        raise ValueError(f"{module}: missing {sorted(missing)}, unknown {sorted(unknown)}")

    if cfg.get("guard") and not cfg.get("init"):
        raise ValueError("--guard requires --init")
    if module == "style_init" and cfg["style"] == "track":
        raise ValueError("style_init requires a cinematic style")
    if cfg.get("refine") and (
        cfg["style"] not in ("powerloop", "corkscrew") or cfg["horizon"] != 100
    ):
        raise ValueError("--refine requires acrobatics and horizon 100")
    args = [sys.executable, "-m", f"cinema.{module}"]
    for key in options:
        value = cfg[key]
        if key in _CHOICES:
            valid = value in _CHOICES[key]
        elif key in _FLOATS:
            valid = type(value) in (int, float) and math.isfinite(value)
        else:
            valid = type(value) is int
        if not valid:
            raise ValueError(f"Invalid value for {key}: {value!r}")
        args.extend(["--" + key.replace("_", "-"), str(value)])
    if switch:
        if not isinstance(cfg.get("surge", False), bool):
            raise ValueError("Expected a boolean for surge")
        if cfg.get("surge"):
            args.append("--surge")
        if not isinstance(cfg.get(switch, False), bool):
            raise ValueError(f"Expected a boolean for {switch}")
        if cfg.get(switch):
            args.append("--" + switch)
    else:
        teacher = Path(cfg["teacher"])
        _verify(teacher, cfg.get("teacher_sha256"))
        args.extend(["--teacher", str(teacher)])
    return args, parent


def plan(runs: list[Path], out: Path, *, frozen_parents: bool = False) -> list[list[str]]:
    """Preflight every requested run before returning any command to the executor."""
    commands = []
    sources = {}
    visiting = set()

    def visit(run: Path) -> None:
        key = run.resolve()
        if not run.name or run.name == "..":
            raise ValueError("Supply the path to a named training run")
        if key in visiting:
            raise ValueError(f"Dependency cycle at {run}")
        if run.name in sources:
            if sources[run.name] != key:
                raise ValueError(f"Conflicting input directories named {run.name}")
            return
        dest = out / run.name
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(f"Output already exists: {dest}")
        visiting.add(key)
        cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
        args, option = _arguments(cfg)
        if cfg.get(option) is not None:
            # Ignore the original training host's output root. Only a sibling's
            # checkpoint filename and run name are portable between checkouts.
            original = Path(cfg[option])
            name = original.parent.name
            if (
                not name
                or ".." in original.parts
                or not re.fullmatch(r"(?:actor|fit|stage[0-9]+)\.npz", original.name)
            ):
                raise ValueError(f"Invalid {option} checkpoint: {original}")
            sibling = run.parent / name
            if frozen_parents:
                checkpoint = sibling / original.name
                _verify(checkpoint, cfg.get(option + "_sha256"))
            else:
                visit(sibling)
                checkpoint = out / name / original.name
            args.extend(["--" + option, str(checkpoint)])
        commands.append([*args, "--out", str(dest)])
        sources[run.name] = key
        visiting.remove(key)

    for run in runs:
        visit(run)
    return commands


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+", help="Run directories with config.json")
    parser.add_argument("--out", type=Path, default=Path("outputs/refit"))
    parser.add_argument("--execute", action="store_true", help="Run the printed commands in order")
    parser.add_argument(
        "--frozen-parents",
        action="store_true",
        help="Use SHA-256 verified sibling checkpoints instead of retraining them",
    )
    args = parser.parse_args()
    try:
        commands = plan(args.runs, args.out, frozen_parents=args.frozen_parents)
        for cmd in commands:
            print(shlex.join(["./cine", "python", *cmd[1:]]), flush=True)
        if args.execute:
            for cmd in commands:
                # Reserve a fresh directory even if another job started after preflight.
                Path(cmd[-1]).mkdir(parents=True, exist_ok=False)
                subprocess.run(cmd, check=True)
    except (OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
