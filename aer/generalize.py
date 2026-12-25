"""Evaluate frozen recovery policies on a predeclared room suite; retain every rollout."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from aer.bridge import RemoteFlight
from aer.deadline import score
from aer.evaluate import metrics, read_policy, run
from aer.holdout import CONTROLS, COUNT, LAYOUTS, sample
from aer.language import prompts
from aer.novelty import digest
from aer.physics import Flight

ASSETS = Path(__file__).parent / "assets"


def evaluate(a: argparse.Namespace) -> None:
    """Verify model and room identities before inference; keep timing windows paired."""
    import numpy as np

    torch.backends.cuda.matmul.allow_tf32 = True
    old = json.loads((ASSETS / "challenge.json").read_text())["policies"]
    plan = json.loads(a.audit.read_text())
    plan = plan.get("audit", plan)
    pack = torch.load(ASSETS / "prompts.pt", map_location="cpu", weights_only=True)
    if pack["commands"] != prompts():
        raise ValueError("Prompt table mismatch")
    vectors = pack["vectors"].to(a.device)
    if a.memory:
        from aer.memory import NAMES, load

        layouts = list(NAMES)
        cases = {layout: load(a.audit.parent, layout) for layout in layouts}
    else:
        layouts = a.layout or list(LAYOUTS + CONTROLS)
        cases = {layout: sample(COUNT, layout) for layout in layouts}
    for layout, case in cases.items():
        if digest(*case) != plan["layouts"][layout]["sha256"]:
            raise ValueError(f"Rooms differ from the audit: {layout}")
    init = cases[layouts[0]][1]
    flight = RemoteFlight(init, a.port) if a.port else Flight(init)
    try:
        for seed in a.seeds:
            out = a.out / f"seed{seed}"
            out.mkdir(parents=True, exist_ok=True)
            for tag in a.policy:
                model = "exit" if tag == "jepa" else "exit-bc"
                suffix = f"-s{seed}" if seed else ""
                path = (
                    a.trained / (model + suffix) / "final.pt"
                    if a.trained
                    else ASSETS / ("slalom-" + model + suffix + ".pt")
                )
                sha = hashlib.sha256(path.read_bytes()).hexdigest()
                if sha != old[model + suffix + ":final"]["sha256"]:
                    raise ValueError(f"Wrong training checkpoint for {model} seed {seed}")
                net, step = read_policy(path, a.device)
                for mode in a.modes:
                    for layout, case in cases.items():
                        key = f"{tag}-{layout}-{mode}"
                        log = run(flight, net, vectors, case, mode, steps=240)
                        m = metrics(log)
                        curve = score(log["outcome"], log["length"], 240)
                        meta = dict(
                            policy=tag,
                            seed=seed,
                            step=step,
                            steps=240,
                            split="memory" if a.memory else "holdout",
                            layout=layout,
                            mode=mode,
                            sha256=sha,
                            rooms_sha256=digest(*case),
                            curve=curve,
                            **m,
                        )
                        np.savez_compressed(out / (key + ".npz"), **log)
                        (out / (key + ".json")).write_text(
                            json.dumps(meta, indent=2, allow_nan=False) + "\n"
                        )
                        print(
                            seed, key, curve[0]["success"], m["success"], m["collision"], flush=True
                        )
    finally:
        flight.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audit", type=Path, default=ASSETS / "generalization.json")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--trained",
        type=Path,
        help="Optional original full checkpoint tree instead of archived weights",
    )
    p.add_argument("--seeds", type=int, choices=(0, 1, 2), nargs="+", default=[0])
    p.add_argument("--policy", nargs="+", choices=("jepa", "bc"), default=["jepa", "bc"])
    p.add_argument("--modes", nargs="+", choices=("normal", "stack"), default=["normal", "stack"])
    p.add_argument("--layout", nargs="+", choices=LAYOUTS + CONTROLS)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument(
        "--memory", action="store_true", help="Compare seen versus fresh draws separately"
    )
    p.add_argument("--port", type=int)
    evaluate(p.parse_args())
