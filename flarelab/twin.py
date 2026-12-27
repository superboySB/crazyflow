"""Compare independent JAX and RSL policy feedback in paired native Genesis simulations."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from . import challenge, core, view

KEY = 902341
TIMES = (1, 10, 25, 50, 100, 200)


def peak(x):
    return float(torch.linalg.vector_norm(x[0] - x[1], dim=-1).max().item())


@torch.no_grad()
def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("release"))
    parser.add_argument("--output", type=Path, default=Path("outputs/check"))
    parser.add_argument("--routes", type=int, default=8)
    opts = parser.parse_args()
    if not 1 <= opts.routes <= 64:
        parser.error("Use 1 to 64 paired routes")
    device = core.boot(KEY)
    if device != "cpu":
        raise RuntimeError("This check uses CPU Genesis and JAX. Run ./flare twin.")
    paths = [core.OFFICIAL, *sorted(opts.source.glob("*/best.pt"))]
    names = ["upstream", *[p.parent.name for p in paths[1:]]]
    policies = [
        (
            view.inference(core.actor(path, device), device, False),
            view.inference(core.actor(path, device), device, True),
        )
        for path in paths
    ]
    shape = (len(paths), 2, opts.routes)
    n = int(np.prod(shape))
    env = core.scene(n, device)
    run = challenge.Challenge(env, challenge.routes(KEY, opts.routes), ["normal"] * n)
    x = run.reset()
    passed = torch.zeros(shape, dtype=torch.int32)
    ever_failed = torch.zeros(shape, dtype=torch.bool)
    rows = []
    different = torch.zeros((len(paths), opts.routes), dtype=torch.bool)
    for t in range(1, max(TIMES) + 1):
        states = x.reshape(*shape, 26)
        action = torch.stack(
            [
                torch.stack([policy(states[i, j]) for j, policy in enumerate(pair)])
                for i, pair in enumerate(policies)
            ]
        )
        x, _, _, done, _ = run.step(action.reshape(n, 4))
        ever_failed |= done.reshape(shape).bool()
        passed += run.monitor.arrivals.reshape(shape) & ~ever_failed
        different |= (passed[:, 0] != passed[:, 1]) | (
            ever_failed[:, 0] != ever_failed[:, 1]
        )
        pos = run.monitor.pos.reshape(*shape, 3)
        load = run.monitor.payload.reshape(*shape, 3)
        for i, name in enumerate(names):
            item = dict(
                name=name,
                step=t,
                max_uav_m=peak(pos[i]),
                max_load_m=peak(load[i]),
                max_action=float((action[i, 0] - action[i, 1]).abs().max()),
                any_failure=int(ever_failed[i].any(0).sum()),
                event_mismatch=int(different[i].sum()),
            )
            rows.append(item)
            if t in TIMES:
                print(item)
    opts.output.mkdir(parents=True, exist_ok=True)
    core.write(
        opts.output / "twin.json",
        dict(
            key=KEY,
            routes=opts.routes,
            device=device,
            rows=rows,
            weights={name: core.digest(p) for name, p in zip(names, paths)},
        ),
    )


if __name__ == "__main__":
    main()
