"""Fly a selected actor or FLARE's pre-trained actor in the native Genesis GUI."""

from argparse import ArgumentParser
from pathlib import Path

import torch

from . import challenge, core, viewer


def inference(weights, device, jax):
    if jax:
        import jax.numpy as jnp
        import numpy as np

        from .parity import infer

        params = {k: jnp.asarray(t.cpu().numpy()) for k, t in weights.items()}

        def action(obs):
            out = infer(params, jnp.asarray(obs.cpu().numpy()))
            return torch.tensor(np.asarray(out), device=device)

        return action
    from rsl_rl.modules import ActorCritic

    actor = ActorCritic(26, 26, 4, **core.config()[1]["policy"]).to(device)
    actor.actor.load_state_dict(weights)
    actor.eval()
    return actor.act_inference


@torch.no_grad()
def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="upstream")
    parser.add_argument(
        "--scene", choices=["normal", "gust", "lag", "combined"], default="normal"
    )
    parser.add_argument("--source", type=Path, default=Path("release"))
    parser.add_argument("--route", type=int, default=0)
    parser.add_argument("--frames", type=int, default=1500)
    parser.add_argument(
        "--jax",
        action="store_true",
        help="Use JAX for the actor and FLARE for the environment",
    )
    args = parser.parse_args()
    if not 0 <= args.route < 256 or not 1 <= args.frames <= 1500:
        parser.error("Use route 0 to 255, frames 1 to 1500")
    viewer.configure()
    device = core.boot(challenge.FILM)
    path = (
        core.OFFICIAL
        if args.name == "upstream"
        else args.source / args.name / "best.pt"
    )
    action = inference(core.actor(path, device), device, args.jax)
    env = core.scene(1, device, viewer=True)
    run = challenge.Challenge(
        env, challenge.routes(challenge.FILM, args.route + 1)[-1:], [args.scene]
    )
    obs = run.reset()
    passed = 0
    for i in range(args.frames):
        obs, _, _, done, _ = run.step(action(obs))
        if done.item():
            break
        passed += int(run.monitor.arrivals.item())
    print(dict(steps=i + 1, passes=passed, terminated=bool(done.item())), flush=True)


if __name__ == "__main__":
    main()
