"""Train a spatial prediction auxiliary using the original SADL PyTorch classes."""

import argparse
import hashlib
import json
from functools import partial
from pathlib import Path
from time import monotonic

import jax
import jax.numpy as jnp
import numpy as np
import optax
import torch
from collapse_study import CanonicalCapacityMatching
from module import MLP, SIGReg
from torch import nn

from crazyflow.yopo import model, planner, train, world

SOURCE = Path("assets/yopo/jax/policy.npz")
METHODS = ("task", "predict", "sadl")
BATCH = 8
RATE = 0.5


class Auxiliary:
    """Run the authors' modules on CPU and expose dL/dH to the JAX optimizer."""

    def __init__(self, seed: int, method: str) -> None:
        """Create the same projection and prediction weights for every paired seed."""
        torch.manual_seed(seed)
        self.project = MLP(64, 128, 32, norm_fn=nn.BatchNorm1d)
        self.predict = MLP(32, 128, 64, norm_fn=nn.BatchNorm1d)
        self.bridge = CanonicalCapacityMatching(
            SIGReg(knots=17, num_proj=1024),
            output_weight=0.015,
            bridge_weight=0.01 if method == "sadl" else 0.0,
            ridge=1e-3,
            snr=9.0,
            mode="reference_excitation_free_energy",
            demand_alpha=0.5,
        )
        self.opt = torch.optim.AdamW(
            [*self.project.parameters(), *self.predict.parameters()], lr=5e-4, weight_decay=0.01
        )
        self.task_only = method == "task"

    def step(self, h: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, dict]:
        """Return the exact auxiliary gradient at the spatial embeddings."""
        self.opt.zero_grad(set_to_none=True)
        v = torch.tensor(h).reshape(-1, 64).requires_grad_()
        gold = nn.functional.layer_norm(torch.tensor(target).reshape(-1, 64), (64,))
        z = self.project(v)
        result = self.bridge(v[:, None], z[None])
        prediction = nn.functional.mse_loss(self.predict(z), gold)
        loss = prediction + result["loss"]
        loss.backward()
        self.opt.step()
        grad = v.grad.detach().numpy().reshape(h.shape)
        stats = {
            k: float(result[k].detach())
            for k in (
                "input_capacity",
                "target_capacity",
                "canonical_capacity",
                "bridge_active",
                "spectral_penalty",
                "sigreg_loss",
            )
        }
        stats.update(predict_mse=prediction.item(), gradient_norm=float(np.linalg.norm(grad)))
        return (np.zeros_like(grad) if self.task_only else grad), stats


@jax.jit
def prepare(encoder: dict, teacher: model.State, data: tuple, key: jax.Array) -> tuple:
    """Sample one paired minibatch from the three training maps."""
    depth, position, rotation, _ = data
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    ids = jax.random.randint(k1, (BATCH,), 0, len(depth) - 1)
    idx = jax.random.randint(k2, (BATCH,), 0, depth.shape[1])
    p, r = position[ids, idx], rotation[ids, idx]
    clean = depth[ids, idx].astype(jnp.float32) / 65535.0
    mask = jax.random.bernoulli(k3, RATE, (BATCH, 6, 10))
    x = jnp.where(mask.repeat(16, 1).repeat(16, 2), 1.0, clean)[..., None]
    obs = train.launch_samples(planner.sample_obs(k4, r), r, k5, 0.25)
    h = model.backbone(encoder, teacher[1], x)[0]
    reference = model.backbone(*teacher, clean[..., None])[0]
    return (ids, p, r, x, obs), h, reference


def local_loss(
    encoder: dict, teacher: model.State, batch: tuple, esdf: jax.Array, grad_h: jax.Array
) -> tuple:
    """Apply the chain rule by contracting dL/dH with H at unchanged parameters."""
    ids, p, r, x, obs = batch
    h = model.backbone(encoder, teacher[1], x)[0]
    output = model.head(teacher[0], h, planner.prepare_input(obs))
    task, metrics = planner.loss(output, p, r, obs, lambda q: world.query_esdf(esdf, ids, q), 0.35)
    # This term is zero in value, with the PyTorch auxiliary gradient in reverse mode.
    inject = jnp.sum((h - jax.lax.stop_gradient(h)) * jax.lax.stop_gradient(grad_h))
    return task + inject, dict(task=task, **metrics)


OPT = optax.adamw(1e-5, weight_decay=0.01)


@partial(jax.jit, donate_argnums=(0,))
def update(
    state: tuple, teacher: model.State, batch: tuple, esdf: jax.Array, grad_h: jax.Array
) -> tuple:
    """Update only the YOPO visual encoder."""
    encoder, opt_state = state
    (_, metrics), grads = jax.value_and_grad(local_loss, has_aux=True)(
        encoder, teacher, batch, esdf, grad_h
    )
    changes, opt_state = OPT.update(grads, opt_state, encoder)
    return (optax.apply_updates(encoder, changes), opt_state), metrics


def main() -> None:
    """Run the paired task ablations and export ordinary YOPO weights."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[3072, 3073, 3074])
    parser.add_argument("--steps", type=int, default=192)
    parser.add_argument("--data", type=Path, default=Path("outputs/jepa-data"))
    parser.add_argument("--output", type=Path, default=Path("outputs/yopo-official"))
    args = parser.parse_args()
    if args.steps < 1 or args.steps % 32:
        parser.error("Use a positive multiple of 32 steps")
    torch.set_num_threads(1)
    info, data = train.dataset(args.data)
    teacher = model.load(SOURCE)
    args.output.mkdir(parents=True, exist_ok=False)
    config = dict(
        source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        official="zju3dv/SADL@45dc31a0c7019231932fe28dce28d49037a8cdda",
        steps=args.steps,
        seeds=args.seeds,
        methods=METHODS,
        mask_rate=RATE,
        batch=BATCH,
        collection=info,
        jax=jax.__version__,
        optax=optax.__version__,
        torch=torch.__version__,
        device=jax.devices()[0].device_kind,
        encoder_lr=1e-5,
        projection_lr=5e-4,
    )
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(config)
    start = monotonic()
    with (args.output / "training.jsonl").open("w") as log:
        for seed in args.seeds:
            for method in METHODS:
                aux = Auxiliary(seed, method)
                key = jax.random.key(seed)
                enc = {
                    n: v.copy() for n, v in teacher[0].items() if n.startswith("image_backbone.")
                }
                state = (enc, OPT.init(enc))
                history = []
                for i in range(1, args.steps + 1):
                    key, k = jax.random.split(key)
                    batch, h, ref = prepare(state[0], teacher, data, k)
                    grad, stats = aux.step(np.asarray(h), np.asarray(ref))
                    state, metrics = update(state, teacher, batch, data[-1], grad)
                    history.append(dict(**jax.device_get(metrics), **stats))
                    if i % 32 == 0:
                        means = {n: float(np.mean([v[n] for v in history])) for n in history[0]}
                        row = dict(seed=seed, method=method, step=i, **means)
                        print(f"{monotonic() - start:.1f}", row)
                        print(json.dumps(row, allow_nan=False), file=log, flush=True)
                        history.clear()
                model.save(
                    args.output / f"{method}-{seed}.npz", {**teacher[0], **state[0]}, teacher[1]
                )
                del state, aux


if __name__ == "__main__":
    main()
