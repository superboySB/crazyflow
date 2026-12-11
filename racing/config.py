"""One common task, interaction budget and network configuration for four methods."""

import math
import tomllib
from dataclasses import asdict, dataclass, fields
from pathlib import Path


@dataclass(frozen=True)
class Config:
    """The comparison changes the learning algorithm, never the physical task."""

    seed: int = 0
    drone: str = "cf21B_500"
    dt: float = 0.01
    substeps: int = 5
    episode_steps: int = 500
    action_scale: tuple = (0.20, 6.0, 6.0, 3.0)
    reference: str = "racing/data/reference.npz"
    num_envs: int = 256
    warmup_steps: int = 32
    wm_only_steps: int = 300
    iterations: int = 512
    collect_steps: int = 16
    horizon: int = 64
    actor_batch: int = 128
    actor_hidden: tuple = (512, 256, 128)
    actor_lr: float = 0.0003
    actor_lr_final: float | None = None
    critic_hidden: tuple = (256, 128)
    critic_lr: float = 0.0003
    wm_hidden: tuple = (256, 256, 256)
    wm_lr: float = 0.0004
    wm_window: int = 8
    wm_batch: int = 256
    wm_updates: int = 4
    replay_steps: int = 512
    gamma: float = 0.99
    gae_lambda: float = 0.95
    ppo_epochs: int = 4
    ppo_minibatches: int = 4
    ppo_clip: float = 0.2
    entropy_coef: float = 0.001
    exploration_std: float = 0.1
    grad_clip: float = 1.0
    critic_epochs: int = 5
    st_reg: float = 0.01
    st_fail_weight: float = 2.0
    save_every: int = 0
    eval_envs: int = 64
    eval_seed: int = 10000

    def dictionary(self) -> dict:
        """Return JSON-compatible experiment settings."""
        data = asdict(self)
        # Keep historical constant-LR checkpoint/shared identities unchanged.
        if self.actor_lr_final is None:
            del data["actor_lr_final"]
        return data

    def common_dictionary(self) -> dict:
        """Shared experiment settings; only the declared actor LR schedule may vary."""
        data = self.dictionary()
        data.pop("actor_lr_final", None)
        return data


def actor_learning_rate(cfg: Config, iteration: int) -> float:
    """Cosine decay on outer collection iterations, shared by all actor methods.

    PPO's minibatches all use the rate for their enclosing iteration. ``None``
    preserves the original constant-rate recipe and checkpoint state layout.
    """
    if cfg.actor_lr_final is None:
        return cfg.actor_lr
    progress = min(max((iteration - 1) / max(cfg.iterations - 1, 1), 0.0), 1.0)
    return cfg.actor_lr_final + 0.5 * (cfg.actor_lr - cfg.actor_lr_final) * (
        1.0 + math.cos(math.pi * progress)
    )


def _read_config(path: Path, visited: frozenset = frozenset()) -> dict:
    path = path.resolve()
    if path in visited:
        raise ValueError(f"Configuration inheritance cycle: {path}")
    data = tomllib.loads(path.read_text())
    base = data.pop("base", None)
    inherited = (
        {} if base is None else _read_config(path.parent / base, visited | frozenset((path,)))
    )
    return {**inherited, **data}


def load_config(path: str | Path | None = None, **overrides) -> Config:
    """Load a checked TOML configuration and explicit command-line overrides."""
    data = {} if path is None else _read_config(Path(path))
    data.update({key: value for key, value in overrides.items() if value is not None})
    names = {field.name for field in fields(Config)}
    if set(data) - names:
        raise ValueError(f"Unknown settings: {set(data) - names}")
    for key in ("action_scale", "actor_hidden", "critic_hidden", "wm_hidden"):
        if key in data:
            data[key] = tuple(data[key])
    cfg = Config(**data)
    if not math.isfinite(cfg.actor_lr) or cfg.actor_lr <= 0:
        raise ValueError("actor_lr must be finite and positive")
    if cfg.actor_lr_final is not None and (
        not math.isfinite(cfg.actor_lr_final) or not 0 <= cfg.actor_lr_final <= cfg.actor_lr
    ):
        raise ValueError("actor_lr_final must be finite and between zero and actor_lr")
    if min(cfg.num_envs, cfg.iterations, cfg.collect_steps, cfg.horizon) < 1:
        raise ValueError("Environment counts and budgets must be positive")
    if cfg.save_every < 0:
        raise ValueError("save_every must be nonnegative; zero keeps only last.pkl")
    if abs(cfg.dt / cfg.substeps - 0.002) > 1e-9:
        raise ValueError("This benchmark fixes physics at 500 Hz")
    if cfg.collect_steps * cfg.num_envs % cfg.ppo_minibatches:
        raise ValueError("PPO minibatches must divide a collected rollout")
    if cfg.warmup_steps < cfg.wm_window or cfg.replay_steps < cfg.warmup_steps + cfg.wm_only_steps:
        raise ValueError(
            "The replay must retain the shared prefix and have valid initial WM windows"
        )
    return cfg
