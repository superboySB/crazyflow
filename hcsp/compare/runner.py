"""Collection, matched validation, and training budgets. Never read a test set here."""

import json
import time
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np
from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.compat.proto.summary_pb2 import Summary
from tensorboard.summary.writer.event_file_writer import EventFileWriter

from .. import league, plant, train
from . import agents, arena

VALID_KEY = 35217
LOW = Path("release/best.npz")


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, default=str, allow_nan=False) + "\n")


class Log:
    def __init__(self, args, seed):
        self.start = time.perf_counter()
        self.path = args.output / args.command / str(seed)
        self.path.mkdir(parents=True, exist_ok=False)
        (self.path / "snapshots").mkdir()
        self.writer = EventFileWriter(str(self.path / "tensorboard"))
        self.history = []
        self.best = -np.inf
        self.config = dict(
            vars(args),
            seed=seed,
            low_hash=league.fingerprint(LOW),
            device=jax.devices()[0].device_kind,
            validation_key=VALID_KEY,
        )
        self.config.pop("source", None)
        self.config.pop("episodes", None)

    def elapsed(self):
        return time.perf_counter() - self.start

    def scalar(self, name, values, step):
        fields = [
            Summary.Value(tag=f"{name}/{k}", simple_value=float(v)) for k, v in values.items()
        ]
        if not np.isfinite([x.simple_value for x in fields]).all():
            raise ValueError(f"non-finite {name} metrics at {step}")
        self.writer.add_event(
            Event(wall_time=time.time(), step=step, summary=Summary(value=fields))
        )

    def validate(self, fn, params, step):
        result = {k: float(v) for k, v in fn(params).items()}
        result.update(step=step, seconds=self.elapsed())
        self.history.append(result)
        self.scalar("validation", result, step)
        train.save(self.path / "snapshots" / f"{step}.npz", params)
        if result["reward"] > self.best:
            self.best = result["reward"]
            train.save(self.path / "actor.npz", params)
            write(self.path / "selection.json", result)
        write(self.path / "history.json", self.history)
        self.writer.flush()
        print(self.path, step, {k: round(v, 5) for k, v in result.items()}, flush=True)

    def finish(self, **stats):
        self.writer.close()
        write(
            self.path / "config.json",
            dict(
                self.config,
                **stats,
                seconds=self.elapsed(),
                actor_hash=league.fingerprint(self.path / "actor.npz"),
            ),
        )


def episode_metrics(seg, frames):
    _, _, _, events = frames
    end, points = league.terminal(events)
    return dict(
        reward=agents.team_return(seg),
        win=(points == 1).astype(float),
        loss=(points == -1).astype(float),
        net=points.astype(float),
        seconds_played=(end + 1) * 0.01,
        complete=seg.touched[2].astype(float),
    )


def make_validation(p, low, n):
    @jax.jit
    def validate(actor):
        seg, frames = arena.simulate(
            p, low, actor, jax.random.key(VALID_KEY), j.zeros((3, n, 2)), full=True
        )
        return jax.tree.map(j.mean, episode_metrics(seg, frames))

    return validate


def actor_for(seed):
    return agents.actor(jax.random.key(seed))


def environment_key(seed, step):
    return jax.random.fold_in(jax.random.key(seed + 100), step)


def mappo(args, seed):
    log = Log(args, seed)
    p = plant.load_vehicle("release/vehicle.toml", "release/controller.toml")
    low = train.load(LOW)
    validate = make_validation(p, low, args.validate)
    make, update = agents.make_ppo(args.steps, args.ppo_lr, args.epochs)
    w, opt = make(actor_for(seed), jax.random.key(seed + 200))

    @jax.jit
    def step(w, opt, key, i):
        sigma = agents.exploration(i, args.steps)
        env_key, noise_key = jax.random.split(key)
        eps = sigma * jax.random.normal(noise_key, (3, args.batch, 2))
        seg, _ = arena.simulate(p, low, w[0], env_key, eps)
        # PPO differentiates only the ratio and value losses for the stored transitions.
        return update(w, opt, jax.tree.map(jax.lax.stop_gradient, seg), sigma)

    log.validate(validate, w[0], 0)
    for i in range(1, args.steps + 1):
        w, opt, stats = step(w, opt, environment_key(seed, i), i)
        if i % 8 == 0 or i == 1:
            log.scalar("train", stats, i)
        if i % args.interval == 0 or i == args.steps:
            log.validate(validate, w[0], i)
    log.finish(simulated=args.steps * args.batch, imagined=0, updates=args.steps)
