"""Matched four-way evaluation on unseen and historical paired Crazyflow matches."""

import shutil

import jax
import jax.numpy as j
import numpy as np

from .. import game, league, plant, train
from . import agents, arena, mimic, world
from .results import CASES, TEST_KEY, load, timed
from .runner import LOW, VALID_KEY, episode_metrics, write

STUDY_KEY = 88107
MAIN = ("ma", "mimic", "physical", "mappo")
EXTENSIONS = ("long_ma", "long_mimic")
ALL = (*MAIN, *EXTENSIONS, "cut")


def folder(source, name, seed):
    return (
        source
        / ("extended" if name in EXTENSIONS else "team")
        / name.removeprefix("long_")
        / str(seed)
    )


def manifest(source, seeds):
    """Precommit every checkpoint from validation history, before accessing test scores."""
    configs = {(m, s): load(folder(source, m, s) / "config.json") for s in seeds for m in ALL}
    histories = {(m, s): load(folder(source, m, s) / "history.json") for m, s in configs}
    for field in ("validate", "validation_key", "low_hash"):
        if len({cfg[field] for cfg in configs.values()}) != 1:
            raise ValueError(f"Unmatched {field}")
    for field in ("steps", "batch", "interval", "collect", "ma_lr"):
        if len({cfg[field] for (m, _), cfg in configs.items() if m in MAIN}) != 1:
            raise ValueError(f"Unmatched {field}")
    if len({len(h) for h in histories.values()}) != 1:
        raise ValueError("Different numbers of validation opportunities")
    budgets = {cfg["batch"] * cfg["steps"] for cfg in configs.values()}
    if len(budgets) != 1:
        raise ValueError("Total training budgets differ")
    shared_time = max(
        h[-1]["seconds"] for (m, _), h in histories.items() if m in ("mimic", "ma", "mappo")
    )
    if (source / "study" / "results.json").exists():
        # A partial retest must use the complete run's common deadline.
        original = load(source / "study" / "results.json")["selection"]
        complete = {int(x) for x in original["seeds"]}
        if set(seeds) < complete:
            shared_time = original["deadline"]
    lower = min(cfg["simulated"] for (m, _), cfg in configs.items() if m == "mimic")
    manifest = {"deadline": shared_time, "simulator_cap": lower, "seeds": {}}
    for s in seeds:
        selected = {}
        for m in ALL:
            path = folder(source, m, s)
            cfg = configs[m, s]
            history = histories[m, s]
            if cfg["validation_key"] != VALID_KEY or cfg["low_hash"] != league.fingerprint(LOW):
                raise ValueError("Unexpected low-level policy or validation seed")
            if cfg["simulated"] + cfg["imagined"] != cfg["steps"] * cfg["batch"]:
                raise ValueError("Hidden sample cost")
            if cfg["seed"] != s or cfg["actor_hash"] != league.fingerprint(path / "actor.npz"):
                raise ValueError("Checkpoint or seed mismatch")
            best = max(history, key=lambda x: x["reward"])
            if best != load(path / "selection.json"):
                raise ValueError("Selected actor did not maximize validation return")

            choices = {"full": best}
            if m in MAIN:
                choices["clock"] = timed(history, shared_time)
                allowed = [
                    v
                    for v in history
                    if cfg["simulated"] <= lower or v["step"] * cfg["batch"] <= lower
                ]
                choices["real"] = max(allowed, key=lambda x: x["reward"])
            entries = {}
            for label, choice in choices.items():
                k = choice["step"]
                name = "actor.npz" if k == best["step"] else f"selected-{k}.npz"
                file = path / name
                if name != "actor.npz" and (path / "snapshots").is_dir():
                    shutil.copyfile(path / "snapshots" / f"{k}.npz", file)
                entry = dict(
                    step=k, file=name, sha256=league.fingerprint(file), time=choice["seconds"]
                )
                if (source / "study" / "results.json").exists() and not (
                    path / "snapshots"
                ).is_dir():
                    if entry != original["seeds"][str(s)][m]["entries"][label]:
                        raise ValueError("Unverified release checkpoint")
                entries[label] = entry
            artifacts = {}
            if m not in ("physical", "mappo"):
                artifacts["world.npz"] = league.fingerprint(path / "world.npz")
            if m in ("cut", "mimic", "long_mimic"):
                artifacts["critic.npz"] = league.fingerprint(path / "critic.npz")
                if (
                    artifacts["world.npz"] != cfg["world_hash"]
                    or artifacts["critic.npz"] != cfg["critic_hash"]
                ):
                    raise ValueError("Mismatched critic or transition model")
            selected[m] = {
                "entries": entries,
                "artifacts": artifacts,
                "seconds": cfg["seconds"],
                "simulated": cfg["simulated"],
                "imagined": cfg["imagined"],
                "updates": cfg["updates"],
            }
        manifest["seeds"][str(s)] = selected
    return manifest


def model_metrics(p, key, model, actor, seg, critic=None):
    """Compare learned and true states on independent, on-policy physical matches."""
    n = seg.stage.shape[1]
    first, second = jax.random.split(key)
    _, domain, rest = game.reset(p, first, n, game.CASES["duel"], far_serves=True)
    anchors, _ = arena.station_set(second, n, 1.0)
    ctx = arena.Context(anchors, domain, rest)
    start = jax.tree.map(lambda x: x[0], seg.source)
    eps = j.zeros((3, n, 2))
    obs = world.diagnostics(p, model, (seg, ctx))
    pred = world.imagine(p, model, actor, start, ctx, eps).sum(0) / 4.5
    obs["closed_mae"] = j.mean(j.abs(pred - agents.team_return(seg)))
    if critic is not None:
        state_values = jax.vmap(mimic.value, in_axes=(None, 0, 0))(critic, seg.source, seg.stage)
        returns = j.cumsum(arena.score(seg)[::-1] / 4.5, axis=0)[::-1]
        obs["critic_mae"] = j.abs(state_values - returns).mean()

        # Independent per-action sensitivity. Cutting V leaves identical forward returns.
        def terminal(e):
            _, value = mimic.windows(p, model, critic, actor, seg, ctx, e, 1)
            return value.sum()

        grad = jax.grad(terminal)(eps)
        obs["terminal_first_aim"] = j.linalg.norm(grad[0], axis=-1).mean()
    return obs


def episodes(p, low, n):
    @jax.jit
    def simulate(actor, key, noise, spread, interpolate, clip):
        seg, frames = arena.simulate(
            p,
            low,
            actor,
            key,
            j.zeros((3, n, 2)),
            noise=noise,
            spread=spread,
            full=True,
            interpolate=interpolate,
        )
        metrics = episode_metrics(seg, frames)
        first, second, attack = arena.score(seg)
        actual, _, _ = arena.predict_contact(seg.next.ball[2], j.full((n, 1), 0.2))
        target = arena.aim(seg.stage[2], seg.pre_tanh[2])
        metrics.update(
            pass_quality=first,
            set_quality=second,
            attack_quality=attack / 2.5,
            defender_y=seg.source.drones[2, :, 3, 1],
            target_y=target[:, 1],
            landing_y=actual[:, 1],
        )
        end, _ = league.terminal(frames[-1])
        return metrics, seg, tuple(x[:, clip] for x in frames), end[clip]

    return simulate


def run(args):
    source = args.source
    if source is None:
        raise ValueError("Use --source outputs or --source release/bptt")
    args.output.mkdir(parents=True, exist_ok=True)
    selection = manifest(source, args.seed)
    p = plant.load_vehicle("release/vehicle.toml", "release/controller.toml")
    low = train.load(LOW)
    play = episodes(p, low, args.episodes)
    inspect = jax.jit(model_metrics)
    primary = jax.random.key(STUDY_KEY)
    metrics = {}
    rows, arrays = [], []
    results = {}
    for seed in args.seed:
        for method in ALL:
            d = folder(source, method, seed)
            choices = selection["seeds"][str(seed)][method]["entries"]
            for budget, choice in choices.items():
                params = train.load(d / choice["file"])
                for split, key in (("fresh", primary), ("previous", jax.random.key(TEST_KEY))):
                    if split == "previous" and budget != "full":
                        continue
                    for case, spec in CASES.items():
                        cache_key = (choice["sha256"], case, split)
                        if cache_key not in results:
                            scores, seg, _, _ = play(params, key, *spec, 0)
                            results[cache_key] = jax.device_get(scores)
                            if (
                                budget == "full"
                                and split == "fresh"
                                and case == "duel"
                                and method != "mappo"
                                and method != "physical"
                            ):
                                model = train.load(d / "world.npz")
                                critic = (
                                    train.load(d / "critic.npz")
                                    if method in ("mimic", "cut", "long_mimic")
                                    else None
                                )
                                probe = inspect(p, key, model, params, seg, critic)
                                metrics.setdefault(str(seed), {})[method] = {
                                    k: float(v) for k, v in probe.items()
                                }
                        scores = results[cache_key]
                        arrays.append(scores)
                        summary = {k: float(np.mean(x)) for k, x in scores.items()}
                        rows.append(
                            dict(
                                split=split,
                                case=case,
                                method=method,
                                budget=budget,
                                seed=seed,
                                **summary,
                            )
                        )
            print(seed, method, "done", flush=True)

    # Two fixed episode-zero clips and the earliest disagreement in the shifted-defense set.
    clips = [("duel", args.seed[0], 0, "serve"), ("gust", args.seed[0], 0, "gust")]
    for seed in args.seed:
        votes = np.stack(
            [
                results[
                    (
                        selection["seeds"][str(seed)][m]["entries"]["full"]["sha256"],
                        "shift",
                        "fresh",
                    )
                ]["net"]
                for m in MAIN
            ]
        )
        divergent = np.flatnonzero(np.ptp(votes, axis=0) > 0)
        if len(divergent):
            clips.append(("shift", seed, int(divergent[0]), "contrast"))
            break
    if len(clips) == 2:
        clips.append(("shift", args.seed[0], 0, "contrast"))

    dest = args.output / "clips"
    dest.mkdir(exist_ok=True)
    for case, seed, episode, name in clips:
        for m in MAIN:
            actor = train.load(folder(source, m, seed) / "actor.npz")
            vals, _, trace, end = play(actor, primary, *CASES[case], episode)
            data = {
                k: np.asarray(a)[: int(end) + 1]
                for k, a in zip(("x", "ball", "velocity", "events"), trace)
            }
            np.savez(dest / f"{name}-{m}.npz", **data, reward=float(vals["reward"][episode]))
    columns = ("reward", "net", "seconds_played", "complete", "defender_y", "target_y", "landing_y")
    np.savez_compressed(
        args.output / "episodes.npz", **{k: np.stack([x[k] for x in arrays]) for k in columns}
    )
    report = dict(
        n=args.episodes,
        device=jax.devices()[0].device_kind,
        holdout=STUDY_KEY,
        previous=TEST_KEY,
        selection=selection,
        model=metrics,
        clips=clips,
        rows=rows,
    )
    write(args.output / "results.json", report)


def audit(args):
    """Rerun just the four full-budget policies and compare every match to a saved study."""
    source = args.source
    if source is None:
        raise ValueError("Specify --source release/bptt or --source outputs")
    meta = load(source / "study/results.json")
    if meta["holdout"] != STUDY_KEY:
        raise ValueError("Unexpected study key")
    args.output.mkdir(parents=True, exist_ok=True)
    manifest(source, args.seed)
    p = plant.load_vehicle("release/vehicle.toml", "release/controller.toml")
    fn = episodes(p, train.load(LOW), meta["n"])
    rows = []
    with np.load(source / "study/episodes.npz") as archive:
        saved = {k: archive[k] for k in ("net", "reward", "complete")}
    for i, row in enumerate(meta["rows"]):
        s, m = row["seed"], row["method"]
        if (
            s not in args.seed
            or m not in MAIN
            or row["split"] != "fresh"
            or row["budget"] != "full"
        ):
            continue
        policy = train.load(folder(source, m, s) / "actor.npz")
        actual, _, _, _ = fn(policy, jax.random.key(STUDY_KEY), *CASES[row["case"]], 0)
        score = np.asarray(actual["reward"])
        rows.append(
            dict(
                seed=s,
                method=m,
                case=row["case"],
                outcome_differences=int((np.asarray(actual["net"]) != saved["net"][i]).sum()),
                complete_differences=int(
                    (np.asarray(actual["complete"]) != saved["complete"][i]).sum()
                ),
                score_delta=float(score.mean() - saved["reward"][i].mean()),
                episode_mae=float(np.abs(score - saved["reward"][i]).mean()),
            )
        )
    report = dict(device=jax.devices()[0].device_kind, episodes=meta["n"], rows=rows)
    write(args.output / "audit.json", report)
    print(len(rows), "paired groups checked", flush=True)
