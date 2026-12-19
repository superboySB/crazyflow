"""Measure recursive action-conditioned forecasts with no future images in the predictor."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from scale_nav.data import load_episodes
from scale_nav.full_dataset import digest, load_dict
from scale_nav.full_student import transform_text
from scale_nav.metric_transition import MetricTransition
from scale_nav.transition import advance
from scripts.metric_suite import upper_folder
from scripts.train_metric import prepare
from scripts.train_student import write_json

FAMILIES = ("centered", "sig-center", "adapt/jepa", "adapt/views")


def valid_starts(ids, steps):
    """A valid action block must lie entirely inside one contiguous episode."""
    if steps < 1 or steps >= len(ids):
        raise ValueError("Invalid prediction horizon")
    return torch.where((ids[1:] == ids[:-1]).unfold(0, steps, 1).all(1))[0]


@torch.inference_mode()
def probe(model, d, text, steps):
    idx = d.eval_idx
    if len(idx) != 5614 or d.ids[idx].unique().numel() != 140:
        raise ValueError("Unexpected validation split")
    k = valid_starts(d.ids[idx], steps)
    start = idx[k]
    if not torch.equal(idx[k + steps], start + steps):
        raise ValueError("Discontinuous validation frames")
    sums = {}

    def accumulate(name, value):
        sums[name] = sums.get(name, 0.0) + float(value.double().sum())

    alternate = start.roll(len(start) // 2)
    for part in torch.arange(len(start)).split(384):
        i = start[part]
        other = alternate[part]
        z0 = model.encode(d.x[i])
        caption = text[d.ids[i]]

        def decode(z, j, i=i, caption=caption):
            hint = torch.zeros(len(i), 1, 3, device=i.device)
            hint[:, 0, 2] = d.yaw[i + j]
            return model.decode(z[:, None], caption, hint, torch.zeros_like(hint))[0][:, 0]

        def forecast(z, a):
            return model.forecast(z[:, None], model.action_encoder(a[:, None]))[:, 0]

        state = wrong = z0
        point = decode(z0, 0)
        for j in range(steps):
            # The two rollouts share only z0. No teacher forcing or previous-image context.
            state = forecast(state, d.actions[i + j])
            wrong = forecast(wrong, d.actions[other + j])
            point = advance(point, d.physical[i + j])
        target = model.encode(d.x[i + steps])
        goal = d.goal[i + steps]
        for name, z in (("actual", state), ("shuffled", wrong), ("copy", z0)):
            accumulate(name + "_mse", F.mse_loss(z, target, reduction="none").mean(-1))
            accumulate(name + "_m", (decode(z, steps) - goal).norm(dim=-1))
        accumulate("carry_m", (point - goal).norm(dim=-1))
        accumulate("observed_m", (decode(target, steps) - goal).norm(dim=-1))
    return {"windows": len(start), **{key: total / len(start) for key, total in sums.items()}}


def main(nav, output):
    root = nav / "runs/dec20"
    source = nav / "refs/ScaleNav"
    d = prepare(
        SimpleNamespace(
            root=nav / "data/full",
            source=source,
            dual=True,
            siglip_text=root / "poses/train-siglip.pt",
        ),
        device="cpu",
    )
    eps = load_episodes(source, instructions="diverse")
    table = load_dict(nav / "runs/vla/text/diverse-umt5.pt")
    raw = torch.stack([table[e.instruction] for e in eps])
    result = {}
    for family in FAMILIES:
        result[family] = []
        for seed in range(3):
            folder = upper_folder(root, family) / f"wp-{seed}"
            ck = load_dict(folder / "best.pt")
            pick = json.loads((folder / "selected.json").read_text())
            if (
                pick["sha256"] != digest(folder / "best.pt")
                or ck["seed"] != seed
                or not ck["centered"]
            ):
                raise ValueError("Mismatched transition model")
            model = MetricTransition(seed, dual=True, compass=True, centered=True).eval()
            model.load_state_dict(ck["model"])
            text = (
                d.phrases[0, :, 1] if ck.get("siglip_text") else transform_text(raw, ck["text_fit"])
            )
            results = {str(h): probe(model, d, text, h) for h in (1, 3)}
            for a, b in [
                ("actual_mse", "next_mse"),
                ("copy_mse", "copy_mse"),
                ("shuffled_mse", "shuffled_mse"),
            ]:
                if abs(results["1"][a] - pick["val"][b]) > 1e-5:
                    raise ValueError("Single-step mismatch")
            result[family].append({"seed": seed, "sha256": pick["sha256"], **results})
            print(family, seed, results["3"], flush=True)
    write_json(output, result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nav", type=Path, default=Path("/nav"))
    p.add_argument("--output", type=Path, default=Path("reports/metric_rollout.json"))
    args = p.parse_args()
    torch.set_num_threads(4)
    main(args.nav, args.output)
