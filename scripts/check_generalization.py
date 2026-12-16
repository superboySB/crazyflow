"""Measure the teacher-forced action error on all demonstrations after model selection."""

import argparse
from pathlib import Path

import torch

from scale_nav.full_dataset import FullData, digest, load_dict
from scale_nav.full_student import make_model
from scale_nav.visual_features import VARIANTS
from scripts.train_student import write_json


@torch.inference_mode()
def action_errors(data, checkpoint):
    name = checkpoint["variant"]
    vis, lang = VARIANTS[name]
    model = make_model(name, checkpoint["seed"], checkpoint["kind"])
    model.load_state_dict(checkpoint["model"])
    model.eval().to(data.device)
    data.bind_text(lang, checkpoint["text_fit"])
    for key, value in checkpoint["text_fit"].items():
        torch.testing.assert_close(data.fits[lang][key].cpu(), value)
    torch.testing.assert_close(checkpoint["mean"], data.mean.cpu())
    torch.testing.assert_close(checkpoint["std"], data.std.cpu())
    result = {}
    for split, ids in (("train", data.train_ids), ("validation", data.val_ids)):
        idx = torch.where(torch.isin(data.ids, ids) & ~data.stop)[0]
        errors = []
        for part in idx.split(512):
            acts, _ = model.act(
                data.images[vis][part],
                data.texts[lang][data.commands[data.ids[part]]],
                data.prev[part],
            )
            errors.append((acts - data.actions[part]).abs())
        error = torch.cat(errors)
        result[split] = {
            "actions": len(idx),
            "normalized_mae": error.mean().item(),
            "mae_m_m_rad": (error.mean(0) * data.std).tolist(),
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "root", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--policies", nargs="+", required=True)
    args = parser.parse_args()
    paths = [args.output / name / "best.pt" for name in args.policies]
    variants = {load_dict(path)["variant"] for path in paths}
    data = FullData(args.root, args.source, "simulation", variants)
    for path in paths:
        report = action_errors(data, load_dict(path))
        report["sha256"] = digest(path)
        write_json(path.parent / "generalization.json", report)
        print(path.parent.name, report, flush=True)
