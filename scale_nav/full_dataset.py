"""Read validated feature batches into device memory with split-isolated statistics."""

import hashlib
import json
from pathlib import Path
from time import sleep

import numpy as np
import torch

from scale_nav.data import load_benchmark, load_episodes
from scale_nav.full_student import fit_text, transform_text
from scale_nav.short_vln import windows
from scale_nav.visual_features import VARIANTS, WIDTH


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def partitions(rows):
    train = [i for i, r in enumerate(rows) if r["split"] == "train"]
    val = [i for i, r in enumerate(rows) if r["split"] == "val"]
    if not train or not val or len(train) + len(val) != len(rows):
        raise ValueError("Missing or invalid split")
    if {rows[i]["group"] for i in train} & {rows[i]["group"] for i in val}:
        raise ValueError("Shared scenes or source videos")
    return train, val


def epoch_batches(n, batch, generator, device):
    """Use every example. Wrap only the final batch to preserve a fixed SADL batch shape."""
    if n < batch:
        raise ValueError("Batch too large")
    order = torch.randperm(n, generator=generator, device=device)
    if n % batch:
        order = torch.cat((order, order[: batch - n % batch]))
    return order.split(batch)


def load_dict(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def gather_text(root, stream, kind):
    return load_dict(root / "text" / f"{stream}-{kind}.pt")


def validate_rows(rows, source, stream):
    train, val = partitions(rows)
    if stream == "simulation":
        episodes = load_episodes(source)
        test = {e["scene_id"] for e in load_benchmark(source)["episodes"]}
        if len(test) != 45 or test & {r["group"] for r in rows}:
            raise ValueError("Evaluation scene overlaps demonstrations")
        for ep, r in zip(episodes, rows, strict=True):
            if (ep.episode_id, ep.scene_id, ep.split, ep.instruction, len(ep.positions)) != (
                r["key"],
                r["group"],
                r["split"],
                r["instruction"],
                r["frames"],
            ):
                raise ValueError(f"Mismatched episode {r['key']}")
        assert (len(train), len(val)) == (2460, 140)
    else:
        assert (len(train), len(val)) == (18184, 65)
    return train, val


class FullData:
    def __init__(self, root, source, stream, names, device="cuda", follow=False):
        self.root = root
        self.source = source
        self.stream = stream
        self.device = device
        folder = root / "features" / stream
        self.sha = digest(folder / "manifest.json")
        index = json.loads((folder / "manifest.json").read_text())
        if index["format"] != "spatial4x4-v1":
            raise ValueError("Unknown token format")
        self.rows = rows = index["rows"]
        self.train, self.val = validate_rows(rows, source, stream)
        self.tr = [rows[i] for i in self.train]
        self.va = [rows[i] for i in self.val]
        self.starts = torch.tensor([r["start"] for r in rows], device=device)
        self.lengths = torch.tensor([r["frames"] for r in rows], device=device)
        self.ids = torch.repeat_interleave(torch.arange(len(rows), device=device), self.lengths)
        self.train_ids = torch.tensor(self.train, device=device)
        self.val_ids = torch.tensor(self.val, device=device)
        n = len(self.ids)
        assert n == (312093 if stream == "internet" else 103501)
        assert torch.equal(self.starts, self.lengths.cumsum(0) - self.lengths)
        needed = {VARIANTS[x][0] for x in names}
        self.images = {
            k: torch.empty((n, 17, WIDTH[k]), dtype=torch.float16, device=device)
            for k in sorted(needed)
        }
        pos = 0
        for i, count in enumerate(index["blocks"]):
            path = folder / f"batch-{i:04d}.pt"
            if follow and not path.exists():
                print("Waiting for feature block", stream, i, flush=True)
                while not path.exists():
                    sleep(5)
            blob = torch.load(path, map_location="cpu", weights_only=True)
            a = rows[pos]["start"]
            b = a + sum(x["frames"] for x in rows[pos : pos + count])
            if blob["first"] != a or blob["frames"] != b - a or blob["fingerprint"] != self.sha:
                raise ValueError(f"Feature alignment error {i}")
            for k in self.images:
                self.images[k][a:b].copy_(blob[k])
            pos += count
            del blob
            if i % 40 == 0:
                print("Loaded", stream, i + 1, "/", len(index["blocks"]), flush=True)
        if pos != len(rows) or b != n:
            raise ValueError("Incomplete frame data")
        if stream == "simulation":
            if follow:
                while not (root / "pack" / "checksums.json").exists():
                    sleep(4)
            self.load_actions(root, source)
        self.texts = {}
        self.fits = {}
        self.keys = sorted({r["instruction"] for r in rows})
        mapping = {x: i for i, x in enumerate(self.keys)}
        self.commands = torch.tensor([mapping[r["instruction"]] for r in rows], device=device)
        print("Verified", stream, len(self.tr), len(self.va), n, flush=True)

    def load_actions(self, root, source):
        pack = root / "pack"
        hashes = json.loads((pack / "checksums.json").read_text())
        if "labels.npz" in hashes and hashes["labels.npz"] != digest(pack / "labels.npz"):
            raise ValueError("Stale actions")
        with np.load(pack / "labels.npz") as labels:
            prev, action, stop = [labels[k] for k in ("prev", "action", "stop")]
        train = []
        for ep, r in zip(load_episodes(source), self.rows, strict=True):
            a, b = r["start"], r["start"] + r["frames"]
            np.testing.assert_array_equal(action[a : b - 1], ep.actions)
            np.testing.assert_array_equal(prev[a + 1 : b], ep.actions)
            if prev[a].any() or not stop[b - 1] or stop[a : b - 1].any():
                raise ValueError("Episode boundary failure")
            if r["split"] == "train":
                train.append(ep.actions)
        selected = np.concatenate(train).astype(np.float64)
        self.mean = torch.tensor(selected.mean(0), dtype=torch.float32, device=self.device)
        self.std = torch.tensor(selected.std(0), dtype=torch.float32, device=self.device)
        self.actions = (
            torch.as_tensor(action, dtype=torch.float32, device=self.device) - self.mean
        ) / self.std
        self.prev = (
            torch.as_tensor(prev, dtype=torch.float32, device=self.device) - self.mean
        ) / self.std
        self.stop = torch.as_tensor(stop, device=self.device, dtype=torch.bool)
        self.windows = torch.as_tensor(windows(self.tr), device=self.device)
        self.pos_weight = self.windows.numel() / len(self.tr) - 1
        self.eval_idx = torch.where(torch.isin(self.ids, self.val_ids))[0]
        if len(self.windows) != 90507 or len(self.eval_idx) != 5614:
            raise ValueError("Unexpected simulation split")

    def bind_text(self, kind, fit=None):
        if kind in self.texts:
            return self.texts[kind]
        cache = gather_text(self.root, self.stream, kind)
        if fit is None:
            if self.stream != "internet":
                raise ValueError("Restore train-only projection with pretrained model")
            train_keys = {r["instruction"] for r in self.tr}
            sim = {e.instruction for e in load_episodes(self.source, split="train")}
            train_keys.update(sim)
            sim_cache = gather_text(self.root, "simulation", kind)
            both = cache | sim_cache
            raw = torch.stack([both[s] for s in sorted(train_keys)]).to(self.device)
            fit = fit_text(raw)
        fit = {key: val.to(self.device) for key, val in fit.items()}
        features = torch.stack([cache[k] for k in self.keys]).to(self.device)
        self.texts[kind] = transform_text(features, fit)
        self.fits[kind] = fit
        return self.texts[kind]

    def web(self, name, order, epoch):
        v, l = VARIANTS[name]
        ids = self.train_ids[order]
        starts = self.starts[ids]
        lengths = self.lengths[ids]
        # Cycle inside each quartile so 14 passes cover all annotated frames (max 54).
        cuts = lengths[:, None] * torch.arange(5, device=self.device) // 4
        length = cuts[:, 1:] - cuts[:, :-1]
        frames = starts[:, None] + cuts[:, :-1] + (epoch + ids[:, None]) % length
        commands = self.commands[ids]
        return self.images[v][frames], self.texts[l][commands], commands

    def simulation(self, name, order):
        v, l = VARIANTS[name]
        idx = self.windows[order]
        stop = self.stop[idx]
        return (
            self.images[v][idx],
            self.texts[l][self.commands[self.ids[idx[:, 0]]]],
            self.prev[idx],
            self.actions[idx],
            ~stop,
            stop.float(),
            self.pos_weight,
        )
