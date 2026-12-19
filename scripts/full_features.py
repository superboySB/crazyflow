"""Cache fixed spatial features on every annotated frame; preserve official ordering."""

import argparse
import gzip
import hashlib
import json
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av
import numpy as np
import torch

from scale_nav.data import load_episodes, verify_file
from scale_nav.visual_features import WIDTH, FrozenVision


def get_rows(source, stream):
    if stream == "internet":
        ann = source / "annotations/internet.jsonl.gz"
        verify_file(
            ann, {"sha256": "60b2881e6bc34a803befb765c554cd8963ddcccf14b091f7f6351d19e6fa3560"}
        )
        rows = []
        with gzip.open(ann) as handle:
            for row in map(json.loads, handle):
                rows.append(
                    {
                        "key": row["segment_id"],
                        "clip": row["clip"],
                        "group": row["source_video"],
                        "split": row["split"],
                        "instruction": row["instructions"]["goto"],
                        "first": row["t0"],
                        "frames": row["t_end"] - row["t0"],
                    }
                )
        rows.sort(key=lambda x: (x["clip"], x["first"], x["key"]))
    else:
        rows = [
            {
                "key": ep.episode_id,
                "clip": ep.episode_id,
                "group": ep.scene_id,
                "split": ep.split,
                "instruction": ep.instruction,
                "first": 0,
                "frames": len(ep.actions) + 1,
            }
            for ep in load_episodes(source)
        ]
    assert len({x["key"] for x in rows}) == len(rows)
    assert len(rows) == (18249 if stream == "internet" else 2600)
    assert not {x["group"] for x in rows if x["split"] == "train"} & {
        x["group"] for x in rows if x["split"] == "val"
    }
    n = 0
    for r in rows:
        r["start"] = n
        n += r["frames"]
    return rows


def decode(arg):
    path, rows = arg
    with av.open(str(path)) as f:
        video = f.streams.video[0]
        video.thread_count = 1
        if video.average_rate != 4 or (video.width, video.height) != (512, 288):
            raise ValueError(f"format mismatch {path}")
        rgb = np.stack([v.to_ndarray(format="rgb24") for v in f.decode(video=0)])
    seq = []
    for r in rows:
        x = rgb[r["first"] : r["first"] + r["frames"]]
        if len(x) != r["frames"]:
            raise ValueError(f"bad segment {path}")
        seq.append(x)
    return seq


def batches(samples, workers, batch_size):
    with ThreadPoolExecutor(workers) as pool:
        q = deque()
        todo = iter(samples)
        for sample in todo:
            q.append(pool.submit(decode, sample))
            if len(q) >= workers * 2:
                break
        remaining = 0
        batch = np.empty((batch_size, 288, 512, 3), dtype=np.uint8)
        while q:
            item = next(todo, None)
            if item:
                q.append(pool.submit(decode, item))
            for x in q.popleft().result():
                while len(x) > 0:
                    k = min(len(x), batch_size - remaining)
                    batch[remaining : remaining + k] = x[:k]
                    remaining += k
                    x = x[k:]
                    if remaining == batch_size:
                        yield torch.from_numpy(batch).permute(0, 3, 1, 2)
                        batch = np.empty_like(batch)
                        remaining = 0
        if remaining:
            yield torch.from_numpy(batch[:remaining]).permute(0, 3, 1, 2)


def shard_records(rows, stream):
    group_size = 128 if stream == "internet" else 12
    return [rows[i : i + group_size] for i in range(0, len(rows), group_size)]


@torch.inference_mode()
def main(args):
    rows = get_rows(args.source, args.stream)
    blocks = shard_records(rows, args.stream)
    mirror = getattr(args, "mirror", False)
    dest = args.root / "full" / ("mirror" if mirror else "features") / args.stream
    dest.mkdir(parents=True, exist_ok=True)
    metadata = {"rows": rows, "blocks": [len(b) for b in blocks], "format": "spatial4x4-v1"}
    if mirror:
        metadata["transform"] = "horizontal_flip"
    raw = json.dumps(metadata, ensure_ascii=True).encode()
    fingerprint = hashlib.sha256(raw).hexdigest()
    target = dest / "manifest.json"
    if target.exists() and target.read_bytes() != raw:
        raise ValueError("Existing index mismatch")
    tmp = dest / f"index-{args.shard}.partial"
    tmp.write_bytes(raw)
    tmp.replace(target)
    nets = {k: FrozenVision(k, args.models).cuda() for k in args.kinds}
    print({k: sum(t.numel() for t in net.parameters()) for k, net in nets.items()}, flush=True)
    start = time.monotonic()
    total = 0
    pending = set(range(args.shard, len(blocks), args.shards))
    while pending:
        progressed = False
        for index in sorted(pending):
            chunk = blocks[index]
            path = dest / f"batch-{index:04d}.pt"
            if path.is_file():
                pending.remove(index)
                continue
            if args.stream == "simulation" and any(
                not (args.root / "full/rendered" / (r["group"] + ".json")).exists() for r in chunk
            ):
                continue
            paths = {}
            for row in chunk:
                key = row["clip"]
                file = (
                    args.root / "internet/full/videos" / (key + ".mp4")
                    if args.stream == "internet"
                    else args.root / "full/simulation" / key / "video.mp4"
                )
                paths.setdefault(file, []).append(row)
            part = {kind: [] for kind in nets}
            for batch in batches(paths.items(), args.workers, args.batch):
                x = batch.cuda()
                if mirror:
                    x = x.flip(-1)
                for k, net in nets.items():
                    part[k].append(net(x).cpu())
            n = sum(r["frames"] for r in chunk)
            for k, v in part.items():
                t = torch.cat(v)
                if t.shape != (n, 17, WIDTH[k]) or not torch.isfinite(t).all():
                    raise ValueError(f"Bad features: {index}/{k}")
                part[k] = t
            part.update(fingerprint=fingerprint, first=chunk[0]["start"], frames=n)
            tmp = path.with_suffix(".part")
            torch.save(part, tmp)
            tmp.replace(path)
            pending.remove(index)
            progressed = True
            total += n
            print(
                args.stream,
                index,
                len(pending),
                "remaining",
                total,
                "frames",
                round(total / (time.monotonic() - start), 1),
                "frames/s",
                flush=True,
            )
        if pending and not progressed:
            if not args.follow:
                raise RuntimeError(f"{len(pending)} unrendered groups")
            time.sleep(10)
    print("done", args.stream, args.shard, total, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True, type=Path)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--stream", choices=["internet", "simulation"], required=True)
    p.add_argument("--batch", type=int, default=96)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument(
        "--mirror",
        action="store_true",
        help="Store independently encoded horizontal flips in full/mirror",
    )
    p.add_argument("--follow", action="store_true")
    p.set_defaults(kinds=list(WIDTH))
    main(p.parse_args())
