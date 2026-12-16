"""Fetch pinned InteriorGS inputs using a read-only token file mounted by Docker."""

import argparse
import concurrent.futures
import hashlib
import json
import re
import threading
import time
from pathlib import Path

import requests

from scale_nav.data import load_benchmark, load_episodes, verify_file

LOCAL = threading.local()


def files(source):
    benchmark = load_benchmark(source)
    upstream = benchmark["upstream"]["labels"]
    public = set(benchmark["upstream"]["scenes"]["paths"])
    scenes = sorted({e.scene_id for e in load_episodes(source)})
    assert len(scenes) == 650 and set(scenes).isdisjoint(benchmark["assets"])
    items = [(s, "3dgs_compressed.ply") for s in scenes]
    items.extend((s, "labels.json") for s in benchmark["assets"])
    items.extend((s, "3dgs_compressed.ply") for s in benchmark["assets"] if s not in public)
    return upstream, items, benchmark["assets"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--key", type=Path, default=Path("/run/secrets/hf"))
    p.add_argument("--jobs", type=int, default=20)
    p.add_argument("--index", type=Path)
    args = p.parse_args()
    access = re.findall(r"hf_[a-zA-Z0-9]+", args.key.read_text())
    if len(access) != 1:
        raise ValueError("Expected one HF token")
    headers = {"Authorization": "Bearer " + access[0], "Accept-Encoding": "identity"}
    source, items, assets = files(args.source)
    ref = f"{source['repo_id']}/revision/{source['revision']}"
    if args.index:
        entries = json.loads(args.index.read_text())
    else:
        r = requests.get(
            "https://huggingface.co/api/datasets/" + ref + "?blobs=true",
            headers=headers,
            timeout=60,
        )
        if not r.ok:
            raise RuntimeError(f"HF listing returned {r.status_code}")
        entries = r.json()["siblings"]
    data = {x["rfilename"]: x for x in entries}
    start = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=True)
    records = []
    for scene, name in items:
        key = scene + "/" + name
        info = data[key]
        expected = (
            assets[scene][name]
            if name == "labels.json"
            else {"bytes": info["size"], "sha256": info["lfs"]["sha256"]}
        )
        rel = f"labels/{scene}.json" if name == "labels.json" else f"raw/{key}"
        records.append(dict(key=key, dest=rel, **expected))
    total = sum(x["bytes"] for x in records)
    (args.output / "inputs.json").write_text(json.dumps(records, indent=2) + "\n")
    print(len(records), total, "bytes", flush=True)

    def transfer(item):
        dest = args.output / item["dest"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            verify_file(dest, item)
            return item
        if not hasattr(LOCAL, "session"):
            LOCAL.session = requests.Session()
        url = (
            "https://huggingface.co/datasets/"
            + ref.replace("/revision/", "/resolve/")
            + "/"
            + item["key"]
        )
        tmp = dest.with_suffix(".part")
        error = None
        for retry in range(12):
            try:
                offset = tmp.stat().st_size if tmp.exists() else 0
                if offset < item["bytes"]:
                    h = {**headers}
                    if offset:
                        h["Range"] = f"bytes={offset}-"
                    with LOCAL.session.get(url, headers=h, stream=True, timeout=(20, 90)) as r:
                        if r.status_code not in (200, 206):
                            if r.status_code == 429:
                                time.sleep(30)
                            raise ValueError(f"HTTP {r.status_code}")
                        if r.status_code == 206 and not r.headers.get(
                            "Content-Range", ""
                        ).startswith(f"bytes {offset}-"):
                            raise ValueError("Unexpected range")
                        with tmp.open("ab" if r.status_code == 206 else "wb") as f:
                            for chunk in r.iter_content(512 * 1024):
                                f.write(chunk)
                if tmp.stat().st_size >= item["bytes"]:
                    if (
                        tmp.stat().st_size != item["bytes"]
                        or hashlib.sha256(tmp.read_bytes()).hexdigest() != item["sha256"]
                    ):
                        tmp.unlink()
                        raise ValueError("digest mismatch")
                    tmp.replace(dest)
                    return item
            except (requests.RequestException, ValueError, OSError) as exc:
                error = str(exc) if type(exc) is ValueError else type(exc).__name__
                print("RETRY", item["key"], retry, error, flush=True)
                time.sleep(min(2**retry, 60))
        raise RuntimeError(f"Failed {item['key']} ({error})")

    done = 0
    failed = []
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        for idx, future in enumerate(
            concurrent.futures.as_completed([pool.submit(transfer, x) for x in records]), 1
        ):
            try:
                rec = future.result()
            except (RuntimeError, OSError, ValueError) as e:
                failed.append(str(e) if type(e) is RuntimeError else type(e).__name__)
                continue
            done += rec["bytes"]
            elapsed = time.monotonic() - start
            print(
                idx,
                rec["dest"],
                int(elapsed),
                round(done / 1e6, 1),
                round(done / 1e6 / max(1, elapsed), 1),
                "MB/s",
                flush=True,
            )
    if failed:
        raise RuntimeError(failed)
    assert done == total
    print("Complete", len(records), done)


if __name__ == "__main__":
    main()
