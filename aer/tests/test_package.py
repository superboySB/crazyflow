"""Release integrity and event round-trip checks using temporary training records."""

import json
from pathlib import Path

import pytest

from aer.curves import export_run
from aer.package import STAGES, sha, verify


def test_archive_mixup(tmp_path: Path) -> None:
    """Catch a substituted model even when the new file has a valid checkpoint name."""
    weights = {"jepa": [], "bc": []}
    chains = {}
    for tag in weights:
        for seed in range(3):
            key = f"{tag}-s{seed}"
            file = tmp_path / (key + ".pt")
            file.write_text(key)
            weights[tag].append(sha(file))
            chains[key] = [{"sha256": sha(file)}]
    text, audit = tmp_path / "prompts.pt", tmp_path / "audit.json"
    text.write_text("prompts")
    audit.write_text("{}")
    manifest = dict(weights=weights, chains=chains, prompts=sha(text), audit=sha(audit))
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    assert verify(tmp_path) == manifest
    (tmp_path / "bc-s2.pt").write_text("jepa-s2")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        verify(tmp_path)


@pytest.mark.parametrize("tag", ["bc", "jepa"])
def test_export_stages(tmp_path: Path, tag: str) -> None:
    """Selection, metrics and event steps must agree for both network variants."""
    chain = []
    for stage, steps, _ in STAGES:
        folder = tmp_path / stage
        folder.mkdir()
        path = folder / "model.pt"
        path.write_text(stage)
        rows = [
            dict(step=t, score=1 / t, loss=[0.1] * (4 if tag == "bc" else 8), validation=[0.2] * 5)
            for t in [1, 50, *range(1000, steps + 1, 1000)]
        ]
        (folder / "metrics.jsonl").write_text("\n".join(map(json.dumps, rows)))
        chain.append(dict(step=steps, checkpoint=str(path.relative_to(tmp_path)), sha256=sha(path)))
    export_run(tmp_path, tmp_path / tag, f"{tag}-s0", chain)
    assert (tmp_path / tag / "events.out.tfevents.aer").stat().st_size > 0
    path.write_text("different")
    with pytest.raises(ValueError, match="Changed checkpoint"):
        export_run(tmp_path, tmp_path / "bad", f"{tag}-s0", chain)
