"""Install the exact upstream modules used by Aer-JEPA, or verify them offline."""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import tempfile
from pathlib import Path
from urllib.request import urlopen

_OSJ = "vanwayplus/open_solved_jepa"
_LICENSE = "1d0dde41ece0f9620937f1a81a67e295ace0eae180c009d862006e8f3b288458"
# The training environment contains source snapshots, which need no .git metadata.
SOURCES = {
    "centered_osj": (
        _OSJ,
        "83d3af6bd679f65f5573591074dbd1e550533523",
        {
            "LICENSE": _LICENSE,
            "src/models.py": "47cfa46dd04e706a78454173e7d590fe2262fe29dc5a23f707e87441b96a97be",
        },
    ),
    "open_solved_jepa": (
        _OSJ,
        "fe5a80305fbfded21a6a9d4c81e4aad59253b38d",
        {
            "LICENSE": _LICENSE,
            "src/cka_losses.py": "80a694482d4e26804597579f030f698fa2bde1a438b1adc6d04d5c04089bb685",
        },
    ),
    "SADL": (
        "zju3dv/SADL",
        "45dc31a0c7019231932fe28dce28d49037a8cdda",
        {
            "LICENSE": "18050da872ba66b9323605ed190258b991f6ee4e523c1018d654df5276e71ef4",
            "NOTICE.md": "8617213b06e29e4ed6e4d4fd306e2ccf96cd79a931d4c8ed092d2317abefce86",
            "src/model/module.py": (
                "aaae604d9d66159543c1c141dc3e3f95e9dabfb3d81ec3245aa734d66752b436"
            ),
            "src/model/collapse_study/__init__.py": (
                "1e1cd10ebf31b81ba350ff4f0e852574de8fbf7248df25c457575236a50bdbc2"
            ),
            "src/model/collapse_study/regularizers.py": (
                "bd39bc1dc872d71d1698fadffc6fa1409357d6f8e5deec20970ef71f21700a7e"
            ),
            "src/model/collapse_study/sdpa.py": (
                "99052848220d9167ffa07b9ce106c278fb0ce94b31ee027fcd73f7f81f548b94"
            ),
        },
    ),
}
SIGLIP = "google/siglip-base-patch16-224"
REVISION = "7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed"
TEXT_FILES = {
    "model.safetensors": "2c63cb7d1f2e95ba501893cbb8faeb4ea9a3af295498d35097126228659c2af8",
    "config.json": "cd85b3d28829722820bcb89a2cfbb4160e55fd359249a3044da724166a8d9688",
    "spiece.model": "1e5036bed065526c3c212dfbe288752391797c4bb1a284aa18c9a0b23fcaf8ec",
    "special_tokens_map.json": "2b6a1ff67a27e0df9ac0c7d93250fc0d87431c7b366b3d5669217104f9088a26",
    "tokenizer_config.json": "d6423dae508cc3a129d22ea443841c111832a1a73125b8f25ea8736951698bcb",
}


def _verify(path: Path, expected: str) -> None:
    with path.open("rb") as file:
        actual = hashlib.file_digest(file, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"SHA256 mismatch for {path}, expected {expected}, got {actual}")


def _install(dest: Path, repo: str, revision: str, checksums: dict[str, str], verify: bool) -> None:
    for name, digest in checksums.items():
        output = dest / name
        if output.exists() or verify:
            _verify(output, digest)
            continue
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
            if repo == SIGLIP:
                from huggingface_hub import hf_hub_download

                # Stage the entire cache in the destination filesystem, including partial files.
                path = Path(
                    hf_hub_download(repo, name, revision=revision, cache_dir=tmp, token=False)
                ).resolve()
            else:
                url = f"https://raw.githubusercontent.com/{repo}/{revision}/{name}"
                path = Path(tmp) / "source"
                with urlopen(url, timeout=60) as source, path.open("wb") as file:
                    shutil.copyfileobj(source, file)
            _verify(path, digest)
            # Atomic installation, without replacing a file from another process.
            try:
                os.link(path, output)
            except FileExistsError:
                _verify(output, digest)
    print(f"Verified {repo}@{revision} ({len(checksums)} files) in {dest}", flush=True)


def _smoke(refs: Path, model_dir: Path | None, device: str) -> None:
    sys.path[:0] = [str(refs), str(refs / "open_solved_jepa/src"), str(refs / "SADL/src/model")]
    import torch

    from aer.model import Model
    from aer.render import render
    from aer.task import sample

    for module, file in (
        ("centered_osj.src.models", "centered_osj/src/models.py"),
        ("cka_losses", "open_solved_jepa/src/cka_losses.py"),
        ("module", "SADL/src/model/module.py"),
        ("collapse_study.regularizers", "SADL/src/model/collapse_study/regularizers.py"),
        ("collapse_study.sdpa", "SADL/src/model/collapse_study/sdpa.py"),
    ):
        if not (refs / file).samefile(sys.modules[module].__file__):
            raise ImportError(f"{module} did not come from {refs / file}")
    if device == "cuda" and (
        not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False)
    ):
        raise RuntimeError("The training check requires a visible GPU with native BF16 support")
    torch.manual_seed(231)
    if model_dir is not None:
        from aer.language import encode

        text = encode(["fly to the red door", "fly to the blue door"], model_dir, "cpu")
    else:
        text = torch.randn(2, 768)
    net = Model("tiny", "fork").deploy().to(device)
    scene, state, _, _ = sample(2, "train", layout="mixed")
    with torch.inference_mode():
        rgb = render(torch.from_numpy(scene).to(device), torch.from_numpy(state).to(device))
        obs = torch.zeros(2, 1, 14, device=device)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            controls, stop, _ = net(rgb[:, None], obs, text.to(device))
    if controls.shape != (2, 1, 4) or stop.shape != (2, 1):
        raise RuntimeError("Unexpected deployment shapes")
    if not all(torch.isfinite(t).all() for t in (text, controls, stop)):
        raise RuntimeError("Non-finite output")
    print(f"{device} smoke test passed for two RGB frames, four controls and a stop logit each")


def main() -> None:
    """Materialize only required files, or audit an existing data directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/nav"), help="Absolute data root")
    parser.add_argument("--verify", action="store_true", help="Read existing files only")
    parser.add_argument("--siglip", action="store_true", help="Include SigLIP for text encoding")
    parser.add_argument("--smoke", action="store_true", help="Check rendering and inference")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="Smoke device")
    args = parser.parse_args()
    if not args.root.is_absolute():
        parser.error("--root must be absolute")
    refs = args.root / "refs"
    cache = args.root / "cache"
    os.environ["HF_HOME"] = str(cache / "hf")
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["TORCH_HOME"] = str(cache / "torch")
    os.environ["XDG_CACHE_HOME"] = str(cache)
    if args.verify:
        os.environ["HF_HUB_OFFLINE"] = "1"
    for name, (repo, revision, files) in SOURCES.items():
        _install(refs / name, repo, revision, files, args.verify)
    model_dir = args.root / "models" / SIGLIP.split("/")[-1]
    if args.siglip:
        _install(model_dir, SIGLIP, REVISION, TEXT_FILES, args.verify)
    if args.smoke:
        _smoke(refs, model_dir if args.siglip else None, args.device)


if __name__ == "__main__":
    main()
