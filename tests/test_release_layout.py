"""Deployment weights and launcher paths remain usable from a fresh checkout."""

import hashlib
import json
import subprocess
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def test_selected_appo_pair_and_both_frozen_baselines_are_shipped():
    expected = {
        "appo/policy.npz",
        "appo/policy.pt",
        "crazyflow/policy.npz",
        "crazyflow/policy.pt",
        "baseline/model_36825.pt",
    }
    model_root = ROOT / "assets/trained_policies"
    deployed = {
        str(path.relative_to(model_root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in model_root.rglob("*")
        if path.suffix in {".npz", ".pt", ".pth", ".msgpack", ".ckpt", ".onnx"}
    }
    assert set(deployed) == expected
    assert deployed["baseline/model_36825.pt"] == (
        "7c3ecc53bf468989789b1deee0c3efd6856438604aa5b0f19e35693527d15cc3"
    )
    assert deployed["crazyflow/policy.npz"] == (
        "aa22c24446581c9c65ce025b0337b5faa0e01d29345bfd289b3bcb12d941a5bc"
    )
    assert deployed["crazyflow/policy.pt"] == (
        "08427d6300d1cdec733c9050c7ebb1021ef59df0dee1c20f42fcbc47b46813d2"
    )
    assert deployed["appo/policy.pt"] not in {
        deployed["crazyflow/policy.pt"],
        deployed["baseline/model_36825.pt"],
    }
    for directory in ("appo", "crazyflow"):
        checkpoint = torch.load(
            model_root / directory / "policy.pt", map_location="cpu", weights_only=True
        )
        metadata = checkpoint["crazyflow_metadata"]
        assert metadata["source_npz_sha256"] == deployed[f"{directory}/policy.npz"], (
            f"{directory} NPZ/PT must come from the same export; replace both files together."
        )
        assert not metadata["actor_only"]
        assert "privileged_obs_norm_state_dict" in checkpoint
        if directory == "appo":
            assert metadata["algorithm"] == "APPO"
    for directory in ("appo", "crazyflow", "baseline"):
        source = json.loads((model_root / directory / "source.json").read_text())
        expected_models = (
            {"model_36825.pt"} if directory == "baseline" else {"policy.npz", "policy.pt"}
        )
        assert expected_models <= source["files"].keys()
        for name, record in source["files"].items():
            path = (model_root / directory / name).resolve()
            path.relative_to(model_root / directory)
            assert path.stat().st_size == record["bytes"]
            assert hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"]
    assert [path.name for path in (model_root / "crazyflow/tensorboard").iterdir()] == [
        "events.out.tfevents.v1-12750"
    ]
    appo = model_root / "appo"
    events = sorted((appo / "tensorboard").glob("events.out.tfevents.*"))
    assert events, "The selected APPO bundle must include its actual training events"
    assert all(path.is_file() and path.stat().st_size for path in events)
    assert json.loads((appo / "tensorboard/axis.json").read_text())["step_unit"] == (
        "environment_steps"
    )
    appo_source = json.loads((appo / "source.json").read_text())
    assert {"tensorboard/axis.json", *(str(path.relative_to(appo)) for path in events)} <= (
        appo_source["files"].keys()
    )
    official_events = list((model_root / "baseline/tensorboard").glob("events.out.tfevents.*"))
    assert len(official_events) == 1
    assert hashlib.sha256(official_events[0].read_bytes()).hexdigest() == (
        "2f7a310383d85593b93c5aae13390289f6f31e9de23088446b79a93e91ebf6d5"
    )
    assert not (model_root / "baseline/tensorboard/axis.json").exists(), (
        "Original official events mix iteration and /time axes; do not relabel their raw Steps."
    )


def test_bundled_policy_launch_does_not_create_another_model(tmp_path: Path):
    shell = """
source "$1/scripts/common.sh"
CF_OUTPUTS=$2
cf_default_checkpoint
cf_checkpoint_to_container assets/trained_policies/crazyflow/policy.npz
"""
    result = subprocess.run(
        ["bash", "-c", shell, "check-release", str(ROOT), str(tmp_path)],
        check=True,
        text=True,
        capture_output=True,
    )
    assert result.stdout.splitlines() == [
        "/opt/crazyflow/assets/trained_policies/appo/policy.npz",
        "/opt/crazyflow/assets/trained_policies/crazyflow/policy.npz",
    ]
    assert list(tmp_path.iterdir()) == []


def test_vendored_evaluation_files_match_the_packaged_manifest():
    provenance = json.loads((ROOT / "sim2sim/provenance.json").read_text())
    assert provenance["files"]
    for record in provenance["files"]:
        path = (ROOT / record["destination"]).resolve()
        path.relative_to(ROOT)
        assert path.is_file(), record["destination"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"]
        assert path.stat().st_size == record["bytes"]
