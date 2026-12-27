"""Exercise the header generator without requiring a compiler in the JAX image."""

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pytest

from raptor.export import export, header, load_parameters
from raptor.official.weights import TENSOR_SHA256, WEIGHTS, tensor_digest


def test_export_is_deterministic_and_round_trips_float32(tmp_path):
    arrays = load_parameters(WEIGHTS)
    result = export(WEIGHTS, tmp_path / "dir/policy.hpp").read_text()
    assert result == header(arrays)
    assert TENSOR_SHA256 in result
    assert "namespace cf_policy" in result
    assert "inline void reset(float *hidden)" in result
    assert "inline void step(const float *observation, float *hidden, float *raw_action)" in result
    arrays["initial_hidden"][:] = np.linspace(-0.28, 0.23, 16, dtype=np.float32)
    arrays["gru_bias_hh"] += np.float32(0.0152)
    trained = tmp_path / "variant.npz"
    np.savez(trained, **arrays)
    variant = export(trained, tmp_path / "trained.hpp").read_text()
    assert tensor_digest(arrays) in variant and result != variant
    blocks = re.findall(r"static constexpr float (\w+)\[\d+\] = \{([^}]+)\}", variant)
    assert len(blocks) == 9
    for name, block in blocks:
        values = np.array([v.strip()[:-1] for v in block.split(",") if v.strip()], np.float32)
        assert arrays[name].ravel().tobytes() == values.tobytes()


@pytest.mark.parametrize("case", ["missing", "extra", "dtype", "shape", "inf"])
def test_unsafe_export_rejected(tmp_path, case):
    values = load_parameters(WEIGHTS)
    if case == "missing":
        del values["initial_hidden"]
    elif case == "extra":
        values["epoch"] = 9
    elif case == "dtype":
        values["output_bias"] = values["output_bias"].astype(np.float64)
    elif case == "shape":
        values["input_weight"] = values["input_weight"].T
    else:
        values["output_weight"][0, 0] = np.inf
    path = tmp_path / "bad.npz"
    np.savez(path, **values)
    with pytest.raises(ValueError):
        export(path, tmp_path / "bad.hpp")
    assert not (tmp_path / "bad.hpp").exists()


@pytest.mark.parametrize(
    ("model", "name"), [(WEIGHTS, "cpp.json"), (Path("release/selected.npz"), "trained-cpp.json")]
)
def test_recorded_cpp_checker_results(model, name):
    report = json.loads((Path(WEIGHTS).parent / name).read_text())
    params = load_parameters(model)
    assert report["tensor_sha256"] == tensor_digest(params)
    assert report["header_sha256"] == hashlib.sha256(header(params).encode("ascii")).hexdigest()
    assert report["steps"] == 500 and report["sequences"] == 4
    assert report["action"]["count"] == 8000 and report["hidden"]["count"] == 32000
    for key in ("action", "hidden"):
        assert 0 <= report[key]["mean"] <= report[key]["maximum"] < 1e-5
