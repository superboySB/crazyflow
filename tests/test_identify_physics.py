"""Offline verification of measurement fits and the native Crazyflow table contract."""

import json
import tomllib
from pathlib import Path

import numpy as np
import pytest

from crazyflow import identify_physics as sysid
from crazyflow.dynamics import load_fn_params
from crazyflow.dynamics.first_principles import dynamics


def test_init_is_idempotent_and_does_not_confirm_measurements(tmp_path: Path) -> None:
    sysid.main(["init", "--directory", str(tmp_path)])
    raw = tmp_path / "flight_train.csv"
    raw.write_text("existing measurements\n")
    sysid.main(["init", "--directory", str(tmp_path)])
    assert raw.read_text() == "existing measurements\n"
    with pytest.raises(ValueError, match="confirmed_measurements"):
        sysid.calibrate(tmp_path, "flight")
    with pytest.raises(SystemExit):
        sysid.main(["flight", "--directory", str(tmp_path)])


def test_pipeline_reloads_physical_fit_in_crazyflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sysid.main(["check", "--directory", str(tmp_path)])
    (directory,) = tmp_path.glob("check-*")
    report = json.loads((directory / "physical.json").read_text())
    assert report["synthetic"] and not report["controller_tuned"]
    assert report["provenance"]["mixing_matrix"] == "SYNTHETIC inherited"
    assert report["provenance"]["rotor_dyn_coef"] == "SYNTHETIC fit from rotor_train.csv"
    diag = report["diagnostics"]
    assert diag["flight"]["validation_torque_rmse_nm"] < 1e-12
    assert diag["flight"]["validation_thrust_rmse_n"] < 1e-12
    assert diag["rotor"]["validation_one_step_rmse_rpm"] < 1e-7
    assert max(diag["drag"]["validation_force_rmse_n_xyz"]) < 1e-12
    assert "SYNTHETIC" in (directory / "physical.toml").read_text()
    with pytest.raises(ValueError, match="Synthetic"):
        sysid.calibrate(directory, "flight")
    monkeypatch.setenv("CRAZYFLOW_PARAMS", str(directory / "physical.toml"))
    values = load_fn_params(dynamics, "cf21B_500")
    np.testing.assert_allclose(values["J_inv"] @ values["J"], np.eye(3))
    np.testing.assert_allclose(values["rpm2thrust"], sysid.nominal()["rpm2thrust"], atol=1e-12)


@pytest.fixture
def measured(tmp_path: Path) -> Path:
    sysid.templates(tmp_path)
    profile = tmp_path / "measurements.toml"
    profile.write_text(profile.read_text().replace("= false", "= true").replace("0.0434", "0.046"))
    for phase, split in enumerate(("train", "valid")):
        rpm = np.linspace(8000.0 + phase, 20000.0, 120)
        force = -2e-7 * rpm + 4.8e-10 * rpm**2
        np.savetxt(
            tmp_path / f"static_{split}.csv",
            np.column_stack((np.ones_like(rpm), rpm, force)),
            delimiter=",",
            header="motor,rpm,thrust_n",
            comments="",
        )
    return tmp_path


def test_static_fit_uses_measurements_and_holds_out_validation(
    measured: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    valid = measured / "static_valid.csv"
    samples = np.loadtxt(valid, skiprows=1, delimiter=",")
    samples[:, 2] += 0.001
    np.savetxt(valid, samples, delimiter=",", header="motor,rpm,thrust_n", comments="")
    path = sysid.calibrate(measured, "static")
    params = tomllib.loads(path.read_text())[sysid.MODEL]
    assert params["mass"] == 0.046
    np.testing.assert_allclose(params["rpm2thrust"], [0, -2e-7, 4.8e-10], atol=1e-13)
    assert params["rpm2torque"] == sysid.nominal()["rpm2torque"]
    report = json.loads(path.with_suffix(".json").read_text())
    assert not report["synthetic"]
    assert report["diagnostics"]["static"]["validation_thrust_rmse_n"] == pytest.approx(0.001)
    assert not (measured / "physical.toml").exists()
    monkeypatch.setenv("CRAZYFLOW_PARAMS", str(path))
    values = load_fn_params(dynamics, "cf21B_500")
    assert values["mass"] == 0.046


def test_duplicate_recording_rejected(measured: Path) -> None:
    (measured / "static_valid.csv").write_bytes((measured / "static_train.csv").read_bytes())
    with pytest.raises(ValueError, match="separate recording"):
        sysid.calibrate(measured, "static")


@pytest.mark.parametrize(("rpm", "message"), [(65535, "mechanical RPM"), (14000, "rank deficient")])
def test_bad_or_unexcited_rpm_rejected(measured: Path, rpm: int, message: str) -> None:
    (measured / "static_train.csv").write_text("motor,rpm,thrust_n\n" + f"1,{rpm},0.1\n" * 15)
    with pytest.raises(ValueError, match=message):
        sysid.calibrate(measured, "static")


def test_invalid_airframe_does_not_replace_existing_fit(measured: Path) -> None:
    path = sysid.calibrate(measured, "static")
    previous = path.read_bytes()
    source = measured / "measurements.toml"
    source.write_text(source.read_text().replace("0.046", "-1"))
    with pytest.raises(ValueError, match="positive mass"):
        sysid.calibrate(measured, "static")
    assert previous == path.read_bytes()


def test_bifilar_inertia_and_fixture_correction(capsys: pytest.CaptureFixture) -> None:
    args = [
        "inertia",
        "--suspended-mass",
        "0.0434",
        "--spacing",
        "0.08",
        "--length",
        "0.4",
        "--period",
        "1.0",
    ]
    sysid.main(args)
    inertia = json.loads(capsys.readouterr().out)["suspended_axis_inertia_kg_m2"]
    assert inertia == pytest.approx(4.314e-5, rel=1e-3)
    sysid.main([*args, "--fixture-inertia", "0.00001", "--offset", "0.01", "--drone-mass", "0.03"])
    corrected = json.loads(capsys.readouterr().out)["suspended_axis_inertia_kg_m2"]
    assert corrected == pytest.approx(inertia - 1.3e-5)


def test_unreachable_minimum_thrust_rejected(measured: Path) -> None:
    rpm = np.linspace(7300, 21500, 80)
    force = 0.03 + 2.2e-10 * rpm**2
    np.savetxt(
        measured / "static_train.csv",
        np.column_stack((np.ones_like(rpm), rpm, force)),
        delimiter=",",
        header="motor,rpm,thrust_n",
        comments="",
    )
    with pytest.raises(ValueError, match="RPM inverse"):
        sysid.calibrate(measured, "static")


def test_motor_response_uses_local_clock_and_reports_validation_error(tmp_path: Path) -> None:
    expected = np.array([12.0, 0.00013, 5.9, 0.00028])
    for split, perturb in (("train", 0.0), ("valid", 1.0)):
        t = np.arange(0, 2, 0.002)
        segments = []
        for motor in (1, 2):
            target = np.where(np.sin(t * 11 + motor) > 0, 19200 + 1200 * t, 11000 + 1300 * t)
            actual = np.empty_like(t)
            actual[0] = 14000.0
            for i, step in enumerate(np.diff(t)):
                a, b = expected[:2] if target[i] > actual[i] else expected[2:]
                actual[i + 1] = actual[i] + step * (a + b * (target[i] + actual[i])) * (
                    target[i] - actual[i]
                )
            segments.append(np.column_stack((t, motor * np.ones_like(t), target, actual + perturb)))
        np.savetxt(
            tmp_path / f"rotor_{split}.csv",
            np.vstack(segments),
            delimiter=",",
            header="time,motor,target_rpm,actual_rpm",
            comments="",
        )
    result, diagnostics = sysid._rotors(tmp_path)
    np.testing.assert_allclose(result["rotor_dyn_coef"], expected, rtol=1e-9)
    assert 0.005 < diagnostics["validation_one_step_rmse_rpm"] < 0.1
