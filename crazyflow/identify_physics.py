"""Calibrate Crazyflow's cf21B_500 RPM-domain model from paired recordings.

The flight, rotor and static fits follow the dani-crazyrl measurement equations.
All commands run offline. They never modify the shipped airframe or controller.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import tomllib
from pathlib import Path

import numpy as np
from scipy.optimize import lsq_linear

from crazyflow.paths import resource_path

MODEL = "cf21B_500"
RPM_SCALE = 10_000.0
RPM = ("rpm1", "rpm2", "rpm3", "rpm4")
HEADERS = {
    "flight": (
        "time",
        *RPM,
        "specific_force_z",
        "omega_x",
        "omega_y",
        "omega_z",
        "alpha_x",
        "alpha_y",
        "alpha_z",
    ),
    "rotor": ("time", "motor", "target_rpm", "actual_rpm"),
    "static": ("motor", "rpm", "thrust_n", "torque_nm"),
    "drag": (
        "time",
        *RPM,
        "air_vx",
        "air_vy",
        "air_vz",
        "specific_force_x",
        "specific_force_y",
        "specific_force_z",
    ),
}


def nominal() -> dict:
    """Read shipped coefficients independently of CRAZYFLOW_PARAMS and candidate fits."""
    path = resource_path("config/dynamics/first_principles/params.toml")
    return tomllib.loads(path.read_text())[MODEL]


def templates(directory: Path) -> None:
    """Create missing templates without truncating measurements or logs."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "measurements.toml"
    if not path.exists():
        base = nominal()
        fields = [
            "# Replace with measured SI quantities for your flight configuration.",
            "confirmed_measurements = false",
            "[measurements]",
        ]
        fields.extend(f"{k} = {json.dumps(base[k])}" for k in ("mass", "J", "L"))
        fields.append(
            "# Optional measured fields: prop_inertia, thrust_min, thrust_max, drag_matrix"
        )
        path.write_text("\n".join(fields) + "\n")
    for group, columns in HEADERS.items():
        for split in ("train", "valid"):
            path = directory / f"{group}_{split}.csv"
            if not path.exists():
                path.write_text(",".join(columns) + "\n")


def _validate(params: dict) -> None:
    """Check dimensions, physical signs and compatibility with the shared motor mixer."""
    for key, default in nominal().items():
        value = np.asarray(params[key])
        if (
            value.shape != np.shape(default)
            or value.dtype.kind not in "iuf"
            or not np.isfinite(value).all()
        ):
            raise ValueError(f"Expected finite {key} with shape {np.shape(default)}")
    if min(params["mass"], params["L"]) <= 0 or params["prop_inertia"] < 0:
        raise ValueError("Expected positive mass and L and nonnegative prop_inertia")
    for key, sign in (("J", 1), ("drag_matrix", -1)):
        matrix = np.asarray(params[key])
        if not np.allclose(matrix, matrix.T) or np.linalg.eigvalsh(sign * matrix).min() < 0:
            raise ValueError(f"Check {key} symmetry and eigenvalue signs")
    if np.linalg.eigvalsh(params["J"]).min() <= 0:
        raise ValueError("J must be positive definite")
    if not 0 <= params["thrust_min"] < params["thrust_max"]:
        raise ValueError("Expected 0 <= thrust_min < thrust_max")
    c, b, a = params["rpm2thrust"]
    limits = np.array([params["thrust_min"], params["thrust_max"]])
    disc = b**2 - 4 * a * (c - limits)
    if a <= 0 or np.any(disc < 0) or np.any(np.sqrt(disc) < b):
        raise ValueError("Thrust curve has no nonnegative RPM inverse over the command range")
    if params["rpm2torque"][2] <= 0:
        raise ValueError("Mixer requires a positive quadratic torque coefficient")
    if np.any(np.sum(np.reshape(params["rotor_dyn_coef"], (2, 2)), axis=1) <= 0):
        raise ValueError("Rotor response must be positive in both directions")


def _logs(directory: Path, group: str) -> tuple[np.ndarray, np.ndarray]:
    """Require separate train and validation logs with finite, synchronized measurements."""
    records = []
    for split in ("train", "valid"):
        path = directory / f"{group}_{split}.csv"
        data = np.genfromtxt(path, delimiter=",", names=True, dtype=float, ndmin=1)
        columns = HEADERS[group]
        if group == "static" and "torque_nm" not in (data.dtype.names or ()):
            columns = columns[:-1]
        if len(data) < 10 or set(columns) - set(data.dtype.names or ()):
            raise ValueError(f"{path}: need at least 10 rows with {columns}")
        for key in columns:
            values = data[key]
            if not np.isfinite(values).all():
                raise ValueError(f"{path}: nonfinite {key}")
            if "rpm" in key and np.any((values < 0) | (values == 65535) | (values > 200_000)):
                raise ValueError(f"{path}: invalid mechanical RPM, including sentinel 65535")
            if key == "motor" and not np.isin(values, [1, 2, 3, 4]).all():
                raise ValueError(f"{path}: motor IDs must be 1..4")
        if "time" in columns:
            ids = data["motor"] if group == "rotor" else np.ones(len(data))
            for index in np.unique(ids):
                dt = np.diff(data["time"][ids == index])
                if len(dt) < 9 or np.any(dt <= 0) or dt.max() > 3 * np.median(dt):
                    raise ValueError(f"{path}: need increasing timestamps without >3-period gaps")
        records.append(data)
    train, valid = records
    if group == "static" and ("torque_nm" in train.dtype.names) != (
        "torque_nm" in valid.dtype.names
    ):
        raise ValueError("Use matching static torque columns in both recordings")
    if len(train) == len(valid) and all(np.array_equal(train[k], valid[k]) for k in columns):
        raise ValueError(f"{group}: validation data must be a separate recording")
    return train, valid


def _rmse(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(values**2)))


def _fit(
    design: np.ndarray, values: np.ndarray, *, positive: bool = False
) -> tuple[np.ndarray, dict]:
    """Reject unobservable or poorly excited fits before calculating the coefficients."""
    coeff, _, rank, singular = np.linalg.lstsq(design, values, rcond=None)
    if rank != design.shape[1] or singular[0] / singular[-1] > 1e6:
        raise ValueError("Insufficient excitation: rank deficient or ill-conditioned fit")
    if positive:
        fit = lsq_linear(design, values, bounds=(0, np.inf), tol=1e-12)
        if not fit.success:
            raise ValueError("Bounded rotor fit did not converge")
        coeff = fit.x
    return coeff, {
        "samples": len(values),
        "condition": float(singular[0] / singular[-1]),
        "rmse": _rmse(design @ coeff - values),
    }


def _stack(data: np.ndarray, keys: tuple[str, ...]) -> np.ndarray:
    return np.column_stack([data[k] for k in keys])


def _flight(data: np.ndarray, params: dict) -> tuple[np.ndarray, ...]:
    """Recover total thrust and signed yaw drag torque in the body frame."""
    rpm = _stack(data, RPM)
    spin = np.asarray(params["mixing_matrix"])[-1]
    omega = _stack(data, ("omega_x", "omega_y", "omega_z"))
    alpha = _stack(data, ("alpha_x", "alpha_y", "alpha_z"))
    inertia = np.asarray(params["J"])
    if not np.isclose(spin.sum(), 0.0):
        raise ValueError("Yaw fit requires balanced motor spin signs")
    torque = alpha @ inertia.T + np.cross(omega, omega @ inertia.T)
    hdot = np.gradient(rpm, data["time"], axis=0) @ spin * params["prop_inertia"] * np.pi / 30
    normalized = rpm / RPM_SCALE
    thrust = np.column_stack((np.full(len(rpm), 4), normalized.sum(1), (normalized**2).sum(1)))
    # With balanced spin directions the shared torque intercept is unobservable.
    yaw = np.column_stack((normalized @ spin, normalized**2 @ spin))
    return thrust, params["mass"] * data["specific_force_z"], yaw[2:-2], (torque[:, 2] - hdot)[2:-2]


def _static(data: np.ndarray) -> tuple[np.ndarray, ...]:
    rpm = data["rpm"] / RPM_SCALE
    design = np.column_stack((np.ones_like(rpm), rpm, rpm**2))
    torque = data["torque_nm"] if "torque_nm" in data.dtype.names else None
    if np.any(data["thrust_n"] < 0) or (torque is not None and np.any(torque < 0)):
        raise ValueError("Static thrust and torque magnitude must be nonnegative")
    return design, data["thrust_n"], design, torque


def _curves(directory: Path, group: str, params: dict) -> tuple[dict, dict]:
    train, valid = _logs(directory, group)
    if group == "flight":
        x, y, a, b = _flight(train, params)
        xv, yv, av, bv = _flight(valid, params)
        rpm = _stack(train, RPM)
    else:
        x, y, a, b = _static(train)
        xv, yv, av, bv = _static(valid)
        rpm = train["rpm"]
    thrust, diagnostics = _fit(x, y)
    scales = np.array([1, RPM_SCALE, RPM_SCALE**2])
    curve = thrust / scales
    grid = np.linspace(rpm.min(), rpm.max(), 200)
    if np.min(np.polynomial.polynomial.polyval(grid, curve)) < -1e-5 or np.any(
        curve[1] + 2 * curve[2] * grid <= 0
    ):
        raise ValueError("Thrust must be positive and increasing within the measured range")
    fitted = {"rpm2thrust": curve.tolist()}
    metrics = {
        "rpm_interval": [float(grid[0]), float(grid[-1])],
        "thrust_n": diagnostics,
        "validation_thrust_rmse_n": _rmse(xv @ thrust - yv),
    }
    if b is not None:
        torque, metrics["torque_nm"] = _fit(a, b)
        metrics["validation_torque_rmse_nm"] = _rmse(av @ torque - bv)
        # Flight torque fit has two observable coefficients. Static fit has all three.
        curve = np.pad(torque, (3 - len(torque), 0)) / scales
        if np.min(np.polynomial.polynomial.polyval(grid, curve)) < 0:
            raise ValueError("Negative reaction torque magnitude within measured RPM range")
        fitted["rpm2torque"] = curve.tolist()
    return fitted, metrics


def _rotor_steps(data: np.ndarray) -> tuple[np.ndarray, ...]:
    segments = []
    for motor in np.unique(data["motor"]):
        log = data[data["motor"] == motor]
        target, actual = log["target_rpm"][:-1], log["actual_rpm"]
        dt = np.diff(log["time"])
        segments.append(
            np.column_stack(
                (
                    target - actual[:-1],
                    (target**2 - actual[:-1] ** 2) / RPM_SCALE,
                    np.diff(actual),
                    dt,
                )
            )
        )
    rows = np.concatenate(segments)
    return rows[:, :2], rows[:, 2], rows[:, 3]


def _rotors(directory: Path) -> tuple[dict, dict]:
    train, valid = _logs(directory, "rotor")
    x, delta, dt = _rotor_steps(train)
    xv, dv, dtv = _rotor_steps(valid)
    coeffs, diagnostics = [], {}
    predicted = np.zeros_like(dv)
    for name, sign in (("spin_up", 1), ("spin_down", -1)):
        mask = sign * x[:, 0] > 50
        if mask.sum() < 10 or np.sum(sign * xv[:, 0] > 50) < 10:
            raise ValueError(f"Need 10 {name} intervals above 50 RPM error in both logs")
        fit, diagnostics[name] = _fit(x[mask], delta[mask] / dt[mask], positive=True)
        coeffs.extend([float(fit[0]), float(fit[1] / RPM_SCALE)])
        rows = sign * xv[:, 0] > 0
        predicted[rows] = (xv[rows] @ fit) * dtv[rows]
    diagnostics["validation_one_step_rmse_rpm"] = _rmse(predicted - dv)
    return {"rotor_dyn_coef": coeffs}, diagnostics


def _drag(directory: Path, params: dict) -> tuple[dict, dict]:
    def signals(data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        speed = _stack(data, ("air_vx", "air_vy", "air_vz"))
        force = params["mass"] * _stack(
            data, ("specific_force_x", "specific_force_y", "specific_force_z")
        )
        thrust = np.polynomial.polynomial.polyval(_stack(data, RPM), params["rpm2thrust"])
        force[:, 2] -= thrust.sum(1)
        return speed, force

    train, valid = _logs(directory, "drag")
    x, y = signals(train)
    xv, yv = signals(valid)
    if any(np.any(np.max(np.abs(vel), axis=0) < 0.1) for vel in (x, xv)):
        raise ValueError("Excite all three airspeed axes for the diagonal drag fit")
    diag = (x * y).sum(0) / (x**2).sum(0)
    if np.any(diag > 0):
        raise ValueError("Positive drag coefficient: verify airspeed direction and thrust model")
    return {"drag_matrix": np.diag(diag).tolist()}, {
        "validation_force_rmse_n_xyz": np.sqrt(np.mean((xv * diag - yv) ** 2, axis=0)).tolist()
    }


def calibrate(directory: Path, mode: str, *, drag: bool = False, synthetic: bool = False) -> Path:
    """Fit shared coefficients and save an airframe table and per-parameter provenance."""
    raw = tomllib.loads((directory / "measurements.toml").read_text())
    if mode not in ("static", "flight", "rotor"):
        raise ValueError("Expected static, flight or rotor fit")
    if raw.get("synthetic", False) is not synthetic:
        raise ValueError("Synthetic fixtures are only for the check command")
    if not synthetic and raw.get("confirmed_measurements") is not True:
        raise ValueError("Verify mass, L and J before setting confirmed_measurements=true")
    values = raw.get("measurements", {})
    required = {"mass", "J", "L"}
    optional = {"prop_inertia", "thrust_min", "thrust_max", "drag_matrix"}
    if (
        not isinstance(values, dict)
        or required - values.keys()
        or values.keys() - required - optional
    ):
        raise ValueError("Expected measured mass, J, L and only supported optional fields")
    if drag and "drag_matrix" in values:
        raise ValueError("Choose a measured drag_matrix or --drag")
    params = nominal() | values
    _validate(params)
    sources = {key: "measured" if key in values else "inherited" for key in params}
    metrics = {}
    group = "static" if mode == "static" else "flight"
    stages = [group] + (["rotor"] if mode == "rotor" else []) + (["drag"] if drag else [])
    for stage in stages:
        if stage == "rotor":
            fitted, report = _rotors(directory)
        elif stage == "drag":
            fitted, report = _drag(directory, params)
        else:
            fitted, report = _curves(directory, stage, params)
        params.update(fitted)
        _validate(params)
        sources.update({key: f"fit from {stage}_train.csv" for key in fitted})
        metrics[stage] = report
    if synthetic:
        sources = {key: f"SYNTHETIC {value}" for key, value in sources.items()}
    report = {
        "synthetic": synthetic,
        "provenance": sources,
        "diagnostics": metrics,
        "controller_tuned": False,
    }
    path = directory / ("static-check.toml" if group == "static" else "physical.toml")
    table = [
        "# SYNTHETIC software test only" if synthetic else "# See adjacent JSON for provenance",
        f"[{MODEL}]",
    ]
    table.extend(f"{key} = {json.dumps(value)}" for key, value in params.items())
    summary = json.dumps(report, indent=2, allow_nan=False)
    path.write_text("\n".join(table) + "\n")
    path.with_suffix(".json").write_text(summary + "\n")
    print(path, json.dumps(metrics, indent=2))
    return path


def check(directory: Path) -> None:
    """Generate two excitations in a fresh directory and verify all fits end to end."""
    directory.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="check-", dir=directory))
    print("SYNTHETIC", directory)
    templates(directory)
    profile = directory / "measurements.toml"
    profile.write_text("synthetic = true\n" + profile.read_text())
    params = nominal()

    for seed, split in enumerate(("train", "valid")):

        def save(group: str, *columns: np.ndarray) -> None:
            np.savetxt(
                directory / f"{group}_{split}.csv",
                np.column_stack(columns),
                delimiter=",",
                header=",".join(HEADERS[group]),
                comments="",
            )

        spacing = 0.002
        time = spacing * np.arange(2000)
        phase = seed * 0.41
        rpm = np.tile(np.linspace(7000 + seed * 100, 23000 - seed * 100, 40), 4)
        force = sum(k * rpm**i for i, k in enumerate(params["rpm2thrust"]))
        torque = sum(k * rpm**i for i, k in enumerate(params["rpm2torque"]))
        save("static", np.repeat(np.arange(1, 5), 40), rpm, force, torque)

        target = np.array([18000.0, 10000.0, 20000.0, 14000.0, 21000.0, 9000.0])[
            (np.arange(len(time)) // 100 + seed) % 6
        ]
        actual = np.empty_like(time)
        actual[0] = 13000
        for i in range(len(time) - 1):
            start = 0 if target[i] > actual[i] else 2
            a, b = params["rotor_dyn_coef"][start : start + 2]
            actual[i + 1] = actual[i] + spacing * (
                a * (target[i] - actual[i]) + b * (target[i] ** 2 - actual[i] ** 2)
            )
        save("rotor", time, np.ones_like(time), target, actual)

        collective = 15000 + 2500 * np.sin(time * 2.3 + phase)
        diff = 200 * np.sin(time * 4.1 + 0.3 + phase)
        rpm = collective[:, None] + diff[:, None] * np.array([1, -1, 1, -1])
        thrust = sum(k * rpm**i for i, k in enumerate(params["rpm2thrust"])).sum(1)
        spin = np.asarray(params["mixing_matrix"])[-1]
        yaw = sum(k * rpm**i for i, k in enumerate(params["rpm2torque"])) @ spin
        hdot = np.gradient(rpm, time, axis=0) @ spin * params["prop_inertia"] * np.pi / 30
        alpha = np.zeros((len(time), 3))
        alpha[:, 2] = (yaw + hdot) / params["J"][2][2]
        omega = np.zeros_like(alpha)
        omega[1:, 2] = np.cumsum(alpha[:-1, 2]) * spacing
        save("flight", time, rpm, thrust / params["mass"], omega, alpha)

        speed = np.sin(time[:, None] * np.array([2, 3, 4]) + phase)
        force = speed @ np.asarray(params["drag_matrix"]).T
        force[:, 2] += thrust
        save("drag", time, rpm, speed, force / params["mass"])

    for mode in ("rotor", "static"):
        path = calibrate(directory, mode, drag=mode == "rotor", synthetic=True)
        recovered = tomllib.loads(path.read_text())[MODEL]
        for key in params:
            np.testing.assert_allclose(recovered[key], params[key], atol=1e-12, rtol=1e-8)
    print("SYNTHETIC check passed")


def main(argv: list[str] | None = None) -> None:
    """Initialize logs, check the pipeline or fit a physical model."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("init", "Create missing measurement templates"),
        ("check", "Generate and verify independent synthetic recordings"),
        ("flight", "Fit shared thrust and yaw torque from synchronized flight logs"),
        ("rotor", "Run flight fit and estimate motor rise and fall response"),
        ("static", "Fit bench curves separately for cross-checking"),
    ):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--directory", type=Path, default=Path("outputs/measurements"))
        if name in ("flight", "rotor"):
            command.add_argument(
                "--negligible-drag",
                action="store_true",
                required=True,
                help="Confirm low drag and no external forces in flight logs",
            )
            command.add_argument(
                "--drag", action="store_true", help="Also fit diagonal drag from separate drag logs"
            )
    command = commands.add_parser("inertia", help="Calculate bifilar suspended-axis inertia in SI")
    for key in ("suspended-mass", "spacing", "length", "period"):
        command.add_argument(f"--{key}", type=float, required=True)
    for key in ("fixture-inertia", "offset", "drone-mass"):
        command.add_argument(f"--{key}", type=float, default=0.0)
    args = parser.parse_args(argv)
    if args.command == "inertia":
        if min(args.suspended_mass, args.spacing, args.length, args.period) <= 0:
            parser.error("Mass, full line spacing, length and period must be positive")
        if args.fixture_inertia < 0 or (args.offset and args.drone_mass <= 0):
            parser.error("Check fixture inertia and specify --drone-mass for nonzero --offset")
        result = (
            args.suspended_mass
            * 9.81
            * args.spacing**2
            * args.period**2
            / (16 * np.pi**2 * args.length)
            - args.fixture_inertia
            - args.drone_mass * args.offset**2
        )
        if not np.isfinite(result) or result <= 0:
            parser.error("Invalid corrected inertia, check units and fixture")
        print(json.dumps({"suspended_axis_inertia_kg_m2": result}))
        return
    try:
        if args.command == "init":
            templates(args.directory)
            print(args.directory)
        elif args.command == "check":
            check(args.directory)
        else:
            calibrate(args.directory, args.command, drag=getattr(args, "drag", False))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
