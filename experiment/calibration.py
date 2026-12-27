"""Standalone Crazyflow calibration check. External vehicles do not consume CF21B parameters."""

from argparse import ArgumentParser

from crazyflow.calibration import load_calibration


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--model-params", default="config/vehicle.toml")
    cli.add_argument("--controller-params", default="config/controller.toml")
    a = cli.parse_args()
    p, c = load_calibration(a.model_params, a.controller_params)
    print("Crazyflie only", p["mass"], "kg", sorted(c))
    print("The upstream simulation continues to use its original vehicle.")


if __name__ == "__main__":
    main()
