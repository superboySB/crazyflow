"""Load the original Crazyflow cf21B_500 dynamics parameters."""

import os
import tomllib
from collections.abc import Callable
from inspect import Parameter, signature
from pathlib import Path

import numpy as np

from crazyflow.paths import resource_path


def load_fn_params(fn: Callable, drone: str) -> dict[str, np.ndarray]:
    """Merge gravity and vehicle settings, deriving inverse inertia before casting to JAX."""
    with resource_path("config/dynamics/params.toml").open("rb") as f:
        params = tomllib.load(f)
    file = os.environ.get("CRAZYFLOW_PARAMS")
    path = Path(file) if file else resource_path("config/dynamics/first_principles/params.toml")
    with path.open("rb") as f:
        params.update(tomllib.load(f)[drone])
    params["J_inv"] = np.linalg.inv(params["J"])
    return {
        name: np.asarray(params[name])
        for name, arg in signature(fn).parameters.items()
        if arg.kind == Parameter.KEYWORD_ONLY
    }
