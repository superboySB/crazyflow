"""Controlled Crazyflie racing comparisons, implemented entirely in JAX."""

import os

os.environ.setdefault("SCIPY_ARRAY_API", "1")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
