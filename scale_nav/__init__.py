"""ScaleNav on Crazyflow. Enable SciPy array dispatch before the first SciPy import."""

import os

os.environ.setdefault("SCIPY_ARRAY_API", "1")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
