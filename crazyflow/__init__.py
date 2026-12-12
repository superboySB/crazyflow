"""JAX flight dynamics adapted from learnsyslab/crazyflow (MIT).

Copyright © 2025 Martin Schuck. See the repository LICENSE.
"""

import os
import sys

# Rotation dispatches to JAX only if SciPy was initialized with Array API support.
if "scipy" in sys.modules and os.environ.get("SCIPY_ARRAY_API") != "1":
    raise RuntimeError("Set SCIPY_ARRAY_API=1 before importing SciPy for JAX flight dynamics.")
os.environ["SCIPY_ARRAY_API"] = "1"

__version__ = "0.4.0"
