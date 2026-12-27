"""Feed the generated C++ header exactly the same sequences as JAX."""

import hashlib
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from ..export import header, load_parameters
from . import policy, reset
from .weights import tensor_digest


def prepare(model, folder):
    params = load_parameters(model)
    source = header(params).encode("ascii")
    (folder / "policy.hpp").write_bytes(source)
    with np.load(
        Path(__file__).resolve().parents[2] / "release/official/vectors.npz", allow_pickle=False
    ) as z:
        x = jnp.asarray(np.concatenate((z["h5_input"], z["px4_input"]), axis=1))

    def body(h, obs):
        h, a = policy(params, h, obs)
        return h, jnp.concatenate((obs, h, a), axis=-1)

    _, values = jax.lax.scan(body, reset(params, x.shape[1]).hidden, x)
    if values.shape != (500, 4, 42):
        raise ValueError("Expected four 500-tick probes")
    with (folder / "probes.bin").open("wb") as fp:
        np.array(values).transpose(1, 0, 2).tofile(fp)
        # Bind the report to both the nine source tensors and the compiled header.
        fp.write(tensor_digest(params).encode("ascii"))
        fp.write(hashlib.sha256(source).hexdigest().encode("ascii"))


if __name__ == "__main__":
    prepare(Path("/input.npz"), Path("/probe"))
