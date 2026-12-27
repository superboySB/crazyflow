"""Lossless export of the nine FP32 tensors in the public RAPTOR actor."""

import hashlib
from pathlib import Path

import jax.numpy as jnp
import numpy as np

WEIGHTS = Path(__file__).resolve().parents[2] / "release" / "official" / "raptor.npz"
CHECKPOINT_SHA256 = "db11f14ca2a8547f646d9baa57ccceaaff00b1be1c751b632641f514972355c5"
TENSOR_SHA256 = "d627b31374cbe2afe165a9275305e21be5861992c610ff99aecbf886ce7fb285"
LAYERS = {
    "input_weight": ("0/weights", (16, 22)),
    "input_bias": ("0/biases", (16,)),
    "gru_weight_ih": ("1/weights_input", (48, 16)),
    "gru_weight_hh": ("1/weights_hidden", (48, 16)),
    "gru_bias_ih": ("1/biases_input", (48,)),
    "gru_bias_hh": ("1/biases_hidden", (48,)),
    "initial_hidden": ("1/initial_hidden_state", (16,)),
    "output_weight": ("2/weights", (4, 16)),
    "output_bias": ("2/biases", (4,)),
}


def tensor_digest(tensors):
    """Hash C-order little-endian floats in LAYERS order, independent of ZIP metadata."""
    if set(tensors) != set(LAYERS):
        raise ValueError("Wrong RAPTOR parameter names")
    digest = hashlib.sha256()
    for name, (_, shape) in LAYERS.items():
        value = tensors[name]
        if value.shape != shape or value.dtype != np.float32 or not np.isfinite(value).all():
            raise ValueError(f"Invalid RAPTOR tensor {name}")
        digest.update(value.astype("<f4", copy=False).tobytes())
    return digest.hexdigest()


def load_weights(path=WEIGHTS):
    """Load the verified released policy. Call outside JIT, pass the dict as a pytree."""
    with np.load(path, allow_pickle=False) as archive:
        tensors = dict(archive)
    if tensor_digest(tensors) != TENSOR_SHA256:
        raise ValueError("RAPTOR weights do not match the published checkpoint")
    return {name: jnp.asarray(value) for name, value in tensors.items()}


def export(checkpoint, destination):
    """During the optional parity check only, convert a pinned HDF5 to plain arrays."""
    import h5py

    checkpoint = Path(checkpoint)
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != CHECKPOINT_SHA256:
        raise ValueError("Unknown upstream RAPTOR checkpoint")
    with h5py.File(checkpoint, "r") as source:
        tensors = {
            name: source[f"actor/layers/{path}/parameters"][()].reshape(shape)
            for name, (path, shape) in LAYERS.items()
        }
    if tensor_digest(tensors) != TENSOR_SHA256:
        raise ValueError("Unexpected tensor digest")
    np.savez(destination, **tensors)
