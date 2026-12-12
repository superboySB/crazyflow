"""YOPO-Simple ResNet-18 and primitive head, with a JAX-native training path.

The network consumes NHWC depth and primitive-frame observations. Parameter
names match YopoNetwork.state_dict(), with kernels in HWIO in memory and NPZ.
Only PTH import/export needs PyTorch. See assets/yopo/original/LICENSE.
"""

import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, lax

Weights = dict[str, Array]
State = tuple[Weights, Weights]
_CNN = "image_backbone.cnn."
_HEAD = "yopo_head.model."


def _shapes() -> dict[str, tuple[int, ...]]:
    shapes = {}

    def bn(name: str, width: int) -> None:
        for suffix in ("weight", "bias", "running_mean", "running_var"):
            shapes[name + "." + suffix] = (width,)
        shapes[name + ".num_batches_tracked"] = ()

    shapes[_CNN + "conv1.weight"] = (7, 7, 1, 64)
    bn(_CNN + "bn1", 64)
    prev = 64
    for layer, width in enumerate((64, 128, 256, 512), start=1):
        for block in (0, 1):
            prefix = _CNN + f"layer{layer}.{block}."
            shapes[prefix + "conv1.weight"] = (3, 3, prev, width)
            bn(prefix + "bn1", width)
            shapes[prefix + "conv2.weight"] = (3, 3, width, width)
            bn(prefix + "bn2", width)
            if block == 0:
                shapes[prefix + "downsample.0.weight"] = (1, 1, prev, width)
                bn(prefix + "downsample.1", width)
            prev = width
    shapes[_CNN + "output_layer.weight"] = (1, 1, 512, 64)
    for layer, inputs, outputs in ((0, 73, 256), (2, 256, 256), (4, 256, 10)):
        shapes[_HEAD + f"{layer}.weight"] = (1, 1, inputs, outputs)
        shapes[_HEAD + f"{layer}.bias"] = (outputs,)
    return shapes


_SHAPES = _shapes()
_STATS = {
    k for k in _SHAPES if k.endswith((".running_mean", ".running_var", ".num_batches_tracked"))
}


def init(key: Array) -> State:
    """Initialize from scratch with YOPO-Simple's layer-specific distributions."""
    params, stats = {}, {}
    for name, shape in _SHAPES.items():
        if name in _STATS:
            if not shape:
                stats[name] = jnp.int32(0)
            else:
                stats[name] = jnp.full(shape, float(name.endswith("running_var")), jnp.float32)
        elif len(shape) == 4 and name.startswith(_CNN + "layer"):
            # Original ResNet uses Kaiming normal with mode=fan_out.
            key, subkey = jax.random.split(key)
            std = math.sqrt(2 / (shape[0] * shape[1] * shape[3]))
            params[name] = jax.random.normal(subkey, shape, jnp.float32) * std
        elif len(shape) == 4 or name.startswith(_HEAD):
            # The stem, output projection and head are fresh nn.Conv2d layers.
            key, subkey = jax.random.split(key)
            kernel = _SHAPES[name.rsplit(".", 1)[0] + ".weight"]
            bound = 1 / math.sqrt(math.prod(kernel[:3]))
            params[name] = jax.random.uniform(subkey, shape, jnp.float32, -bound, bound)
        else:
            params[name] = jnp.full(shape, float(name.endswith("weight")), jnp.float32)
    return params, stats


def _conv(params: Weights, x: Array, name: str, stride: int = 1) -> Array:
    w = params[name + ".weight"]
    pad = w.shape[0] // 2
    # PyTorch's explicit symmetric padding differs from SAME for even sizes.
    return lax.conv_general_dilated(
        x,
        w,
        (stride, stride),
        ((pad, pad), (pad, pad)),
        dimension_numbers=("NHWC", "HWIO", "NHWC"),
        precision=lax.Precision.HIGHEST,
    )


def backbone(
    params: Weights, stats: Weights, depth: Array, training: bool = False
) -> tuple[Array, Weights]:
    """Encode [B,96,160,1] depth into [B,3,5,64] image features."""
    if depth.ndim != 4 or depth.shape[1:] != (96, 160, 1):
        raise ValueError(f"Expected NHWC depth [B,96,160,1], got {depth.shape}")
    updated = dict(stats)

    def bn(x: Array, name: str) -> Array:
        mn, vr, count = (
            name + "." + k for k in ("running_mean", "running_var", "num_batches_tracked")
        )
        if training:
            n = math.prod(x.shape[:-1])
            mean = jnp.mean(x, axis=(0, 1, 2))
            var = jnp.mean(jnp.square(x - mean), axis=(0, 1, 2))
            # BatchNorm2d normalizes with the biased variance, but stores the
            # unbiased estimate in the running buffer used for evaluation.
            updated[mn] = lax.stop_gradient(0.9 * stats[mn] + 0.1 * mean)
            updated[vr] = lax.stop_gradient(0.9 * stats[vr] + (0.1 * n / (n - 1)) * var)
            updated[count] = stats[count] + 1
        else:
            mean, var = stats[mn], stats[vr]
        return (x - mean) * lax.rsqrt(var + 1e-5) * params[name + ".weight"] + params[
            name + ".bias"
        ]

    x = jax.nn.relu(bn(_conv(params, depth, _CNN + "conv1", 2), _CNN + "bn1"))
    # No max pool. Even layer1 begins with stride 2 and a projected shortcut.
    for layer in range(1, 5):
        for block in (0, 1):
            prefix = _CNN + f"layer{layer}.{block}."
            skip = x
            if block == 0:
                skip = bn(_conv(params, x, prefix + "downsample.0", 2), prefix + "downsample.1")
            x = _conv(params, x, prefix + "conv1", 2 if block == 0 else 1)
            x = jax.nn.relu(bn(x, prefix + "bn1"))
            x = bn(_conv(params, x, prefix + "conv2"), prefix + "bn2")
            x = jax.nn.relu(x + skip)
    return _conv(params, x, _CNN + "output_layer"), updated


def head(params: Weights, features: Array, obs: Array) -> Array:
    """Return nine bounded endpoint channels and one nonnegative score per cell."""
    if obs.shape != (*features.shape[:-1], 9):
        raise ValueError(f"Expected primitive observations [B,3,5,9], got {obs.shape}")
    x = jnp.concatenate((obs, features), axis=-1)
    for layer in (0, 2, 4):
        name = _HEAD + str(layer)
        x = _conv(params, x, name) + params[name + ".bias"]
        if layer != 4:
            x = jax.nn.relu(x)
    return jnp.concatenate((jnp.tanh(x[..., :9]), jax.nn.softplus(x[..., 9:])), axis=-1)


def apply(
    params: Weights, stats: Weights, depth: Array, obs: Array, training: bool = False
) -> tuple[Array, Weights]:
    """Run the YOPO network. Pass training as a static argument under jax.jit."""
    features, updated = backbone(params, stats, depth, training)
    return head(params, features, obs), updated


def _validate(state: dict[str, np.ndarray]) -> None:
    if state.keys() != _SHAPES.keys():
        raise ValueError(
            f"Unexpected or missing YOPO keys: {sorted(state.keys() ^ _SHAPES.keys())}"
        )
    for name, shape in _SHAPES.items():
        value = state[name]
        if value.shape != shape or not np.isfinite(value).all():
            raise ValueError(f"Expected finite {name} of shape {shape}, got {value.shape}")
        if name.endswith("running_var") and np.any(value < 0):
            raise ValueError(f"Negative running variance in {name}")
        if not shape:
            if value.dtype.kind not in "iu" or not 0 <= int(value) <= np.iinfo(np.int32).max:
                raise ValueError(f"Invalid batch counter in {name}")
        elif value.dtype != np.float32:
            raise ValueError(f"Expected float32 in {name}, got {value.dtype}")


def load(path: str | Path) -> State:
    """Load native NPZ or a YOPO-Simple PTH state dict, validating all tensors."""
    path = Path(path)
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            state = dict(archive)
    elif path.suffix == ".pth":
        import torch

        raw = torch.load(path, map_location="cpu", weights_only=True)
        state = {}
        for name, tensor in raw.items():
            x = tensor.numpy()
            state[name] = x.transpose(2, 3, 1, 0) if x.ndim == 4 else x
    else:
        raise ValueError("Expected a .pth or .npz checkpoint")
    _validate(state)
    params, stats = {}, {}
    for name, value in state.items():
        if name in _STATS:
            stats[name] = jnp.asarray(value, jnp.int32 if not value.shape else jnp.float32)
        else:
            params[name] = jnp.asarray(value)
    return params, stats


def save(path: str | Path, params: Weights, stats: Weights) -> None:
    """Export either HWIO NPZ or strict-loadable OIHW PyTorch weights."""
    path = Path(path)
    state = {k: np.asarray(x) for k, x in jax.device_get({**params, **stats}).items()}
    _validate(state)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".npz":
        np.savez(path, **state)
    elif path.suffix == ".pth":
        import torch

        tensors = {}
        for name, value in state.items():
            if value.ndim == 4:
                value = value.transpose(3, 2, 0, 1)
            elif value.ndim == 0:
                value = value.astype(np.int64)
            tensors[name] = torch.from_numpy(value.copy(order="C"))
        torch.save(tensors, path)
    else:
        raise ValueError("Expected a .pth or .npz checkpoint")
