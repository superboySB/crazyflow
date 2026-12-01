"""Flax actor/critic, native NPZ checkpoints and matching Torch deployment exports.

The training stack follows crazyflow_experiments' Flax/Optax PPO. The network
widths, ELU, asymmetric critic and raw Gaussian outputs follow CrazyRL baseline.
Environment tanh, sensor history and control scaling belong to the environment.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn
from flax import struct


class PolicyExportError(ValueError):
    """A deployment parity check failed; the native training snapshot remains valid."""


class MLP(nn.Module):
    hidden_dims: tuple[int, ...] = (256, 256, 128, 64)
    output_dim: int = 4
    output_scale: float = 0.01
    initialization: str = "orthogonal"

    @nn.compact
    def __call__(self, obs: jax.Array) -> jax.Array:
        x = obs
        for index, size in enumerate((*self.hidden_dims, self.output_dim)):
            if self.initialization == "torch_linear":
                # torch.nn.Linear.reset_parameters uses Kaiming uniform with
                # a=sqrt(5), giving the same +/-1/sqrt(fan_in) bound for both
                # weights and biases. RNG streams differ between frameworks.
                bound = 1 / np.sqrt(x.shape[-1])

                def initialize(key: jax.Array, shape: tuple[int, ...], dtype: Any) -> jax.Array:
                    return jax.random.uniform(key, shape, dtype, minval=-bound, maxval=bound)

                kernel_init, bias_init = initialize, initialize
            elif self.initialization == "orthogonal":
                kernel_init = nn.initializers.orthogonal(
                    self.output_scale if index == len(self.hidden_dims) else np.sqrt(2.0)
                )
                bias_init = nn.initializers.zeros_init()
            else:
                raise ValueError("initialization must be orthogonal or torch_linear")
            x = nn.Dense(size, kernel_init=kernel_init, bias_init=bias_init, name=f"layer_{index}")(
                x
            )
            if index < len(self.hidden_dims):
                x = nn.elu(x)
        return x


@struct.dataclass
class Moments:
    mean: jax.Array
    var: jax.Array
    count: jax.Array

    @classmethod
    def create(cls, dim: int) -> Moments:
        return cls(jnp.zeros(dim), jnp.ones(dim), jnp.array(0.0))

    def update(self, x: jax.Array) -> Moments:
        """Parallel population moments; retain normalizer across PPO updates."""
        batch = x.reshape((-1, x.shape[-1]))
        n = jnp.asarray(batch.shape[0], dtype=jnp.float32)
        mean, var = jnp.mean(batch, axis=0), jnp.var(batch, axis=0)
        total = self.count + n
        delta = mean - self.mean
        combined = (self.var * self.count + var * n + delta**2 * self.count * n / total) / total
        return self.replace(mean=self.mean + delta * n / total, var=combined, count=total)

    def normalize(self, x: jax.Array) -> jax.Array:
        return (x - self.mean) / (jnp.sqrt(self.var) + 0.01)


def gaussian_logprob(mean: jax.Array, logstd: jax.Array, action: jax.Array) -> jax.Array:
    """Return the joint log probability of a raw diagonal Gaussian action."""
    return -0.5 * jnp.sum(
        ((action - mean) * jnp.exp(-logstd)) ** 2 + 2 * logstd + jnp.log(2 * jnp.pi), axis=-1
    )


def save_policy(
    path: str | Path,
    metadata: dict[str, Any],
    actor_params: dict[str, Any],
    moments: Moments,
    logstd: jax.Array,
    *,
    std: jax.Array | None = None,
) -> None:
    """Write the exact actor plus normalization shared with Isaac's Torch adapter."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metadata": np.asarray(
            json.dumps(
                {
                    **metadata,
                    "format_version": 1,
                    "activation": "elu",
                    "normalization": "sqrt_var_plus_epsilon",
                    "normalization_epsilon": 0.01,
                },
                ensure_ascii=False,
            )
        ),
        "obs_mean": np.asarray(moments.mean),
        "obs_var": np.asarray(moments.var),
        "obs_count": np.asarray(moments.count),
        "logstd": np.asarray(logstd),
    }
    if std is not None:
        payload["std"] = np.asarray(std)
    for name, layer in actor_params["params"].items():
        index = name.removeprefix("layer_")
        for param_name in ("kernel", "bias"):
            payload[f"actor_{index}_{param_name}"] = np.asarray(layer[param_name])
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **payload)
    temporary.replace(path)


def load_policy(path: str | Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return (metadata, params); no pickle, optimizer or training runtime required."""
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["metadata"]))
        if meta.get("format_version") != 1 or meta["activation"] != "elu":
            raise ValueError("Unsupported policy format")
        # Initial local diagnostic v1 exports predate the explicit integrator field.
        # They used Euler; preserve that plant instead of silently adopting RK4.
        if "env_config" in meta:
            meta["env_config"].setdefault("integrator", "euler")
        layers = tuple(
            {
                "kernel": jnp.asarray(data[f"actor_{i}_kernel"]),
                "bias": jnp.asarray(data[f"actor_{i}_bias"]),
            }
            for i in range(len(meta["hidden_dims"]) + 1)
        )
        params = {
            "actor": layers,
            "obs_mean": jnp.asarray(data["obs_mean"]),
            "obs_var": jnp.asarray(data["obs_var"]),
        }
    return meta, params


def export_torch_policy(
    path: str | Path,
    metadata: dict[str, Any],
    actor_params: dict[str, Any],
    moments: Moments,
    logstd: jax.Array,
    *,
    std: jax.Array | None = None,
    critic_params: dict[str, Any] | None = None,
    critic_moments: Moments | None = None,
    source_npz_path: str | Path | None = None,
) -> dict[str, Any]:
    """Export this snapshot with RSL tensor names; Torch runs only on the CPU.

    The NPZ and PT contain the same raw Gaussian actor and observation statistics.
    A full training snapshot can also export its real asymmetric critic. Historical
    actor-only NPZ exports remain actor-only, without fabricated critic weights.
    Optax state stays in checkpoint.msgpack and is never presented as Torch Adam.
    """
    import torch

    if (critic_params is None) != (critic_moments is None):
        raise ValueError("critic_params and critic_moments must be supplied together")

    def tensor(value: Any) -> Any:
        array = np.array(jax.device_get(value), dtype=np.float32, copy=True)
        if not np.isfinite(array).all():
            raise ValueError("Cannot export non-finite policy parameters")
        return torch.from_numpy(array)

    def normalizer(stats: Moments) -> dict[str, Any]:
        mean, var = tensor(stats.mean), tensor(stats.var)
        count = float(jax.device_get(stats.count))
        if torch.any(var < 0) or not np.isfinite(count) or count < 0:
            raise ValueError("Invalid normalization statistics")
        return {
            "_mean": mean.reshape(1, -1),
            "_var": var.reshape(1, -1),
            "_std": torch.sqrt(var).reshape(1, -1),
            "count": torch.tensor(round(count), dtype=torch.int64),
        }

    model = {}
    for prefix, params in (("actor", actor_params), ("critic", critic_params)):
        if params is None:
            continue
        for index in range(len(metadata["hidden_dims"]) + 1):
            layer = params["params"][f"layer_{index}"]
            model[f"{prefix}.{2 * index}.weight"] = tensor(layer["kernel"]).T.contiguous()
            model[f"{prefix}.{2 * index}.bias"] = tensor(layer["bias"])
    model["std"] = tensor(jnp.exp(jnp.clip(logstd, -5, 2)) if std is None else std)
    if torch.any(model["std"] <= 0):
        raise ValueError("Gaussian standard deviations must be positive")
    meta = {
        **metadata,
        "format_version": 1,
        "activation": "elu",
        "normalization": "sqrt_var_plus_epsilon",
        "normalization_epsilon": 0.01,
        "export_format": "rsl_rl",
        "actor_only": critic_params is None,
    }
    if source_npz_path is not None:
        meta["source_npz_sha256"] = hashlib.sha256(Path(source_npz_path).read_bytes()).hexdigest()

    # Exercise both numerical implementations without consuming training RNG.
    # Large trained raw means can amplify float32 cancellation near zero: compare
    # independent float64 math and a forward roundoff bound, then gate the actual
    # tanh commands separately. A fixed relative raw-output tolerance is unsuitable.
    probe = np.random.default_rng(0).normal(size=(32, int(metadata["obs_dim"]))).astype(np.float32)
    jax_input = moments.mean + probe * (jnp.sqrt(moments.var) + 0.01)
    with jax.default_matmul_precision("highest"):
        normalized = moments.normalize(jax_input)
        _, intermediate = MLP(tuple(metadata["hidden_dims"])).apply(
            actor_params,
            normalized,
            capture_intermediates=lambda module, _method: isinstance(module, nn.Dense),
            mutable=["intermediates"],
        )
    norm = normalizer(moments)
    try:
        meta.update(
            _validate_actor_export(
                metadata,
                actor_params,
                moments,
                model,
                norm,
                jax_input,
                normalized,
                tuple(
                    intermediate["intermediates"][f"layer_{i}"]["__call__"][0]
                    for i in range(len(metadata["hidden_dims"]) + 1)
                ),
            )
        )
    except (AssertionError, ValueError, FloatingPointError) as error:
        raise PolicyExportError(f"JAX/Torch policy validation failed: {error}") from error
    payload = {
        "model_state_dict": model,
        "obs_norm_state_dict": norm,
        "iter": int(metadata.get("iteration", 0)),
        "infos": {},
        # Restrict the metadata to JSON primitives so weights_only=True can load it.
        "crazyflow_metadata": json.loads(json.dumps(meta)),
    }
    if critic_moments is not None:
        payload["privileged_obs_norm_state_dict"] = normalizer(critic_moments)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.pt")
    torch.save(payload, temporary)
    temporary.replace(path)
    return meta


def _validate_actor_export(
    metadata: dict[str, Any],
    actor_params: dict[str, Any],
    moments: Moments,
    model: dict[str, Any],
    norm: dict[str, Any],
    observations: jax.Array,
    normalized: jax.Array,
    jax_layers: tuple[jax.Array, ...],
) -> dict[str, float]:
    """Check serialized tensors, independent float64 math and float32 operations.

    Each backend's individual dense operation is checked with the standard
    gamma_n = n*u/(1-n*u) dot-product bound (u=2**-24), rather than a fixed relative
    final-output tolerance, which fails under cancellation. The separate float64
    reference and exact tensor checks detect normalization/orientation mistakes.
    Finally tanh outputs must agree within 1e-4: at the fixed action scales this is
    at most 0.003 degrees, 0.00021 rad/s or 0.000039 N of collective thrust.
    """
    import torch

    unit_roundoff = np.finfo(np.float32).eps / 2
    inputs = np.asarray(jax.device_get(observations), dtype=np.float64)
    mean = np.asarray(jax.device_get(moments.mean), dtype=np.float64)
    var = np.asarray(jax.device_get(moments.var), dtype=np.float64)
    # Also reject a changed normalizer for a constant/saturated actor.
    np.testing.assert_array_equal(norm["_mean"].numpy().reshape(-1), mean)
    np.testing.assert_array_equal(norm["_var"].numpy().reshape(-1), var)
    root_var = np.sqrt(var)
    np.testing.assert_allclose(
        norm["_std"].numpy().reshape(-1), root_var, rtol=2 * unit_roundoff, atol=0
    )
    reference = (inputs - mean) / (root_var + 0.01)
    jax_previous = np.asarray(jax.device_get(normalized), dtype=np.float64)
    max_local_bound = 0.0

    def check_roundoff(
        name: str, actual: np.ndarray, expected: np.ndarray, bound: np.ndarray
    ) -> None:
        nonlocal max_local_bound
        if not np.isfinite(actual).all():
            raise ValueError(f"Non-finite {name} actor output during export")
        if np.any(np.abs(actual - expected) > bound):
            raise ValueError(f"{name} actor exceeds the float32 operation roundoff bound")
        max_local_bound = max(max_local_bound, float(np.max(bound)))

    with torch.inference_mode():
        exported64 = (torch.from_numpy(inputs) - norm["_mean"].double()) / (
            torch.sqrt(norm["_var"].double()) + 0.01
        )
        exported32 = (torch.from_numpy(inputs.astype(np.float32)) - norm["_mean"]) / (
            norm["_std"] + 0.01
        )
        denominator = root_var + 0.01
        denominator_error = 4 * unit_roundoff * denominator
        numerator_error = unit_roundoff * (np.abs(inputs) + np.abs(mean))
        normalization_bound = (numerator_error + np.abs(reference) * denominator_error) / (
            denominator - denominator_error
        )
        normalization_bound += 2 * unit_roundoff * (np.abs(reference) + normalization_bound)
        check_roundoff("JAX normalization", jax_previous, reference, normalization_bound)
        check_roundoff("Torch normalization", exported32.numpy(), reference, normalization_bound)
        for index in range(len(metadata["hidden_dims"]) + 1):
            layer = actor_params["params"][f"layer_{index}"]
            kernel = np.asarray(jax.device_get(layer["kernel"]), dtype=np.float64)
            bias = np.asarray(jax.device_get(layer["bias"]), dtype=np.float64)
            weight = model[f"actor.{2 * index}.weight"]
            saved_bias = model[f"actor.{2 * index}.bias"]
            np.testing.assert_array_equal(weight.numpy(), kernel.T)
            np.testing.assert_array_equal(saved_bias.numpy(), bias)
            width = kernel.shape[0] + 2
            gamma = width * unit_roundoff / (1 - width * unit_roundoff)
            torch_previous = exported32.numpy().astype(np.float64)
            exported32 = torch.nn.functional.linear(exported32, weight, saved_bias)
            jax_dense = np.asarray(jax.device_get(jax_layers[index]), dtype=np.float64)
            for name, before, after in (
                ("JAX dense", jax_previous, jax_dense),
                ("Torch dense", torch_previous, exported32.numpy()),
            ):
                local_reference = before @ kernel + bias
                local_bound = gamma * (np.abs(before) @ np.abs(kernel) + np.abs(bias))
                check_roundoff(name, after, local_reference, local_bound)
            reference = reference @ kernel + bias
            exported64 = torch.nn.functional.linear(
                exported64, weight.double(), saved_bias.double()
            )
            jax_previous = jax_dense
            if index < len(metadata["hidden_dims"]):
                negative = reference < 0
                reference[negative] = np.expm1(reference[negative])
                exported64 = torch.nn.functional.elu(exported64)
                torch_dense = exported32.numpy().astype(np.float64)
                exported32 = torch.nn.functional.elu(exported32)
                jax_previous = np.asarray(
                    jax.device_get(jax.nn.elu(jax_layers[index])), dtype=np.float64
                )
                for name, before, after in (
                    ("JAX ELU", jax_dense, jax_previous),
                    ("Torch ELU", torch_dense, exported32.numpy()),
                ):
                    local_reference = before.copy()
                    negative = before < 0
                    local_reference[negative] = np.expm1(before[negative])
                    check_roundoff(
                        name,
                        after,
                        local_reference,
                        4 * unit_roundoff * (1 + np.abs(local_reference)),
                    )
    np.testing.assert_allclose(exported64.numpy(), reference, rtol=1e-10, atol=1e-10)
    actual = exported32.numpy()
    expected = jax_previous
    command_error = float(np.max(np.abs(np.tanh(actual.astype(np.float64)) - np.tanh(expected))))
    if command_error > 1e-4:
        raise ValueError(f"JAX/Torch tanh action mismatch: {command_error:.6g} > 1e-4")
    return {
        "export_max_abs_error": float(np.max(np.abs(actual - expected))),
        "export_max_float64_error": float(np.max(np.abs(exported64.numpy() - reference))),
        "export_max_float32_reference_error": float(
            max(np.max(np.abs(actual - reference)), np.max(np.abs(expected - reference)))
        ),
        "export_max_local_float32_bound": max_local_bound,
        "export_max_tanh_action_error": command_error,
        "export_tanh_action_tolerance": 1e-4,
    }


def save_policy_pair(
    directory: str | Path,
    metadata: dict[str, Any],
    actor_params: dict[str, Any],
    moments: Moments,
    logstd: jax.Array,
    *,
    std: jax.Array | None = None,
    critic_params: dict[str, Any],
    critic_moments: Moments,
) -> None:
    """Stage and verify both formats before replacing the previous saved pair.

    A failed conversion leaves the previous NPZ and PT intact. Final per-file
    renames share a filesystem; the PT's source hash also identifies its NPZ.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".policy-export-", dir=directory) as staging:
        staged_npz, staged_pt = Path(staging) / "policy.npz", Path(staging) / "policy.pt"
        if std is None:
            save_policy(staged_npz, metadata, actor_params, moments, logstd)
        else:
            save_policy(staged_npz, metadata, actor_params, moments, logstd, std=std)
        export_torch_policy(
            staged_pt,
            metadata,
            actor_params,
            moments,
            logstd,
            std=std,
            critic_params=critic_params,
            critic_moments=critic_moments,
            source_npz_path=staged_npz,
        )
        staged_npz.replace(directory / "policy.npz")
        staged_pt.replace(directory / "policy.pt")


@jax.jit
def act(params: dict[str, Any], obs: jax.Array) -> jax.Array:
    """Raw deterministic Gaussian mean; apply environment tanh exactly once."""
    x = (obs - params["obs_mean"]) / (jnp.sqrt(params["obs_var"]) + 0.01)
    for layer in params["actor"][:-1]:
        x = jax.nn.elu(x @ layer["kernel"] + layer["bias"])
    last = params["actor"][-1]
    return x @ last["kernel"] + last["bias"]
