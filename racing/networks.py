"""Common policy, state value, MLPs and running statistics in Flax."""

import jax
import jax.numpy as jnp
from flax import linen as nn
from flax import struct


@struct.dataclass
class Norm:
    """Population moments; minimum scales can differ by physical channel."""

    mean: jax.Array
    var: jax.Array
    count: jax.Array
    min_std: jax.Array


def norm_init(dim: int, min_std=1e-4) -> Norm:
    return Norm(
        jnp.zeros(dim),
        jnp.ones(dim),
        jnp.array(0.0),
        jnp.broadcast_to(jnp.asarray(min_std), (dim,)),
    )


def norm_update(norm: Norm, x: jax.Array) -> Norm:
    x = x.reshape((-1, x.shape[-1]))
    count = jnp.asarray(x.shape[0], jnp.float32)
    mean, var = x.mean(0), x.var(0)
    total = norm.count + count
    delta = mean - norm.mean
    new_mean = norm.mean + delta * count / total
    new_var = (norm.count * norm.var + count * var + delta**2 * norm.count * count / total) / total
    return norm.replace(mean=new_mean, var=new_var, count=total)


def normalize(norm: Norm, x: jax.Array) -> jax.Array:
    return (x - norm.mean) / jnp.maximum(jnp.sqrt(jnp.maximum(norm.var, 0.0)), norm.min_std)


def denormalize(norm: Norm, x: jax.Array) -> jax.Array:
    return x * jnp.maximum(jnp.sqrt(jnp.maximum(norm.var, 0.0)), norm.min_std) + norm.mean


class MLP(nn.Module):
    """Shared dense network builder; small policy output and zero WM output."""

    widths: tuple[int, ...]
    output: int
    activation: str = "elu"
    layer_norm: bool = False
    output_scale: float = 1.0
    zero_output: bool = False

    @nn.compact
    def __call__(self, x):
        activation = {"elu": nn.elu, "silu": nn.silu, "tanh": nn.tanh}[self.activation]
        for width in self.widths:
            x = nn.Dense(width, kernel_init=nn.initializers.orthogonal(jnp.sqrt(2.0)))(x)
            if self.layer_norm:
                x = nn.LayerNorm()(x)
            x = activation(x)
        initializer = (
            nn.initializers.zeros_init()
            if self.zero_output
            else nn.initializers.orthogonal(self.output_scale)
        )
        return nn.Dense(
            self.output, kernel_init=initializer, bias_init=nn.initializers.zeros_init()
        )(x)


def actor_network(cfg) -> MLP:
    return MLP(cfg.actor_hidden, 4, output_scale=0.01)


def critic_network(cfg) -> MLP:
    return MLP(cfg.critic_hidden, 1)


def actor_action(network: MLP, params, norm: Norm, features):
    return jnp.tanh(network.apply(params, normalize(norm, features)))
