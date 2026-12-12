"""Optional CPU check against the original PyTorch losses at CleanJepa 702caae."""

from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import torch
from cleanjepa.models.intact import construct_intents, gaussian_action_nll
from cleanjepa.regularizers import SADL, SIGReg
from sun import intents, nll, sadl, sigreg


def check(name, left, right):
    a, b = left.detach().numpy(), np.asarray(right)
    np.testing.assert_allclose(a, b, atol=2.0e-5, rtol=5.0e-5)
    print(name, float(np.max(np.abs(a - b))))


def main():
    torch.manual_seed(301)
    z = torch.randn(256, 3, 16, requires_grad=True)
    h = (torch.randn(256, 3, 32) + 5).requires_grad_()
    directions = torch.randn(16, 32)
    regularizer = SIGReg(num_proj=32, knots=17)
    with patch("torch.randn", return_value=directions):
        reg = regularizer(z)
        bridge, _ = SADL(regularizer)(h, z, reg)
    a, b, d = [jnp.asarray(x.detach().numpy()) for x in (h, z, directions)]
    loss, collapsed = sigreg(b, d)
    check("sigreg", reg, loss)
    assert bridge.item() > 0
    check("sadl", bridge, sadl(a, b, loss, collapsed))
    check(
        "sadl_gradient_h", torch.autograd.grad(bridge, h)[0], jax.grad(sadl)(a, b, loss, collapsed)
    )
    loc, goal = construct_intents(z)
    pair = torch.stack((loc[:, 0], goal[:, 0]), 1)
    check("intents", pair, intents(b))
    check(
        "intents_gradient",
        torch.autograd.grad(pair.sum(), z)[0],
        jax.grad(lambda v: intents(v).sum())(b),
    )
    dist, action = torch.randn(128, 8), torch.randn(128, 4)
    check(
        "nll",
        gaussian_action_nll(dist[:, :4], dist[:, 4:].clamp(-5, 2), action),
        nll(jnp.asarray(dist.numpy()), jnp.asarray(action.numpy())),
    )


if __name__ == "__main__":
    main()
