"""Compare the training loss and tangent gradient against the upstream Torch functions."""

import jax
import numpy as np
import tangent
import torch
import torch_reference

rng = np.random.default_rng(42)
for case in ("normal", "tiny", "mixed", "empty"):
    m, dz = rng.normal(size=(2, 128, 64)).astype(np.float32)
    if case == "tiny":
        m *= 0.003
        dz *= 0.003
    if case == "mixed":
        dz[:8] = 0
        dz[10:20] = dz[9]
        m[:4] = 0
    if case == "empty":
        dz[:] = 0
    x = torch.tensor(m, requires_grad=True)
    loss = torch_reference.tangent_hybrid_loss(
        x, torch.tensor(dz), w_cos=1, w_l1=2, w_norm=1, w_cka=0.6, w_pair=0.5
    )["loss"]
    loss.backward()
    value, grad = jax.value_and_grad(tangent.tangent_hybrid_loss)(m, dz)
    np.testing.assert_allclose(value, loss.item(), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(grad, x.grad.numpy(), rtol=1e-4, atol=1e-6)
    print(
        case,
        "loss_abs",
        abs(float(value) - loss.item()),
        "max_grad_abs",
        np.abs(np.asarray(grad) - x.grad.numpy()).max(),
    )
