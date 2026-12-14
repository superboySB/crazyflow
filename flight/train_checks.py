"""Small CPU gradient checks for the action masks and stopped tangent alignment."""

import torch
from cka_losses import tangent_hybrid_loss

from .train import Pilot


def main() -> None:
    """Check encoder causality, action masks and gradient paths for every objective."""
    torch.manual_seed(91)
    x = torch.randn(8, 32, 14)
    u = torch.randn(8, 32, 4)
    idx = torch.arange(8)[None].expand(len(x), -1)
    p = Pilot(no_prev=True)
    z = p.encode(x)[1]
    changed = x.clone()
    changed[..., 10:] *= -1
    torch.testing.assert_close(z, p.encode(changed)[1])
    torch.testing.assert_close(p.direct(z, x[..., 10:]), p.direct(z, changed[..., 10:]))
    m = p.intent(z.detach())
    align = tangent_hybrid_loss(m[:, :-1].flatten(0, 1), z.diff(dim=1).detach().flatten(0, 1))[
        "loss"
    ]
    align.backward()
    assert p.gru.weight_ih_l0.grad is None and p.intent[0].weight.grad.norm() > 0
    # The reference DiT gates initialize at zero. Take a real optimizer step to
    # open the gates before testing dependence on the conditioning vectors.
    p.zero_grad(set_to_none=True)
    p.losses(x, u, idx, "jepa", 0.003)["total"].backward()
    assert p.action.weight.grad.norm() == 0
    torch.optim.Adam(p.parameters(), lr=0.001).step()
    for arm in ("bc", "inverse", "jepa", "hybrid", "servo", "smooth"):
        p.zero_grad(set_to_none=True)
        loss = p.losses(x, u, idx, arm, 0.003)
        loss["total"].backward()
        assert torch.isfinite(loss["total"])
        assert p.gru.weight_ih_l0.grad.norm() > 0
        assert (p.action.weight.grad.norm() > 0) == (arm in ("jepa", "hybrid", "servo"))
    z0 = p.encode(x)[1]
    v = x.clone()
    v[:, 10:] *= -1
    torch.testing.assert_close(p.encode(v)[1][:, :10], z0[:, :10])
    print("Action masks, causal encoder and gradients passed")


if __name__ == "__main__":
    main()
