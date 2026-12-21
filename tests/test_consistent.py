"""Regression tests for reset-frame anchoring, causal rollout and graph equivalence."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("module")
pytest.importorskip("timm")
cka_losses = pytest.importorskip("cka_losses")
from scale_nav import transition
from scripts.summarize_consistent import after_bend
from scripts.train_consistent import (
    Consistent,
    graph_losses,
    pair_loss,
    reset_error,
    static_tangent,
)


def test_drift_invariance_to_pose_and_mirror():
    pred = torch.tensor([[[1.0, 0.0], [0.0, -1.0], [-1.0, 0.0]]])
    yaw = torch.tensor([[0.0, math.pi / 2, math.pi]])
    y = torch.randn_like(pred)
    e = reset_error(pred + y, y, yaw)
    torch.testing.assert_close(e, torch.tensor([[[1.0, 0.0]]]).expand_as(e), rtol=0, atol=1e-6)
    assert pair_loss(e) < 1e-9
    pred[0, 1] += 1.0
    flipped = torch.tensor([1.0, -1.0])
    left = pair_loss(reset_error(pred + y, y, yaw))
    right = pair_loss(reset_error((pred + y) * flipped, y * flipped, -yaw))
    assert left > 0
    torch.testing.assert_close(left, right)


@pytest.mark.parametrize("stationary", [True, False])
def test_static_cka_matches_upstream(stationary):
    torch.set_num_threads(2)
    p = torch.randn(19, 64, requires_grad=True)
    t = torch.zeros_like(p) if stationary else torch.randn_like(p)
    t[1:5] = 0.0
    f = torch.randn(19, 16, requires_grad=True)
    kw = {
        "pred_m": p,
        "target_dz": t,
        "sem_fiber": f,
        "w_cos": 1.0,
        "w_l1": 2.0,
        "w_norm": 1.0,
        "w_cka": 0.6,
        "w_pair": 0.5,
    }
    expected = cka_losses.tangent_hybrid_loss(**kw)["loss"]
    actual = static_tangent(**kw)["loss"]
    torch.testing.assert_close(expected, actual)
    a, b = torch.autograd.grad(expected, (p, f))
    c, d = torch.autograd.grad(actual, (p, f))
    torch.testing.assert_close(a, c)
    torch.testing.assert_close(b, d)


def test_disabling_spectrum_diagnostics_keeps_loss_and_gradients():
    torch.set_num_threads(2)
    fn = cka_losses.OfficialSADLRegularizer()
    h = torch.randn(12, 4, 32, requires_grad=True)
    z = torch.randn_like(h, requires_grad=True)
    torch.manual_seed(42)
    baseline = fn(h, z)["loss"]
    torch.manual_seed(42)
    with graph_losses():
        assert transition.tangent_hybrid_loss is static_tangent
        fast = fn(h, z)["loss"]
    assert transition.tangent_hybrid_loss is cka_losses.tangent_hybrid_loss
    torch.testing.assert_close(baseline, fast)
    a, b = torch.autograd.grad(baseline, (h, z))
    c, d = torch.autograd.grad(fast, (h, z))
    torch.testing.assert_close(a, c)
    torch.testing.assert_close(b, d)


def test_rollout_reaches_predictor_only_for_transition():
    torch.set_num_threads(2)
    net = Consistent(0, dual=True, centered=False, compass=True)
    image = torch.randn(6, 4, 17, 1536)
    hint = torch.randn(6, 4, 3)
    act = torch.randn(6, 3, 3)
    goal = torch.randn(6, 4, 2)
    data = (
        image,
        image[:, 3],
        torch.randn(6, 768),
        hint,
        torch.randn(6, 4, 3),
        act,
        -act,
        goal,
        act,
        image[:, :3],
        hint[:, :3],
        goal[:, :3],
    )
    # SADL initializes its modulation to zero. The first step opens the gates.
    opt = torch.optim.SGD(net.parameters(), lr=0.01)
    net.objective(data, "jepa")["rollout"].backward()
    opt.step()
    net.zero_grad(set_to_none=True)
    terms = net.objective(data, "jepa")
    terms["rollout"].backward()
    for mod in (net.encoder, net.predictor, net.action_encoder):
        assert any(p.grad is not None and p.grad.norm() > 0 for p in mod.parameters())
    net.zero_grad(set_to_none=True)
    terms = net.objective(data, "bc")
    terms["loss"].backward()
    for mod in (net.actor, net.predictor, net.action_encoder):
        assert all(p.grad is None for p in mod.parameters())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph capture")
def test_capture_vs_eager():
    """Replay a complete stochastic BF16 training objective with identical initial RNG."""
    pytest.importorskip("centered_osj.src.models")
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        net = Consistent(0, dual=True, centered=True, compass=True).cuda()
        image = torch.randn(24, 4, 17, 1536, device="cuda")
        hint = torch.randn(24, 4, 3, device="cuda")
        act = torch.randn(24, 3, 3, device="cuda")
        goal = torch.randn(24, 4, 2, device="cuda")
        data = (
            image,
            image[:, 3],
            torch.randn(24, 768, device="cuda"),
            hint,
            torch.randn(24, 4, 3, device="cuda"),
            act,
            -act,
            goal,
            act,
            image[:, :3],
            hint[:, :3],
            goal[:, :3],
        )

        def step():
            net.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                terms = net.objective(data, "jepa")
            terms["loss"].backward()
            return (
                torch.stack([v.detach() for v in terms.values()]),
                torch.cat([p.grad.flatten() for p in net.parameters() if p.grad is not None]),
            )

        for _ in range(3):
            step()
        initial = torch.cuda.get_rng_state()
        reference, grads = step()
        graph = torch.cuda.CUDAGraph()
        with graph_losses(), torch.cuda.graph(graph, stream=stream):
            actual, recorded = step()
        torch.cuda.set_rng_state(initial)
        graph.replay()
        print(
            "max component difference",
            float((actual - reference).abs().max()),
            "relative gradient error",
            float((grads - recorded).norm() / grads.norm()),
        )
        torch.testing.assert_close(actual, reference, atol=1e-5, rtol=1e-5)
        assert (grads - recorded).norm() < 2e-3 * grads.norm()
        first = actual.clone()
        graph.replay()
        assert not torch.equal(actual, first)
    stream.synchronize()


def test_after_bend_excludes_peak_and_near_goal():
    # The maximum lateral excursion is the second pose. Only pose 3 remains.
    pts = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.32], [1.9, 0.0, 0.1], [2.7, 0.0, 0.0], [3.0, 0.0, 0.0]]
    )
    ep = SimpleNamespace(body_positions=pts)
    np.testing.assert_array_equal(after_bend(ep), [False, False, True, False, False])
    pts[:, 2] *= 0.5
    assert not after_bend(ep).any()
