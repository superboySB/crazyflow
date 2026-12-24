"""Language-conditioned direct flight with Open Solved JEPA and SADL.

The current camera, cached SigLIP command and onboard measurements produce a
four-channel attitude/thrust command and stop score. Time is a training axis
only. No future state, spatial goal or privileged observation enters the policy.
"""

from __future__ import annotations

import torch
from centered_osj.src.models import CenteredTangentAlignHead, SpatialSoftmax
from cka_losses import linear_cka
from module import MLP, ARPredictor, Embedder, IntentActionActor, SIGReg
from torch import Tensor, nn
from torch.nn import functional as F


class Residual(nn.Module):
    """Per-sample normalization keeps control independent of neighboring rollouts."""

    def __init__(self, width: int) -> None:
        """Build a same-resolution spatial block."""
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.GroupNorm(8, width),
            nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.GroupNorm(8, width),
        )

    def forward(self, x: Tensor) -> Tensor:
        """Preserve low-frequency RGB structure."""
        return F.silu(x + self.layers(x))


class Camera(nn.Module):
    """Train a single front camera from scratch, retaining left/right structure."""

    def __init__(self, wide: bool, dim: int) -> None:
        """Combine spatial softmax keypoints with ordered coarse patches."""
        super().__init__()
        widths = [64, 128, 192, 320] if wide else [24, 48, 80, 112]
        if dim == 64:
            widths = [16, 24, 48, 72]
        if dim == 32:
            widths = [16, 24, 32, 48]
        layers = []
        previous = 3
        for i, current in enumerate(widths):
            kernel = 5 if i == 0 else 3
            layers.extend(
                [
                    nn.Conv2d(previous, current, kernel, 2, kernel // 2, bias=False),
                    nn.GroupNorm(8, current),
                    nn.SiLU(),
                ]
            )
            if i >= (2 if dim == 32 else 1):
                layers.append(Residual(current))
            previous = current
        if wide:
            layers.append(Residual(previous))
        self.trunk = nn.Sequential(*layers)
        self.spatial = nn.Sequential(nn.Conv2d(previous, 32, 1), SpatialSoftmax(4, 6))
        self.grid = nn.Conv2d(previous, dim // 2, 1)
        self.fuse = MLP(64 + dim // 2 * 24 + 3 * 96 + dim, dim * 4, dim)

    def forward(self, rgb: Tensor, telemetry: Tensor) -> tuple[Tensor, Tensor]:
        """Produce a language-independent state and pooled RGB for command grounding."""
        x = rgb.contiguous(memory_format=torch.channels_last).float() / 127.5 - 1
        h = self.trunk(x)
        keypoints = self.spatial(h.float())
        coarse = F.avg_pool2d(x, 8).flatten(2)
        patches = self.grid(h).flatten(1)
        state = torch.cat((patches, keypoints, coarse.flatten(1), telemetry), -1)
        return self.fuse(state), coarse


class Dynamics(nn.Module):
    """Training-only action-conditioned transitions, inverse dynamics and alignment."""

    def __init__(self, dim: int, wide: bool, learned_delta: bool = False) -> None:
        """Use upstream action and autoregressive modules for one-step predictions."""
        super().__init__()
        self.action = Embedder(input_dim=4, emb_dim=dim)
        self.predictor = ARPredictor(
            num_frames=1,
            depth=2 if wide else 1,
            heads=dim // 32,
            mlp_dim=dim * 4,
            input_dim=dim,
            hidden_dim=dim,
            dim_head=32,
        )
        self.regularizer = SIGReg(knots=17, num_proj=256)
        self.delta = None
        if learned_delta:
            # At initialization a stationary frame is predicted exactly. Projection
            # frees step length from the transformer's final LayerNorm scale.
            self.delta = MLP(3 * dim, 2 * dim, dim)
            nn.init.zeros_(self.delta.net[-1].weight)
            nn.init.zeros_(self.delta.net[-1].bias)

    def forecast(self, state: Tensor, action: Tensor) -> Tensor:
        """Advance independent state/action pairs at the actual control cadence."""
        condition = self.action(action)
        delta = self.predictor(
            state.reshape(-1, 1, state.size(-1)), condition.reshape(-1, 1, state.size(-1))
        )
        delta = delta.float().reshape_as(state)
        if self.delta is None:
            return state + 0.1 * delta
        features = torch.cat((state, condition.float(), delta), -1)
        return state + 0.2 * self.delta(features).float()

    def forward(
        self,
        actor: IntentActionActor,
        z: Tensor,
        telemetry: Tensor,
        motion: Tensor,
        fiber: Tensor,
        actions: Tensor,
        use_forks: bool = False,
    ) -> dict[str, Tensor]:
        """Score real consecutive transitions. The last action has no next frame."""
        before = z[:, :-1]
        after = z[:, 1:]
        change = after - before
        commands = actions[:, :-1].float()
        if use_forks:
            dynamics_loss = before.new_zeros(())
        elif self.delta is None:
            pred = self.forecast(before, commands)
            dynamics_loss = 0.5 * F.mse_loss(pred, after.detach())
        else:
            # A second action sequence conditions the same starting states.
            # A detached negative provides a moving threshold. Gradients can only
            # improve the correct prediction, never worsen a shuffled prediction.
            shifted = commands.roll(commands.size(0) // 2, dims=0)
            correct, wrong = self.forecast(
                torch.cat((before, before.detach())), torch.cat((commands, shifted))
            ).chunk(2)
            with torch.autocast(device_type=z.device.type, enabled=False):
                residual = change.detach()
                motion_size = residual.square().mean(-1).sqrt()
                # Up to 5:1 sample weight for motion vs hovering, normalized per batch.
                weight = 1 + 4 * (motion_size / 0.2).clamp_max(1)
                weight = weight / weight.mean()
                target = after.detach()
                fit = (correct.float() - target).square().mean(-1)
                misaligned = (wrong.detach().float() - target).square().mean(-1)
                margin = 0.01 * (commands - shifted).square().mean(-1).clamp_max(1)
                rank = F.relu(fit - misaligned + margin)
                dynamics_loss = (weight * (fit + 2 * rank)).mean()
        # The same action law handles true displacements and language-predicted intents.
        inverse = actor.action_mean(before, F.layer_norm(change, (z.size(-1),)), telemetry[:, :-1])
        with torch.autocast(device_type=z.device.type, enabled=False):
            target = change.detach().flatten(0, 1)
            estimate = motion[:, :-1].flatten(0, 1).float()
            valid = target.norm(dim=-1) > 1e-4
            error = 1 - F.cosine_similarity(estimate, target, dim=-1, eps=1e-6)
            angular = (valid * error).sum() / valid.sum().clamp_min(1)
            metric = F.smooth_l1_loss(estimate, target, beta=0.05)
            sem = fiber[:, :-1].flatten(0, 1).float()
            alignment = 1 - 0.5 * (linear_cka(estimate, target) + linear_cka(sem, target))
            return {
                "forward": dynamics_loss,
                "inverse": 0.2 * F.smooth_l1_loss(inverse.float(), commands, beta=0.1),
                "tangent": 0.04 * (angular + 2.0 * metric + 0.6 * alignment),
                "sigreg": 0.003 * self.regularizer(z.transpose(0, 1)),
            }


class Model(nn.Module):
    """Reactive direct policy with an optional transition training objective."""

    def __init__(self, variant: str = "small", mode: str = "jepa") -> None:
        """Use identical initialized deployment modules in matched JEPA/BC pairs."""
        super().__init__()
        if variant not in {"micro", "tiny", "small", "base"} or mode not in {
            "jepa",
            "delta",
            "fork",
            "fork_bc",
            "bc",
        }:
            raise ValueError("Unsupported camera variant or training method")
        self.variant = variant
        self.mode = mode
        wide = variant == "base"
        self.dim = d = {"base": 256, "small": 128, "tiny": 64, "micro": 32}[variant]
        self.telemetry = MLP(14, d, d)
        self.camera = Camera(wide, d)
        self.projector = MLP(d, 4 * d, d)
        rank = 16 if wide else (4 if d == 32 else 8)
        self.tangent = CenteredTangentAlignHead(latent_dim=d, fiber_rank=rank)
        if variant == "micro":
            # Retain the upstream bilinear map while narrowing its state-dependent Jacobian.
            self.tangent.state_frame = nn.Sequential(
                nn.Linear(d, 96),
                nn.LayerNorm(96),
                nn.GELU(),
                nn.Linear(96, 96),
                nn.LayerNorm(96),
                nn.GELU(),
                nn.Linear(96, d * rank),
            )
        # A learned text-conditioned projection of coarse RGB patches retains spatial
        # information even when the two possible target objects look very similar.
        self.query = nn.Linear(768, 3, bias=False)
        self.ground = MLP(96 + d + 14, 2 * d, d)
        self.actor = IntentActionActor(
            embed_dim=d,
            action_emb_dim=d,
            action_dim=4,
            hidden_dim=1024 if wide else 3 * d,
            depth=3,
            feature_layout="four_slot",
        )
        self.stop = MLP(3 * d, d, 1)
        with torch.no_grad():
            self.actor.net[-1].weight.mul_(0.1)
            self.actor.net[-1].bias.zero_()
        self.dynamics = (
            Dynamics(d, wide, learned_delta=mode in ("delta", "fork"))
            if mode not in ("bc", "fork_bc")
            else None
        )

    @torch.no_grad()
    def set_text_mean(self, train_vectors: Tensor) -> None:
        """Center the frozen command features using training instructions only."""
        if train_vectors.ndim != 2 or train_vectors.size(-1) != 768 or not train_vectors.size(0):
            raise ValueError("Expected a nonempty training corpus [N, 768]")
        self.tangent.e_mean.copy_(F.normalize(train_vectors.float(), dim=-1).mean(0))

    def deploy(self) -> Model:
        """Strip training-only modules in place and disable gradients."""
        self.dynamics = None
        return self.eval().requires_grad_(False)

    def _encode(self, rgb: Tensor, proprio: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        sensors = proprio.flatten(0, 1).float()
        # Keep the executed action out of both latent endpoints in the fork experiment.
        # It remains available directly in the controller history.
        if self.mode in ("fork", "fork_bc"):
            stripped = torch.cat((sensors[:, :10], torch.zeros_like(sensors[:, 10:])), 1)
            telemetry = self.telemetry(stripped)
        else:
            telemetry = self.telemetry(sensors)
        state, coarse = self.camera(rgb.flatten(0, 1), telemetry)
        z = self.projector(state).float()
        z = F.layer_norm(z, (self.dim,))
        return z, sensors, telemetry, coarse

    def fork_loss(self, rgb: Tensor, proprio: Tensor, commands: Tensor) -> Tensor:
        """Predict both independent futures of one measured state under four-tick holds."""
        if self.mode != "fork" or self.dynamics is None:
            raise ValueError("Fork training weights required")
        state = self._encode(rgb, proprio)[0].reshape(len(rgb), 3, self.dim)
        prior = state[:, :1].expand(-1, 2, -1)
        target = state[:, 1:].detach()
        pred = self.dynamics.forecast(prior, commands)
        residual = pred - prior
        with torch.autocast(device_type=rgb.device.type, enabled=False):
            errors = (pred.float() - target).square().mean(-1)
            # Fit the contrast as well as both endpoints. This cannot be solved
            # by assigning the same displacement to both control commands.
            contrast = (residual[:, 0] - residual[:, 1]) - (target[:, 0] - target[:, 1])
            return errors.mean() + 0.5 * contrast.float().square().mean()

    @torch.no_grad()
    def transition_probe(self, rgb: Tensor, proprio: Tensor, issued: Tensor) -> dict[str, Tensor]:
        """Compare paired, mismatched and copy predictions in the same latent space.

        Each entry contains one MSE per transition [B,T-1]. A cyclic shift by
        half the batch reassigns entire command histories between trajectories.
        Use actual applied commands, including any exploration perturbations.
        """
        b, t = rgb.shape[:2]
        if self.dynamics is None:
            raise ValueError("Use a JEPA training checkpoint before export")
        if b < 2 or t < 2 or issued.shape != (b, t, 4):
            raise ValueError("Expected [B,T,4] applied commands with B,T >= 2")
        states = self._encode(rgb, proprio)[0].reshape(b, t, self.dim)
        current, target = states[:, :-1], states[:, 1:]
        apply = issued[:, :-1].float()
        matched = self.dynamics.forecast(current, apply)
        shuffled = self.dynamics.forecast(current, apply.roll(b // 2, dims=0))
        return {
            "matched": (matched - target).square().mean(-1),
            "shuffled": (shuffled - target).square().mean(-1),
            "copied": (current - target).square().mean(-1),
        }

    def forward(
        self,
        rgb: Tensor,
        proprio: Tensor,
        text: Tensor,
        actions: Tensor | None = None,
        *,
        query_text: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
        """Map B×T RGB and telemetry plus B commands to normalized controls and stop logits."""
        b, t = rgb.shape[:2]
        z, sensors, telemetry, coarse = self._encode(rgb, proprio)
        language = text.float().repeat_interleave(t, 0)
        m, fiber = self.tangent(z, language, detach_state=True)
        intent = F.layer_norm(m.float(), (self.dim,))
        # The optional intervention changes only the coarse colour query at evaluation.
        if query_text is not None:
            language = query_text.float().repeat_interleave(t, 0)
        query = F.normalize(
            self.query(self.tangent.center_siglip(language)).float(), dim=-1, eps=1e-5
        )
        context = (coarse * query.unsqueeze(-1)).sum(1)
        history = self.ground(torch.cat((context, telemetry, sensors), dim=-1)).float()
        controls = self.actor.action_mean(z, intent, history).float().reshape(b, t, 4)
        stop = self.stop(torch.cat((z, intent, history), dim=-1)).float().reshape(b, t)
        aux = {}
        if self.dynamics is not None and actions is not None:
            if t < 2 or actions.shape != (b, t, 4):
                raise ValueError("Transitions require [B,T,4] actions with T >= 2")
            aux = self.dynamics(
                self.actor,
                z.reshape(b, t, -1),
                history.reshape(b, t, -1),
                m.reshape(b, t, -1),
                fiber.reshape(b, t, -1),
                actions,
                use_forks=self.mode == "fork",
            )
        return controls, stop, aux
