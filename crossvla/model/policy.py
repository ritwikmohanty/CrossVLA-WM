import torch
from torch import Tensor, nn

from crossvla.model.backbone import ContextEncoder
from crossvla.model.conditioning import Conditioner
from crossvla.model.flow_head import FlowHead


def sample_tau(n: int, generator: torch.Generator | None = None, device=None) -> Tensor:
    """tau in (0, 1], with tau = 1 clean. Weighted toward the noisy end, as in pi0 / SmolVLA:
    tau = 1 - 0.999 * Beta(1.5, 1), sampled by inverting Beta(a, 1)'s CDF x^a."""
    u = torch.rand(n, generator=generator, device=device)
    return 1 - 0.999 * u ** (1 / 1.5)


def flow_loss(v: Tensor, target: Tensor, action_mask: Tensor, action_pad: Tensor) -> Tensor:
    """Squared error over valid (step, slot) entries only, divided by their count, not by K: dividing by K
    would silently shrink a 4-D robot's gradients by 4/7."""
    valid = action_mask[:, None, :] & ~action_pad[:, :, None]  # [B, H, K]
    return ((v - target) ** 2 * valid).sum() / valid.sum().clamp(min=1)


class Policy(nn.Module):
    def __init__(self, backbone: ContextEncoder, head: FlowHead, conditioner: Conditioner):
        super().__init__()
        self.backbone = backbone
        self.head = head
        self.conditioner = conditioner

    def encode(self, batch: dict) -> tuple[Tensor, Tensor, list | None]:
        robot = batch["robot_id"]
        ctx, ctx_mask = self.backbone.encode(batch, self.conditioner.token(robot))
        return ctx, ctx_mask, self.conditioner.film(robot)

    def loss(self, batch: dict, generator: torch.Generator | None = None) -> dict[str, Tensor]:
        ctx, ctx_mask, film = self.encode(batch)
        action = batch["action"]  # A1: clean, normalized, canonical
        noise = torch.randn(action.shape, generator=generator, device=action.device)  # A0
        tau = sample_tau(len(action), generator, action.device)
        x_t = (1 - tau[:, None, None]) * noise + tau[:, None, None] * action
        v = self.head(x_t, tau, ctx, ctx_mask, film)
        fm = flow_loss(v, action - noise, batch["action_mask"], batch["action_pad"])
        return {"loss": fm, "fm": fm}

    @torch.no_grad()
    def sample(self, ctx: Tensor, ctx_mask: Tensor, film: list | None, action_mask: Tensor, n: int = 1,
               steps: int = 10, generator: torch.Generator | None = None) -> Tensor:
        """n candidate chunks per observation, [B, n, H, K], by Euler integration from noise to tau = 1.
        Candidates are batched through one forward pass per step."""
        B = ctx.shape[0]
        ctx, ctx_mask = ctx.repeat_interleave(n, 0), ctx_mask.repeat_interleave(n, 0)
        film = None if film is None else [(g.repeat_interleave(n, 0), b.repeat_interleave(n, 0)) for g, b in film]
        x = torch.randn(B * n, self.head.H, self.head.K, generator=generator, device=ctx.device)
        for i in range(steps):
            tau = torch.full((B * n,), i / steps, device=ctx.device)
            x = x + self.head(x, tau, ctx, ctx_mask, film) / steps
        x = x.clamp(-1, 1) * action_mask.repeat_interleave(n, 0)[:, None, :]
        return x.view(B, n, self.head.H, self.head.K)
