import math

import torch
from torch import Tensor, nn

from crossvla.embodiment.slots import K as NUM_SLOTS


def sinusoidal(t: Tensor, dim: int) -> Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10_000) * torch.arange(half, device=t.device) / half)
    angles = t[:, None].float() * 1000 * freqs[None]
    return torch.cat([angles.sin(), angles.cos()], dim=-1)


class HeadBlock(nn.Module):
    """Self-attention over chunk steps, cross-attention to the backbone context, MLP. FiLM modulates the input."""

    def __init__(self, d: int, heads: int):
        super().__init__()
        self.norm1, self.norm2, self.norm3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.self_attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, h: Tensor, ctx: Tensor, ctx_pad: Tensor, film: tuple[Tensor, Tensor] | None) -> Tensor:
        x = self.norm1(h)
        if film is not None:
            gamma, beta = film
            x = (1 + gamma[:, None]) * x + beta[:, None]
        h = h + self.self_attn(x, x, x, need_weights=False)[0]
        x = self.norm2(h)
        h = h + self.cross_attn(x, ctx, ctx, key_padding_mask=ctx_pad, need_weights=False)[0]
        return h + self.mlp(self.norm3(h))


class FlowHead(nn.Module):
    """Predicts the flow-matching velocity for a noisy canonical action chunk [B, H, K]."""

    def __init__(self, K: int = NUM_SLOTS, H: int = 16, d: int = 512, layers: int = 6, heads: int = 8, d_ctx: int = 960):
        super().__init__()
        self.K, self.H, self.d = K, H, d
        self.inp = nn.Linear(K, d)
        self.step_emb = nn.Parameter(torch.randn(H, d) * 0.02)
        self.tau_mlp = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.ctx_proj = nn.Linear(d_ctx, d)
        self.blocks = nn.ModuleList(HeadBlock(d, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, K)

    @property
    def film_dims(self) -> list[int]:
        return [self.d] * len(self.blocks)

    def forward(self, x_t: Tensor, tau: Tensor, ctx: Tensor, ctx_mask: Tensor, film: list | None = None) -> Tensor:
        h = self.inp(x_t) + self.step_emb + self.tau_mlp(sinusoidal(tau, self.d))[:, None]
        ctx = self.ctx_proj(ctx)
        for i, block in enumerate(self.blocks):
            h = block(h, ctx, ~ctx_mask, None if film is None else film[i])
        return self.out(self.norm(h))
