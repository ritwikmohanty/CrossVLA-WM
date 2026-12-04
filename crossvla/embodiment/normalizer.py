from dataclasses import dataclass

import torch
from torch import Tensor

MIN_SCALE = 1e-6


@dataclass
class Normalizer:
    """Per-robot, per-slot map of the 1st–99th percentile range onto [-1, 1], clipped. Fit on the train split only."""

    p1: Tensor
    p99: Tensor
    mask: Tensor
    schema_hash: str

    @classmethod
    def fit(cls, canonical_actions: Tensor, mask: Tensor, schema_hash: str) -> "Normalizer":
        q = torch.quantile(canonical_actions.reshape(-1, mask.numel()).float(), torch.tensor([0.01, 0.99]), dim=0)
        return cls(q[0] * mask, q[1] * mask, mask.clone(), schema_hash)

    @property
    def center(self) -> Tensor:
        return (self.p99 + self.p1) / 2

    @property
    def scale(self) -> Tensor:
        half = (self.p99 - self.p1) / 2
        return torch.where(half < MIN_SCALE, torch.ones_like(half), half)  # a constant slot maps to 0, not NaN

    def normalize(self, a: Tensor) -> Tensor:
        out = ((a - self.center.to(a)) / self.scale.to(a)).clamp(-1, 1)
        return out * self.mask.to(a)

    def unnormalize(self, a: Tensor) -> Tensor:
        return (a * self.scale.to(a) + self.center.to(a)) * self.mask.to(a)

    def state_dict(self) -> dict:
        return {"p1": self.p1, "p99": self.p99, "mask": self.mask, "schema_hash": self.schema_hash}

    @classmethod
    def from_state_dict(cls, d: dict) -> "Normalizer":
        return cls(d["p1"], d["p99"], d["mask"], d["schema_hash"])
