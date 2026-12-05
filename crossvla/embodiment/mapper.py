import torch
from torch import Tensor

from crossvla.embodiment.schema import DimSpec, EmbodimentSchema
from crossvla.embodiment.slots import ACTION_SLOTS, STATE_SLOTS


class Mapper:
    """Moves a robot's native vectors in and out of the canonical slot space, as its schema declares."""

    def __init__(self, schema: EmbodimentSchema):
        self.schema = schema
        self.action_slots, self.action_sign = _index(schema.action, ACTION_SLOTS)
        self.state_native, self.state_slots, self.state_sign = _kept(schema.state, STATE_SLOTS)
        self.action_mask = _mask(self.action_slots, len(ACTION_SLOTS))
        self.action_clip = schema.data.get("action_clip")  # the simulator's command bounds, if it clips
        self.state_mask = _mask(self.state_slots, len(STATE_SLOTS))

    def to_canonical(self, a: Tensor) -> Tensor:
        if self.action_clip is not None:  # a command beyond the bounds acts like the bound itself
            a = a.clamp(-self.action_clip, self.action_clip)
        out = a.new_zeros(*a.shape[:-1], len(ACTION_SLOTS))
        out[..., self.action_slots] = a * self.action_sign.to(a)
        return out

    def from_canonical(self, a: Tensor) -> Tensor:
        return a[..., self.action_slots] * self.action_sign.to(a)

    def state_to_canonical(self, s: Tensor) -> tuple[Tensor, Tensor]:
        out = s.new_zeros(*s.shape[:-1], len(STATE_SLOTS))
        out[..., self.state_slots] = s[..., self.state_native] * self.state_sign.to(s)
        return out, self.state_mask


def _index(dims: list[DimSpec], registry: tuple[str, ...]) -> tuple[Tensor, Tensor]:
    slots = torch.tensor([registry.index(d.slot) for d in dims])
    sign = torch.tensor([-1.0 if d.flip else 1.0 for d in dims])
    return slots, sign


def _kept(dims: list[DimSpec], registry: tuple[str, ...]) -> tuple[Tensor, Tensor, Tensor]:
    """Like _index, but skips dims declared `slot: null` (state only)."""
    kept = [(i, registry.index(d.slot), -1.0 if d.flip else 1.0) for i, d in enumerate(dims) if d.slot is not None]
    native, slots, sign = zip(*kept)
    return torch.tensor(native), torch.tensor(slots), torch.tensor(sign)


def _mask(slots: Tensor, k: int) -> Tensor:
    mask = torch.zeros(k, dtype=torch.bool)
    mask[slots] = True
    return mask
