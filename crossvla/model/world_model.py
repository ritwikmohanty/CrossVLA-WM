import torch
import torch.nn.functional as F
from torch import Tensor, nn

from crossvla.embodiment.slots import K as NUM_SLOTS


class WorldModel(nn.Module):
    """Predicts where the scene's pooled frozen-encoder latent will be after an action chunk, at several offsets.

    Detached mode: inputs are the current frozen latent and canonical state, so it trains on the feature cache
    alone and never touches the policy. Auxiliary mode: the input is the policy's pooled backbone context
    (width d_in), so the loss also trains the backbone. Either way the target encoder is frozen, so the latent
    space cannot collapse.
    """

    def __init__(self, D: int, K: int = NUM_SLOTS, H: int = 16, d: int = 384, layers: int = 4, heads: int = 6,
                 offsets: int = 3, num_robots: int = 2, d_emb: int = 64, schema_hashes: dict[str, str] | None = None,
                 d_in: int | None = None):
        super().__init__()
        self.schema_hashes = schema_hashes  # schemas whose normalized canonical actions it was trained on
        self.z_in = nn.Linear(d_in or D, d)
        self.state_in = nn.Linear(2 * K, d)
        self.action_in = nn.Linear(2 * K, d)
        self.robot = nn.Embedding(num_robots, d_emb)
        self.robot_in = nn.Linear(d_emb, d)
        self.step_emb = nn.Parameter(torch.randn(H, d) * 0.02)
        self.queries = nn.Parameter(torch.randn(offsets, d) * 0.02)  # one learned query per future offset
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out = nn.Linear(d, D)

    def check_schema(self, schema) -> None:
        """Refuse inputs mapped or normalized differently from training, e.g. the padded schema."""
        if self.schema_hashes is not None and self.schema_hashes.get(schema.name) != schema.hash():
            raise ValueError(f"world model was not trained on schema {schema.name} as it is now")

    def predict(self, z_now: Tensor, state: Tensor, chunk: Tensor, action_mask: Tensor, robot_id: Tensor) -> Tensor:
        """z_now [B, d_in], state [B, K], chunk [B, n, H, K] (n candidates) -> unit-norm latents [B, n, offsets, D]."""
        B, n, H, K = chunk.shape
        rep = lambda x: x.repeat_interleave(n, 0)  # noqa: E731
        mask = rep(action_mask.float())
        actions = torch.cat([chunk.reshape(B * n, H, K) * mask[:, None], mask[:, None].expand(-1, H, -1)], dim=-1)
        tokens = torch.cat([
            self.z_in(rep(z_now))[:, None],
            self.state_in(torch.cat([rep(state), mask], dim=-1))[:, None],
            self.robot_in(self.robot(rep(robot_id)))[:, None],
            self.action_in(actions) + self.step_emb,
            self.queries.expand(B * n, -1, -1),
        ], dim=1)
        h = self.encoder(tokens)[:, -len(self.queries):]
        return F.normalize(self.out(h), dim=-1).view(B, n, len(self.queries), -1)


def wm_loss(pred: Tensor, target: Tensor, valid: Tensor) -> Tensor:
    """Mean of 1 - cos over the offsets that fall inside the episode. pred, target [B, offsets, D]."""
    err = 1 - (pred * target).sum(-1)
    return (err * valid).sum() / valid.sum().clamp(min=1)


def copy_current_baseline(z_now: Tensor, offsets: int = 3) -> Tensor:
    """Predicts that nothing changes. A useful world model must beat it."""
    return z_now[:, None].expand(-1, offsets, -1)


def _predict_demo(model: WorldModel, batch: dict, chunk: Tensor) -> Tensor:
    return model.predict(batch["z_now"], batch["state"], chunk[:, None], batch["action_mask"], batch["robot_id"])[:, 0]


def wm_step(model: WorldModel, opt: torch.optim.Optimizer, batch: dict) -> float:
    loss = wm_loss(_predict_demo(model, batch, batch["action"]), batch["future_feats"], batch["future_valid"])
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    return loss.item()


@torch.no_grad()
def evaluate_wm(model: WorldModel, batches) -> dict[str, list[float]]:
    """Cosine error per offset for the model, copy-current, and the model fed another sample's actions
    (rolled by one within the batch). Beating `shuffled` shows the model uses the actions at all."""
    model.eval()
    sums = {"model": 0.0, "copy_current": 0.0, "shuffled": 0.0}
    count = 0.0
    for b in batches:
        target, valid = b["future_feats"], b["future_valid"].float()
        preds = {
            "model": _predict_demo(model, b, b["action"]),
            "copy_current": copy_current_baseline(b["z_now"], target.shape[1]),
            "shuffled": _predict_demo(model, b, b["action"].roll(1, dims=0)),
        }
        for name, pred in preds.items():
            sums[name] = sums[name] + ((1 - (pred * target).sum(-1)) * valid).sum(0)
        count = count + valid.sum(0)
    model.train()
    return {name: (s / count.clamp(min=1)).tolist() for name, s in sums.items()}
