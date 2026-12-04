import pytest
import torch

from crossvla.data.dataset import CrossEmbodimentDataset, build_robot_data, collate
from crossvla.model.backbone import TinyBackbone
from conftest import schema


@pytest.fixture
def batch(store):
    data = [build_robot_data(store, schema(r)) for r in ("franka_libero", "sawyer_metaworld")]
    ds = CrossEmbodimentDataset(store, data, "train")
    items = [ds[0], ds[len(ds) - 1]]  # one Franka, one Sawyer
    return collate(items, TinyBackbone().tokenize)


def test_context_shape(batch):
    bb = TinyBackbone()
    ctx, mask = bb.encode(batch)
    assert ctx.shape[0] == 2 and ctx.shape[2] == bb.d_model and mask.shape == ctx.shape[:2]


def test_absent_camera_uses_learned_token(batch):
    bb = TinyBackbone()
    embeds, mask = bb.assemble(batch)
    tokens = batch["img_feats"].shape[2]
    wrist_first = tokens  # second camera slot starts after the first camera's tokens
    torch.testing.assert_close(embeds[1, wrist_first], bb.absent)
    assert mask[1, wrist_first] and not mask[1, wrist_first + 1 : 2 * tokens].any()
    assert mask[0, wrist_first : 2 * tokens].all()


def test_extra_token_appended(batch):
    bb = TinyBackbone()
    base, _ = bb.assemble(batch)
    extra = torch.ones(2, 1, bb.d_model)
    with_extra, mask = bb.assemble(batch, extra)
    assert with_extra.shape[1] == base.shape[1] + 1 and mask[:, -1].all()


def test_state_token_sees_state(batch):
    bb = TinyBackbone()
    a, _ = bb.assemble(batch)
    batch = {**batch, "state": batch["state"] + 1}
    b, _ = bb.assemble(batch)
    assert not torch.equal(a[:, -1], b[:, -1])


@pytest.mark.slow
def test_only_lora_and_new_modules_trainable():
    from crossvla.model.backbone import Backbone

    bb = Backbone(num_lm_layers=2)
    trainable = {n for n, p in bb.named_parameters() if p.requires_grad}
    assert trainable and all("lora_" in n or not n.startswith("lm.") for n in trainable)
    assert len(bb.lm.base_model.model.layers) == 2
