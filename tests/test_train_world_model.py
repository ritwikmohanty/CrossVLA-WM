import json

from crossvla.config import load_config
from crossvla.train_world_model import load_world_model, train_world_model


def test_writes_eval_and_reloads(store, tmp_path):
    cfg = load_config("configs/experiments/world_model.yaml", [
        f"cache_dir={store.root}", f"runs_dir={tmp_path}", "world_model.d=16", "world_model.layers=1",
        "world_model.heads=2", "world_model.d_emb=4", "world_model.steps=5", "world_model.batch_size=8",
        "world_model.eval_batches=2", "train.num_workers=0", "train.device=cpu",
    ])
    run = train_world_model(cfg)
    result = json.loads((run / "wm_eval.json").read_text())
    assert set(result) >= {"model", "copy_current", "shuffled", "g6_pass"}
    assert len(result["model"]) == 3
    wm = load_world_model(run, "cpu")
    assert wm.out.out_features == 32
