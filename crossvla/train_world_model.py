import json
from pathlib import Path

import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

from crossvla.data.cache import FeatureStore
from crossvla.data.dataset import CrossEmbodimentDataset, build_robot_data, collate
from crossvla.data.sampler import TemperatureSampler
from crossvla.data.vision import VisionEncoder
from crossvla.embodiment.schema import EmbodimentSchema
from crossvla.model.world_model import WorldModel, evaluate_wm, wm_step
from crossvla.runlog import RunLog, load_checkpoint
from crossvla.train import num_robots, resolve_device, seed_everything, to_device


def with_latent(batch: dict) -> dict:
    """The world model's input latent: the main camera's cached tokens, pooled the same way as its targets."""
    return {**batch, "z_now": VisionEncoder.pooled(batch["img_feats"][:, 0])}


def build_world_model(cfg: DictConfig, D: int, schema_hashes: dict[str, str]) -> WorldModel:
    w = cfg.world_model
    return WorldModel(D, H=cfg.data.H, d=w.d, layers=w.layers, heads=w.heads, num_robots=num_robots(cfg),
                      d_emb=w.d_emb, schema_hashes=schema_hashes)


def train_world_model(cfg: DictConfig) -> Path:
    seed_everything(cfg.seed)
    device = resolve_device(cfg.train.device)
    w = cfg.world_model
    store = FeatureStore(cfg.cache_dir)
    schemas = [EmbodimentSchema.load(p) for p in cfg.robots]
    robots = [build_robot_data(store, s) for s in schemas]
    train_ds = CrossEmbodimentDataset(store, robots, "train", cfg.data.H, cfg.data.stride)
    held_ds = CrossEmbodimentDataset(store, robots, "heldout", cfg.data.H, cfg.data.stride)

    samples = w.steps * w.batch_size
    weights = cfg.data.get("mixture_weights")  # configs from before E5 have no such key
    sampler = TemperatureSampler(train_ds.robot_sizes, cfg.data.mixture_alpha, samples, cfg.seed, weights)
    loader = DataLoader(train_ds, w.batch_size, sampler=sampler, collate_fn=collate, num_workers=cfg.train.num_workers,
                        drop_last=True)
    D = train_ds[0]["future_feats"].shape[-1]
    hashes = {s.name: s.hash() for s in schemas}
    model = build_world_model(cfg, D, hashes).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=w.lr, weight_decay=cfg.train.weight_decay)
    run = RunLog.create(Path(cfg.runs_dir), cfg.name, cfg, {"schema_hashes": hashes})

    for step, batch in enumerate(loader, start=1):
        loss = wm_step(model, opt, with_latent(to_device(batch, device)))
        if step % cfg.train.log_every == 0 or step == 1:
            run.log(step, loss=loss)
            print(f"step {step} wm loss {loss:.4f}", flush=True)

    held = DataLoader(held_ds, w.batch_size, shuffle=True, collate_fn=collate, generator=torch.Generator().manual_seed(0))
    batches = (with_latent(to_device(b, device)) for _, b in zip(range(w.eval_batches), held))
    result = evaluate_wm(model, batches)
    # Gate G6: better than both baselines at every offset.
    result["g6_pass"] = all(m < c and m < s for m, c, s in zip(result["model"], result["copy_current"], result["shuffled"]))
    (run.dir / "wm_eval.json").write_text(json.dumps(result, indent=2))
    run.save_checkpoint({"world_model": model.state_dict(), "config": OmegaConf.to_container(cfg, resolve=True), "D": D,
                         "schema_hashes": hashes})
    return run.dir


def load_world_model(run_dir: Path, device: str = "cpu") -> WorldModel:
    ckpt = load_checkpoint(run_dir)
    model = build_world_model(OmegaConf.create(ckpt["config"]), ckpt["D"], ckpt["schema_hashes"])
    model.load_state_dict(ckpt["world_model"])
    return model.to(device).eval()
