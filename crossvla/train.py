import json
import math
import random
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

from crossvla.data.cache import FeatureStore
from crossvla.data.dataset import CrossEmbodimentDataset, RobotData, build_robot_data, collate
from crossvla.data.sampler import TemperatureSampler
from crossvla.embodiment.mapper import Mapper
from crossvla.embodiment.normalizer import Normalizer
from crossvla.embodiment.schema import EmbodimentSchema
from crossvla.model.backbone import Backbone, TinyBackbone
from crossvla.model.conditioning import Conditioner
from crossvla.model.flow_head import FlowHead
from crossvla.model.policy import Policy, flow_loss
from crossvla.model.world_model import WorldModel
from crossvla.runlog import RunLog, load_checkpoint

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def resolve_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def build_policy(cfg: DictConfig, d_img: int) -> Policy:
    m = cfg.model
    if m.backbone == "tiny":
        backbone = TinyBackbone(d_model=m.head.d, d_img=d_img)
    else:
        backbone = Backbone(num_lm_layers=m.num_lm_layers, lora_r=m.lora.r, lora_alpha=m.lora.alpha,
                            lora_dropout=m.lora.dropout)
    head = FlowHead(H=cfg.data.H, d=m.head.d, layers=m.head.layers, heads=m.head.heads, d_ctx=backbone.d_model)
    conditioner = Conditioner(m.conditioning, num_robots(cfg), m.d_emb, backbone.d_model, head.film_dims)
    aux = m.get("wm_aux")  # runs trained before the auxiliary mode existed have no such key
    if not aux or not aux.weight:
        return Policy(backbone, head, conditioner)
    world_model = WorldModel(d_img, H=cfg.data.H, d=aux.d, layers=aux.layers, heads=aux.heads,
                             num_robots=num_robots(cfg), d_emb=aux.d_emb, d_in=backbone.d_model)
    return Policy(backbone, head, conditioner, world_model, aux.weight)


def num_robots(cfg: DictConfig) -> int:
    """Size of the robot embedding table: one row per robot id the experiment's schemas declare."""
    return 1 + max(EmbodimentSchema.load(p).robot_id for p in cfg.robots)


def trainable_state(policy: Policy) -> dict:
    names = {n for n, p in policy.named_parameters() if p.requires_grad}
    return {k: v.detach().cpu() for k, v in policy.state_dict().items() if k in names}


def lr_lambda(warmup: int, total: int):
    def f(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(total - warmup, 1)))

    return f


def optimizer(policy: Policy, cfg: DictConfig) -> torch.optim.Optimizer:
    lora = [p for n, p in policy.named_parameters() if p.requires_grad and "lora_" in n]
    rest = [p for n, p in policy.named_parameters() if p.requires_grad and "lora_" not in n]
    groups = [{"params": rest, "lr": cfg.train.lr_head}]
    if lora:
        groups.append({"params": lora, "lr": cfg.train.lr_lora})
    return torch.optim.AdamW(groups, weight_decay=cfg.train.weight_decay)


def clip_gradients(policy: Policy, max_norm: float) -> float:
    """Clips the policy's gradients and returns their norm. An auxiliary world model's own weights are clipped
    on their own: they start random, and sharing one budget would shrink the policy's early steps."""
    is_wm = lambda name: name.startswith("world_model.")  # noqa: E731
    params = [p for n, p in policy.named_parameters() if not is_wm(n)]
    if policy.world_model is not None:
        torch.nn.utils.clip_grad_norm_(policy.world_model.parameters(), max_norm)
    return torch.nn.utils.clip_grad_norm_(params, max_norm).item()


def to_device(batch: dict, device: torch.device) -> dict:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


@torch.no_grad()
def heldout_metrics(policy: Policy, ds: CrossEmbodimentDataset, collate_fn, windows: int, device) -> dict:
    """Per robot, on held-out demos: flow loss, and MSE of one sampled chunk against the demo (normalized space)."""
    policy.eval()
    gen = torch.Generator(device=device).manual_seed(0)
    out, start = {}, 0
    for robot, size in zip(ds.robots, ds.robot_sizes):
        idx = np.linspace(start, start + size - 1, num=min(windows, size)).astype(int).tolist() if size else []
        start += size
        fm, mse, valid_total = 0.0, 0.0, 0
        for chunk in range(0, len(idx), 32):
            batch = to_device(collate_fn([ds[i] for i in idx[chunk : chunk + 32]]), device)
            ctx, ctx_mask, film = policy.encode(batch)
            action, mask, pad = batch["action"], batch["action_mask"], batch["action_pad"]
            noise = torch.randn(action.shape, generator=gen, device=device)
            tau = torch.full((len(action),), 0.5, device=device)
            v = policy.head(0.5 * noise + 0.5 * action, tau, ctx, ctx_mask, film)
            pred = policy.sample(ctx, ctx_mask, film, mask, n=1, generator=gen.manual_seed(chunk))[:, 0]
            valid = (mask[:, None, :] & ~pad[:, :, None]).sum().item()
            fm += flow_loss(v, action - noise, mask, pad).item() * valid
            mse += flow_loss(pred, action, mask, pad).item() * valid
            valid_total += valid
        out[robot.schema.name] = {"flow_loss": fm / max(valid_total, 1), "action_mse": mse / max(valid_total, 1)}
    policy.train()
    return out


def train(cfg: DictConfig) -> Path:
    seed_everything(cfg.seed)
    device = resolve_device(cfg.train.device)
    store = FeatureStore(cfg.cache_dir)
    schemas = [EmbodimentSchema.load(p) for p in cfg.robots]
    robots = [build_robot_data(store, s) for s in schemas]
    train_ds = CrossEmbodimentDataset(store, robots, "train", cfg.data.H, cfg.data.stride)
    held_ds = CrossEmbodimentDataset(store, robots, "heldout", cfg.data.H, cfg.data.stride)

    tokens, d_img = train_ds[0]["img_feats"].shape[-2:]
    if tokens != cfg.model.tokens_per_image:  # evaluation encodes live frames with the config's value
        raise ValueError(f"cache has {tokens} tokens per image but model.tokens_per_image is {cfg.model.tokens_per_image}")
    policy = build_policy(cfg, d_img).to(device)
    collate_fn = partial(collate, tokenize=policy.backbone.tokenize)
    t = cfg.train
    samples = t.steps * t.grad_accum * t.batch_size
    weights = cfg.data.get("mixture_weights")  # configs from before E5 have no such key
    sampler = TemperatureSampler(train_ds.robot_sizes, cfg.data.mixture_alpha, samples, cfg.seed, weights)
    loader = DataLoader(train_ds, t.batch_size, sampler=sampler, collate_fn=collate_fn, num_workers=t.num_workers,
                        pin_memory=device.type == "cuda", drop_last=True)

    revisions = {s.name: {"repo_id": s.data.get("repo_id"), "revision": s.data.get("revision")} for s in schemas}
    run = RunLog.create(Path(cfg.runs_dir), cfg.name, cfg, {
        "dataset_revisions": revisions,
        "schema_hashes": {s.name: s.hash() for s in schemas},
        "device": str(device),
        "trainable_params": sum(p.numel() for p in policy.parameters() if p.requires_grad),
    })

    opt = optimizer(policy, cfg)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(t.warmup, t.steps))
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    batches = iter(loader)
    fixed = next(batches) if t.overfit_one_batch else None

    policy.train()
    clock = time.time()
    for step in range(1, t.steps + 1):
        opt.zero_grad(set_to_none=True)
        terms: dict[str, float] = {}
        for _ in range(t.grad_accum):
            batch = to_device(fixed if fixed is not None else next(batches), device)
            # Overfit mode (gate G3) also fixes noise and tau, so a working pipeline can drive the loss to ~0.
            gen = torch.Generator(device=device).manual_seed(0) if fixed is not None else None
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                out = policy.loss(batch, gen)
            scaler.scale(out["loss"] / t.grad_accum).backward()
            for name, value in out.items():
                terms[name] = terms.get(name, 0.0) + value.item() / t.grad_accum
        loss_sum = terms["loss"]
        scaler.unscale_(opt)
        grad_norm = clip_gradients(policy, t.grad_clip)
        scaler.step(opt)
        scaler.update()
        sched.step()

        if step % t.log_every == 0 or step == 1:
            sec = (time.time() - clock) / (t.log_every if step > 1 else 1)
            extra = {"mixture": sampler.delivered()} if step == 1 else {}
            if "wm" in terms:  # auxiliary mode: log both parts of the loss
                extra |= {"fm": terms["fm"], "wm": terms["wm"]}
            run.log(step, loss=loss_sum, grad_norm=grad_norm, lr=sched.get_last_lr()[0], sec_per_step=sec, **extra)
            print(f"step {step} loss {loss_sum:.4f} {sec:.3f}s/step", flush=True)
            clock = time.time()
        if step % t.save_every == 0 or step == t.steps:
            run.save_checkpoint(checkpoint(policy, robots, cfg, d_img))

    held = heldout_metrics(policy, held_ds, collate_fn, t.heldout_windows, device)
    (run.dir / "heldout.json").write_text(json.dumps(held, indent=2))
    return run.dir


def checkpoint(policy: Policy, robots: list[RobotData], cfg: DictConfig, d_img: int) -> dict:
    return {
        "policy": trainable_state(policy),
        "normalizers": {r.schema.name: {"action": r.action_norm.state_dict(), "state": r.state_norm.state_dict()} for r in robots},
        "schema_hashes": {r.schema.name: r.schema.hash() for r in robots},
        "config": OmegaConf.to_container(cfg, resolve=True),
        "d_img": d_img,
    }


def load_policy(run_dir: Path, device: str = "cpu") -> tuple[Policy, dict[str, RobotData]]:
    """Rebuild a trained policy and its robots. Refuses a robot whose schema changed since training."""
    ckpt = load_checkpoint(run_dir)
    cfg = OmegaConf.create(ckpt["config"])
    robots = {}
    for path in cfg.robots:
        schema = EmbodimentSchema.load(path)
        if ckpt["schema_hashes"].get(schema.name) != schema.hash():
            raise ValueError(f"schema {schema.name} changed since training ({path}); its normalizer would not match")
        norms = ckpt["normalizers"][schema.name]
        robots[schema.name] = RobotData(schema, Mapper(schema), Normalizer.from_state_dict(norms["action"]),
                                        Normalizer.from_state_dict(norms["state"]), episodes=[])
    policy = build_policy(cfg, ckpt["d_img"])
    trained = {n for n, p in policy.named_parameters() if p.requires_grad}
    result = policy.load_state_dict(ckpt["policy"], strict=False)
    if result.unexpected_keys:
        raise ValueError(f"checkpoint has weights the model lacks: {result.unexpected_keys[:5]}")
    if missing := trained & set(result.missing_keys):
        raise ValueError(f"checkpoint is missing trained weights: {sorted(missing)[:5]}")
    return policy.to(device), robots
