# Decisions

Every deviation from the design spec, with the reason. Newest last.

| Date | Decision | Why |
|---|---|---|
| 2026-12-12 | Plain OmegaConf YAML with `base:` inheritance instead of Hydra | One small loader is easier to read than a framework; experiments only need defaults plus overrides |
| 2026-12-12 | Local run directories (`config.yaml`, `meta.json`, `metrics.jsonl`) instead of W&B | Every table is generated from files committed in `results/runs/`, so results trace to runs without an account |
| 2026-12-12 | Two-day scope: E1, E2, E6 (detached), E8; E0, E3, E4, E5, E7 and S1–S4 moved to the roadmap | Build window of two days on free Kaggle GPUs |
| 2026-12-12 | Cache 16 pooled image tokens per camera (2x2 average pool of SmolVLM2's 8x8 grid) instead of 64; configurable | About 4x less disk for the cache and a 4x shorter image sequence for the T4s |
| 2026-12-12 | Image preprocessing is our own `preprocess()` (resize to 512, scale to [-1, 1]), not the HF processor; no image splitting | One function serves the cache and live control, so train and eval images cannot drift apart |
