# Decisions

Every deviation from the design spec, with the reason. Newest last.

| Date | Decision | Why |
|---|---|---|
| 2026-12-12 | Plain OmegaConf YAML with `base:` inheritance instead of Hydra | One small loader is easier to read than a framework; experiments only need defaults plus overrides |
| 2026-12-12 | Local run directories (`config.yaml`, `meta.json`, `metrics.jsonl`) instead of W&B | Every table is generated from files committed in `results/runs/`, so results trace to runs without an account |
| 2026-12-12 | Two-day scope: E1, E2, E6 (detached), E8; E0, E3, E4, E5, E7 and S1–S4 moved to the roadmap | Build window of two days on free Kaggle GPUs |
| 2026-12-12 | Cache 16 pooled image tokens per camera (2x2 average pool of SmolVLM2's 8x8 grid) instead of 64; configurable | About 4x less disk for the cache and a 4x shorter image sequence for the T4s |
| 2026-12-12 | Image preprocessing is our own `preprocess()` (resize to 512, scale to [-1, 1]), not the HF processor; no image splitting | One function serves the cache and live control, so train and eval images cannot drift apart |
| 2026-12-12 | Meta-World tasks: 7 easy + 3 medium v3 tasks (reach, button-press-topdown, door-open, drawer-open, drawer-close, window-open, window-close, peg-insert-side, bin-picking, basketball) | Spec 5.7 asks for easy and medium tasks; three of them need the gripper, which is where semantic alignment vs padding should show (H2) |
| 2026-12-12 | Dataset facts read from metadata: LIBERO-Spatial in `HuggingFaceVLA/libero` has 426 demos / 52,970 frames at 10 fps, two 256 px cameras, 8-D state, 7-D action; `lerobot/metaworld_mt50` has 50 demos per task / 47,241 frames for our 10 tasks at 80 fps, one 480 px camera, 4-D state and action | Spec 5.1: values come from dataset metadata, never assumed |
| 2026-12-12 | Image orientation and state layout are matched to the dataset inside the simulator adapters (LIBERO frames rotated 180 degrees, eef quaternion converted to axis-angle), the same transforms LeRobot's own LIBERO processor applies | One place owns the env-to-dataset conversion, and it is checked visually by the probe |
| 2026-12-12 | Gate G2 (replay demos in simulation) replaced by: exact mapper round trip (G1), the probe's gripper-sign trace and side-by-side frames | LeRobot datasets don't store simulator state, so exact replay from a recorded initial state isn't possible |
| 2026-12-12 | MuJoCo pinned to 3.3.x | Meta-World 3.0.0 fails to build its scenes under MuJoCo 4.x |
| 2026-12-12 | World model in detached mode only; its input is the pooled frozen main-camera latent plus canonical state (not the backbone's context), and it owns its robot embedding | Trains on the feature cache alone, with no backbone pass; the auxiliary-loss mode moves to the roadmap |
| 2026-12-12 | The shuffled-action baseline rolls action chunks by one position within the batch | A roll never leaves a sample paired with its own actions, unlike a random permutation |
| 2026-12-12 | Rollouts run on GPU (Kaggle T4, or MPS on a 16 GB Mac), not on Kaggle CPU sessions | Measured on the M1 CPU: about 0.7 s per control step, so 200 Meta-World episodes would take several hours per checkpoint |
| 2026-12-12 | No rollout videos or failure-taxonomy labels in the two-day build | Time; per-step latents and success logs are kept, and videos move to the roadmap |
| 2026-12-12 | Surprise AUROC scores each episode by its mean surprise over the first 4 control steps (32 env steps), not the max over the first half | Failed episodes run longer, so a max over half their length is larger by chance and would show signal that isn't there |
| 2026-12-12 | World-model checkpoints store the schema hashes they were trained under; the controller and surprise analysis refuse other schemas | Its inputs are normalized canonical chunks, so a changed or padded schema would silently produce meaningless surprise |
| 2026-12-12 | Data files are located from their own parquet footers and downloaded before `LeRobotDataset` opens them | `HuggingFaceVLA/libero`'s metadata points episodes at the wrong data files (e.g. episode 1261 → file-055, which holds episodes 137–139; it is in file-308), so lerobot's own download fetched files without the requested episodes. Episode lengths, frame indices and task labels in the metadata do match the data; Meta-World's pointers are all correct |
| 2026-12-12 | Meta-World demo actions are clipped to ±1 before normalization (`action_clip` in the schema) | The probe found demo xyz commands up to ±11 (p99 of y: 10.9), but the simulator clips commands to ±1; unclipped, the percentile normalizer would squeeze the range that has any effect into a small slice of [-1, 1] |
| 2026-12-12 | Dataset revisions pinned to the probed commits: LIBERO 86958911, Meta-World b46a1c18 | Reproducibility; both load through the footer-located files at those commits |
| 2026-12-12 | Gripper convention confirmed by the probe: +1 closes in both datasets, no flip | LIBERO's first demo goes -1 (47 steps), +1 (55), -1 (8); Meta-World's goes -1 then +0.6 |
