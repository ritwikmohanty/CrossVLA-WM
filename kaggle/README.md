# Running on Kaggle

Every job is the same three cells in a fresh notebook (GPU T4 x2, Internet on; both need a verified phone number).

```python
# 1. setup. While the repo is private, add a read-only GitHub token as a Kaggle secret named GITHUB_TOKEN
#    (Add-ons -> Secrets). Once the repo is public, clone without the token.
from kaggle_secrets import UserSecretsClient
token = UserSecretsClient().get_secret("GITHUB_TOKEN")
!git clone -q https://{token}@github.com/ritwikmohanty/CrossVLA-WM.git
%cd CrossVLA-WM
!pip install -q -e ".[model,sim,test]"
```

```bash
# 2. job (pick one, see below)
```

```bash
# 3. keep the outputs: everything under /kaggle/working is saved with the notebook version
!cp -r results /kaggle/working/ 2>/dev/null; cp -r runs /kaggle/working/ 2>/dev/null; true
```

LIBERO renders headless with `MUJOCO_GL=egl`. If LIBERO asks about a dataset path on first import, the `printf 'N\n' |` prefix answers it.

## Jobs

| Job | Cell 2 | Output |
|---|---|---|
| Probe | `!MUJOCO_GL=egl printf 'N\n' \| python scripts/probe.py --out results` | `results/probe.json`, `results/probe_frames.png` |
| Cache LIBERO features | `!python scripts/cache_features.py --robot configs/robots/franka_libero.yaml --out /kaggle/working/cache` | ~3.3 GB |
| Cache Meta-World features | `!python scripts/cache_features.py --robot configs/robots/sawyer_metaworld.yaml --out /kaggle/working/cache` | ~1.5 GB |

After the two cache jobs, save the notebook output as a Kaggle Dataset named `crossvla-features` and attach it to the training notebooks (it appears under `/kaggle/input/crossvla-features/cache`).

## Training

Attach the `crossvla-features` dataset, then point `cache_dir` at it. `CACHE=/kaggle/input/crossvla-features/cache`.

| Job | Cell 2 |
|---|---|
| G3 overfit, real backbone | `!python scripts/train.py --config configs/experiments/joint_semantic.yaml --set cache_dir=$CACHE train.steps=300 train.overfit_one_batch=true train.warmup=0 train.lr_head=1e-3 name=g3_overfit` |
| Throughput (200 steps) | `!python scripts/train.py --config configs/experiments/joint_semantic.yaml --set cache_dir=$CACHE train.steps=200 name=throughput` then read `sec_per_step` in `runs/throughput_*/metrics.jsonl` |
| Two runs at once, one per T4 | `!CUDA_VISIBLE_DEVICES=0 nohup python scripts/train.py --config configs/experiments/spec_libero.yaml --set cache_dir=$CACHE runs_dir=/kaggle/working/runs > /kaggle/working/a.log 2>&1 &` and the same with `CUDA_VISIBLE_DEVICES=1` for the second config, then `!tail -f /kaggle/working/a.log` |

Checkpoints are written every `train.save_every` steps, so a session that hits Kaggle's 12-hour limit still leaves a usable checkpoint.

## World model

| Job | Cell 2 |
|---|---|
| E6 detached world model + gate G6 | `!python scripts/train_world_model.py --seed 0 --set cache_dir=$CACHE runs_dir=/kaggle/working/runs` (repeat with `--seed 1`) |

`runs/world_model_*/wm_eval.json` holds the cosine error per offset for the model, copy-current and shuffled actions, and `g6_pass`.
