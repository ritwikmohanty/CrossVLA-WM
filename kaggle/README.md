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
