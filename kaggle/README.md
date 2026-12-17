# Running on Kaggle

Every job is the same three cells in a fresh notebook (GPU T4 x2, Internet on; both need a verified phone number).

```python
# 1. setup. While the repo is private, add a read-only GitHub token as a Kaggle secret named GITHUB_TOKEN
#    (Add-ons -> Secrets). Once the repo is public, clone without the token.
from kaggle_secrets import UserSecretsClient
token = UserSecretsClient().get_secret("GITHUB_TOKEN")
%cd /tmp
!git clone -q https://{token}@github.com/ritwikmohanty/CrossVLA-WM.git
%cd CrossVLA-WM
!pip install -q -e ".[model,sim,test]"
!pip uninstall -y -q torchao   # Kaggle ships torchao 0.10, which peft rejects at LoRA setup; nothing here uses it
!bash kaggle/setup_rendering.sh   # prints which rendering backend works, e.g. "egl: works"
%env MUJOCO_GL=egl
%env PYOPENGL_PLATFORM=egl
```
If the script prints `egl: fails` and `osmesa: works`, set both variables to `osmesa` instead (CPU rendering, much slower; it crashes if TensorFlow is installed, so run `pip uninstall -y tensorflow` first).

```bash
# 2. job (pick one, see below)
```

```bash
# 3. keep the outputs: only /kaggle/working is saved with the notebook version (the repo lives in /tmp)
!cp -r results /kaggle/working/ 2>/dev/null; cp -r runs /kaggle/working/ 2>/dev/null; true
```

Simulators render headless with the backend set in cell 1. If LIBERO asks about a dataset path on first import, the `printf 'N\n' |` prefix answers it (the probe answers it itself).

## Jobs

| Job | Cell 2 | Output |
|---|---|---|
| Probe | `!python scripts/probe.py --out results` | `results/probe.json`, `results/probe_frames.png` |

## Feature cache (one background run, both robots)

Make a new notebook with the same settings (GPU T4 x2, Internet on, `GITHUB_TOKEN` secret ticked under Add-ons → Secrets) and two cells: cell 1 from above (the rendering lines can be left out), then

```bash
!CUDA_VISIBLE_DEVICES=0 python scripts/cache_features.py --robot configs/robots/franka_libero.yaml --out /tmp/cache > /kaggle/working/cache_libero.log 2>&1 & CUDA_VISIBLE_DEVICES=1 python scripts/cache_features.py --robot configs/robots/sawyer_metaworld.yaml --out /tmp/cache > /kaggle/working/cache_metaworld.log 2>&1 & wait; tail -n 3 /kaggle/working/cache_*.log; tar -cf /kaggle/working/cache.tar -C /tmp cache && ls -lh /kaggle/working
```

Then **Save Version → Save & Run All (Commit)**. It runs in the background (the browser can be closed). The cache is a few thousand small files, which Kaggle drops when it saves a version's output, so it is saved as one `cache.tar` (about 5 GB). Training notebooks attach it with **Add Input → Your Work → Notebooks**, then unpack it:

```python
!tar -xf $(find -L /kaggle/input -name cache.tar | head -1) -C /tmp
CACHE = "/tmp/cache"
```

## Training

Attach the cache notebook's output and unpack `cache.tar` as above, so `CACHE=/tmp/cache`.

Checks, run interactively first:

| Job | Cell 2 |
|---|---|
| G3 overfit, real backbone | `!python scripts/train.py --config configs/experiments/joint_semantic.yaml --set cache_dir=$CACHE train.steps=300 train.overfit_one_batch=true train.warmup=0 train.lr_head=1e-3 name=g3_overfit` |
| Throughput (200 steps) | `!python scripts/train.py --config configs/experiments/joint_semantic.yaml --set cache_dir=$CACHE train.steps=200 name=throughput` then read `sec_per_step` in `runs/throughput_*/metrics.jsonl` |

The real runs are three background sessions (**Save & Run All (Commit)**), two jobs each, one per T4. Each is a notebook with the cache attached, cell 1 from above (the rendering lines can be left out), and this cell 2 with `A` and `B` filled in from the table:

```bash
%cd /tmp/CrossVLA-WM
!tar -xf $(find -L /kaggle/input -name cache.tar | head -1) -C /tmp
!CUDA_VISIBLE_DEVICES=0 A > /kaggle/working/gpu0.log 2>&1 & CUDA_VISIBLE_DEVICES=1 B > /kaggle/working/gpu1.log 2>&1 & wait; tail -n 3 /kaggle/working/gpu*.log; ls /kaggle/working/runs
```

| Session | A (GPU 0) | B (GPU 1) |
|---|---|---|
| 1. Specialists (E1) | `python scripts/train.py --config configs/experiments/spec_libero.yaml --set cache_dir=/tmp/cache runs_dir=/kaggle/working/runs` | `python scripts/train.py --config configs/experiments/spec_metaworld.yaml --set cache_dir=/tmp/cache runs_dir=/kaggle/working/runs` |
| 2. Joint, semantic vs padded (E2) | `python scripts/train.py --config configs/experiments/joint_semantic.yaml --set cache_dir=/tmp/cache runs_dir=/kaggle/working/runs` | `python scripts/train.py --config configs/experiments/joint_padded.yaml --set cache_dir=/tmp/cache runs_dir=/kaggle/working/runs` |
| 3. Second seed + world models (E6) | `python scripts/train.py --config configs/experiments/joint_semantic.yaml --seed 1 --set cache_dir=/tmp/cache runs_dir=/kaggle/working/runs` | `sh -c "python scripts/train_world_model.py --seed 0 --set cache_dir=/tmp/cache runs_dir=/kaggle/working/runs && python scripts/train_world_model.py --seed 1 --set cache_dir=/tmp/cache runs_dir=/kaggle/working/runs"` |

Each policy run is 20,000 steps at about 0.4 s/step, so a session takes about 2.5 hours. Checkpoints are written every `train.save_every` steps, so a session that hits Kaggle's 12-hour limit still leaves a usable checkpoint. A checkpoint holds only the trained weights (LoRA, FiLM, head) and the normalizers, so the saved output stays small.

## World model

| Job | Cell 2 |
|---|---|
| E6 detached world model + gate G6 | `!python scripts/train_world_model.py --seed 0 --set cache_dir=$CACHE runs_dir=/kaggle/working/runs` (repeat with `--seed 1`) |

`runs/world_model_*/wm_eval.json` holds the cosine error per offset for the model, copy-current and shuffled actions, and `g6_pass`.

## Evaluation

Rollouts need a GPU: on CPU one control step (vision encoder + backbone) takes about 0.7 s, so 200 episodes would take hours. Each evaluation notebook uses cell 1 from above **with** the rendering lines, attaches the runs it evaluates (the training notebooks via **Add Input → Your Work**, or a dataset uploaded from a `runs/` zip; any folder holding a `meta.json` counts as a run), and copies those runs into `/kaggle/working`, because `evaluate.py` writes its results into the run directory and inputs are read-only:

```bash
%cd /tmp/CrossVLA-WM
!mkdir -p /kaggle/working/runs && for m in $(find -L /kaggle/input -name meta.json); do cp -r --update=none $(dirname $m) /kaggle/working/runs/; done; ls /kaggle/working/runs
```

Then run two evaluations at once, one per GPU, in the same pattern as training (`CUDA_VISIBLE_DEVICES=0 A > /kaggle/working/eval0.log 2>&1 & CUDA_VISIBLE_DEVICES=1 B > ... & wait`). A 16 GB Mac works too (`--device mps`, Meta-World only; LIBERO needs Linux).

| Job | Command |
|---|---|
| Meta-World, one checkpoint | `python scripts/evaluate.py --run /kaggle/working/runs/<run> --robot sawyer_metaworld` |
| LIBERO, one checkpoint | `sh -c "printf 'N\\n' \| python scripts/evaluate.py --run /kaggle/working/runs/<run> --robot franka_libero"` |
| Smoke test (2 episodes of task 0) | add `--tasks 0 --num-inits 2`; a later full run redoes that task in full |
| With the world model (surprise logging) | add `--world-model /kaggle/working/runs/<world_model_run>` |
| Split across machines | add `--tasks 0 1 2 3 4` on one and `--tasks 5 6 7 8 9` on the other; finished tasks are skipped on restart |

`joint_padded` runs evaluate Meta-World with `--robot sawyer_metaworld_padded`, without the world model: it was trained on the semantic schema and `check_schema` refuses the padded one.

A LIBERO log ends with two `EGLError: EGL_NOT_INITIALIZED` tracebacks under "Exception ignored in". That is robosuite freeing its render context after EGL has already shut down at exit; the episodes above them are complete.

### Full evaluation: two notebooks, run at the same time

Eight model-robot pairs, 200 episodes each (10 tasks x 20 initial states). Each notebook attaches all three training notebooks as inputs, uses cell 1 with the rendering lines and the copy cell above as cell 2, and runs **Save Version → Save & Run All (Commit)**. Cell 3 runs one chain of evaluations per GPU, then packs only the results, so the output does not carry the checkpoints again.

`crossvla-eval-libero`, cell 3:

```bash
%%bash
cd /tmp/CrossVLA-WM
R=/kaggle/working/runs
WM="--world-model $R/world_model_s0_20261213-141121"
libero() { printf 'N\n' | python scripts/evaluate.py --run $R/$1 --robot franka_libero $WM; }
date
(export CUDA_VISIBLE_DEVICES=0; libero spec_libero_s0_20261212-143726; libero joint_semantic_s0_20261213-103518) > /kaggle/working/eval_gpu0.log 2>&1 &
(export CUDA_VISIBLE_DEVICES=1; libero joint_semantic_s1_20261213-141243; libero joint_padded_s0_20261213-103518) > /kaggle/working/eval_gpu1.log 2>&1 &
wait
date
grep -c "success=" /kaggle/working/eval_gpu*.log
cd /kaggle/working && tar -cf eval_libero.tar runs/*/eval && rm -rf runs && ls -la
```

`crossvla-eval-metaworld`, cell 3:

```bash
%%bash
cd /tmp/CrossVLA-WM
R=/kaggle/working/runs
WM="--world-model $R/world_model_s0_20261213-141121"
metaworld() { python scripts/evaluate.py --run $R/$1 --robot "${@:2}"; }
date
(export CUDA_VISIBLE_DEVICES=0; metaworld spec_metaworld_s0_20261212-143726 sawyer_metaworld $WM; metaworld joint_semantic_s0_20261213-103518 sawyer_metaworld $WM) > /kaggle/working/eval_gpu0.log 2>&1 &
(export CUDA_VISIBLE_DEVICES=1; metaworld joint_semantic_s1_20261213-141243 sawyer_metaworld $WM; metaworld joint_padded_s0_20261213-103518 sawyer_metaworld_padded) > /kaggle/working/eval_gpu1.log 2>&1 &
wait
date
grep -c "success=" /kaggle/working/eval_gpu*.log
cd /kaggle/working && tar -cf eval_metaworld.tar runs/*/eval && rm -rf runs && ls -la
```

Each `grep -c` should print 400 (two runs x 200 episodes). A smaller count means a run stopped early; its log says why.

## Reference: released SmolVLA checkpoints

A ceiling for the success rates above, and a check that the simulators behave: LeRobot's own evaluator runs the released SmolVLA checkpoints (`HuggingFaceVLA/smolvla_libero`, `lerobot/smolvla_metaworld`) on the same tasks. On LIBERO, `--eval.n_episodes=20 --eval.batch_size=10` gives every task initial states 0–19, the same ones our evaluation uses, so the comparison is paired. Meta-World seeds differ from ours, so that row is a reference level only. Cell 1 is the setup cell with the rendering lines, but install `pip install -q "lerobot[libero,metaworld,smolvla]==0.4.4" "mujoco>=3.3,<3.4"` instead of this repo. Cell 2:

```bash
%%bash
cd /tmp/CrossVLA-WM
command -v lerobot-eval > /dev/null || { echo "lerobot-eval missing: the install in cell 1 failed"; exit 1; }
export PYTHONUNBUFFERED=1 OUT=/kaggle/working
export TASKS=reach-v3,button-press-topdown-v3,door-open-v3,drawer-open-v3,drawer-close-v3,window-open-v3,window-close-v3,peg-insert-side-v3,bin-picking-v3,basketball-v3
date
(export CUDA_VISIBLE_DEVICES=0; timeout 80m bash -c 'for t in 0 1 2 3 4 5 6 7 8 9; do printf "N\n" | lerobot-eval --policy.path=HuggingFaceVLA/smolvla_libero --policy.device=cuda --env.type=libero --env.task=libero_spatial --env.task_ids="[$t]" --eval.n_episodes=20 --eval.batch_size=10 --output_dir=$OUT/smolvla_libero/task$t; done') > $OUT/smolvla_libero.log 2>&1 &
(export CUDA_VISIBLE_DEVICES=1; timeout 80m lerobot-eval --policy.path=lerobot/smolvla_metaworld --policy.device=cuda --env.type=metaworld --env.task=$TASKS --env.episode_length=500 --eval.n_episodes=10 --eval.batch_size=10 --rename_map='{"observation.image": "observation.images.camera1"}' --output_dir=$OUT/smolvla_metaworld) > $OUT/smolvla_metaworld.log 2>&1 &
wait
date
grep -h "Traceback\|Error" $OUT/smolvla_*.log | sort | uniq -c | head
python -c "import json, glob; [print(p, json.load(open(p))['overall']['pc_success']) for p in sorted(glob.glob('$OUT/smolvla_*/**/eval_info.json', recursive=True))]"
```

LIBERO runs one task per process: LeRobot builds every task's simulators before the first episode, and all ten tasks at once (100 renderers) ran the session out of memory. Each task still sees initial states 0–19 (ten parallel environments, each reset twice with a stride of ten). The Meta-World checkpoint names its camera `observation.images.camera1`, hence the `--rename_map`. The `timeout` keeps the session under 90 minutes; finished LIBERO tasks keep their `eval_info.json` even if a later one is cut off. In practice `smolvla_libero` took 126 s per episode (it queries the policy at every step), so 80 minutes covers one LIBERO task; Meta-World's 100 episodes took 16 minutes. Copy each run's `eval_info.json` into `results/reference/<run>/` next to a `meta.json` (see the existing ones) and rerun `make_tables.py`. Run it only as a commit: a second install in the same editor session leaves pip half-way through replacing the CUDA libraries (`Ignoring invalid distribution ~vidia-...`), and `lerobot-eval` is never installed.

## Analysis and tables

| Job | Cell 2 |
|---|---|
| E8 surprise | `!python scripts/analyze_surprise.py --run /kaggle/working/runs/<run> --robot sawyer_metaworld --world-model /kaggle/working/runs/<world_model_run> --cache $CACHE` |

Then download each run directory **without** `checkpoint.pt` into `results/runs/` in the repo, and run locally:

```bash
python scripts/make_tables.py --readme README.md
```

## Round 2: conditioning, more seeds, a longer joint run

Inputs come from two private Kaggle datasets uploaded once from a Mac (uploads cost no GPU quota):

| Dataset | Upload | Holds |
|---|---|---|
| `crossvla-cache` | the cache notebook's output zip | `cache.tar` (feature cache, about 5 GB); Kaggle may unpack it, and `kaggle/unpack_cache.sh` accepts either |
| `crossvla-runs` (any name works; cells find runs by name) | `crossvla-runs.zip` | the round-1 checkpoints and `world_model_s0_20261213-141121` |

### GPU session 1: conditioning ablation (E3) and extra seeds

Settings: **GPU T4 x2**, Internet on, `GITHUB_TOKEN` ticked, `crossvla-cache` and `crossvla-runs` attached. Cell 1 is the setup cell with the rendering lines (LIBERO evaluation needs EGL). Cell 2 trains two runs per GPU, then evaluates them on LIBERO with surprise logging; Meta-World evaluation is GPU session 3.

```bash
%%bash
cd /tmp/CrossVLA-WM
bash kaggle/unpack_cache.sh /kaggle/input /tmp || exit 1
WM=$(dirname "$(find -L /kaggle/input -path "*world_model_s0_20261213-141121*" -name meta.json | head -1)")
[ -e "$WM/checkpoint.pt" ] || { echo "world model missing: attach crossvla-runs"; exit 1; }
O=/kaggle/working/runs
train() { python scripts/train.py --config configs/experiments/$1.yaml --seed $2 --set cache_dir=/tmp/cache runs_dir=$O; }
libero() { printf 'N\n' | python scripts/evaluate.py --run $(ls -d $O/$1_s$2_* | tail -1) --robot franka_libero --world-model $WM; }
date
(export CUDA_VISIBLE_DEVICES=0; train joint_none 0 && train joint_token 0; libero joint_none 0; libero joint_token 0) > /kaggle/working/gpu0.log 2>&1 &
(export CUDA_VISIBLE_DEVICES=1; train joint_semantic 2 && train joint_padded 1; libero joint_semantic 2; libero joint_padded 1) > /kaggle/working/gpu1.log 2>&1 &
wait
date
grep -c "success=" /kaggle/working/gpu*.log
ls $O
```

Expected: about 8 hours (two 2.7-hour trainings and two LIBERO evaluations per GPU), and `grep -c` prints 400 per log. The output keeps the checkpoints, which GPU session 3 attaches. A `%%bash` cell prints nothing to the Kaggle log until it ends, so this one is silent for the whole 8 hours; session 2 streams instead.

### GPU session 2: world-model auxiliary loss (H7), 40,000 steps (H1), second specialist seeds

Settings and inputs as in session 1. Cell 1 is the setup cell with the rendering lines; cell 2 is one line:

```python
!bash kaggle/session2.sh
```

GPU 0 trains `joint_semantic_40k` (5.4 h), evaluates it on LIBERO, then trains `spec_metaworld` seed 1. GPU 1 trains `joint_wm_aux`, then `spec_libero` seed 1, and evaluates both on LIBERO. About 9.5 hours. Run with `!`, the log gets a line per GPU every 15 minutes (the latest training step or episode), so a stalled job shows within the quarter hour. At the end `grep -c` prints 200 for `gpu0.log` and 400 for `gpu1.log`.

### GPU session 3: Meta-World evaluation of the new runs

Settings: **GPU T4 x2**, Internet on, `GITHUB_TOKEN` ticked. Inputs: `crossvla-runs1` (for the world model) and the outputs of GPU sessions 1 and 2 (**Add Input → Your Work → Notebooks**). Cell 1 is the setup cell with the rendering lines. `kaggle/evaluate_metaworld.sh` finds every attached run with a Meta-World robot and no Meta-World results yet, and splits them over the two GPUs; round-1 runs and `spec_libero` runs are skipped.

```bash
%%bash
cd /tmp/CrossVLA-WM
WM=$(dirname $(find -L /kaggle/input -path "*world_model_s0_20261213-141121*" -name meta.json | head -1))
date
bash kaggle/evaluate_metaworld.sh /kaggle/input $WM /kaggle/working/runs
date
grep -c "success=" /kaggle/working/metaworld_gpu*.log
cd /kaggle/working && tar -cf eval_metaworld_round2.tar runs/*/eval && rm -rf runs && ls -la
```

The first lines of output list the evaluations it will run. Each takes about 40 minutes for a joint model and about 20 for the Meta-World specialist (round-1 result times), so the seven runs (four from session 1, `joint_semantic_40k`, `joint_wm_aux` and `spec_metaworld` seed 1 from session 2) take about 2.5 hours. `grep -c` prints 200 per run on that GPU. The run that produced the committed results also re-evaluated four round-1 runs (about 1.5 hours more), because the attached copies of those runs carried no Meta-World results; those repeats are kept in `results/repeats` as a measure of rerun noise.

Meta-World does not run on Kaggle CPU sessions in practice. Their software renderer crashed whenever TensorFlow, preinstalled on some images, was loaded in the same process; without TensorFlow it works, but two 500-step episodes took 8 min 44 s on 4 cores, so 200 episodes would not fit a 12-hour session.

### GPU session 4: Sawyer-heavy mixing (E5) and second seeds of the conditioning variants (H4)

Settings and inputs as in session 1 (`crossvla-cache1` and `crossvla-runs1`). Cell 1 is the setup cell with the rendering lines; cell 2 is one line:

```python
!bash kaggle/session4.sh
```

GPU 0 runs `joint_sawyer80` seed 0, then `joint_none` seed 1; GPU 1 runs `joint_sawyer80` seed 1, then `joint_token` seed 1. Each run trains, then is evaluated on LIBERO and on Meta-World, so no separate evaluation session follows. About 9.5 hours. The log gets a line per GPU every 15 minutes; at the end `grep -c` prints 800 for each GPU log (two runs × 400 episodes).
