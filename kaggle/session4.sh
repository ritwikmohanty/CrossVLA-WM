#!/usr/bin/env bash
# Round 2, GPU session 4: the Sawyer-heavy mix (E5, two seeds) and second seeds of the no-conditioning and
# robot-token models (H4), each trained and then evaluated on LIBERO and Meta-World in the same session.
#   !bash kaggle/session4.sh            (notebook cell, from the repo root, after the setup cell)
# Run it with `!`, not in a %%bash cell, so the progress line printed every 15 minutes reaches the Kaggle log.
set -u
inputs=${1:-/kaggle/input} work=${2:-/kaggle/working} scratch=${3:-/tmp}
out=$work/runs
bash kaggle/unpack_cache.sh "$inputs" "$scratch" || exit 1
wm=$(dirname "$(find -L "$inputs" -path "*world_model_s0_20261213-141121*" -name meta.json | head -1)")
[ -e "$wm/checkpoint.pt" ] || { echo "world model missing: attach crossvla-runs1"; exit 1; }

run_dir() { ls -d "$out/$1_s$2_"* | tail -1; }
train() { python scripts/train.py --config "configs/experiments/$1.yaml" --seed "$2" --set "cache_dir=$scratch/cache" "runs_dir=$out"; }
libero() { printf 'N\n' | python scripts/evaluate.py --run "$(run_dir "$1" "$2")" --robot franka_libero --world-model "$wm"; }
metaworld() { python scripts/evaluate.py --run "$(run_dir "$1" "$2")" --robot sawyer_metaworld --world-model "$wm"; }
both() { train "$1" "$2" && libero "$1" "$2" && metaworld "$1" "$2"; }
progress() { for g in 0 1; do echo "$(date +%H:%M) gpu$g: $(grep -a -E '^step|success=' "$work/gpu$g.log" | tail -1)"; done; }

# Measured on T4s: 20,000 steps about 2.8 h, 200 LIBERO episodes about 1.25 h, 200 Meta-World episodes about
# 40 min for a joint model. Two runs per GPU: about 9.5 h, under the 12-hour limit.
date
pids=()
(export CUDA_VISIBLE_DEVICES=0; both joint_sawyer80 0; both joint_none 1) > "$work/gpu0.log" 2>&1 &
pids+=($!)
(export CUDA_VISIBLE_DEVICES=1; both joint_sawyer80 1; both joint_token 1) > "$work/gpu1.log" 2>&1 &
pids+=($!)

running() { for p in "${pids[@]}"; do kill -0 "$p" 2>/dev/null && return 0; done; return 1; }
minutes=0
while running; do
  sleep 60
  minutes=$((minutes + 1))
  ((minutes % 15)) || progress
done
wait
date
grep -c "success=" "$work"/gpu*.log  # expect 800 on each: two runs x (200 LIBERO + 200 Meta-World)
ls "$out"
