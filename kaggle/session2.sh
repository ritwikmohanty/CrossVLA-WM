#!/usr/bin/env bash
# Round 2, GPU session 2: the auxiliary world-model run, the 40,000-step joint run and a second seed per
# specialist, then LIBERO evaluation of the three that control the Franka. Meta-World is GPU session 3.
#   !bash kaggle/session2.sh            (notebook cell, from the repo root, after the setup cell)
# Run it with `!`, not in a %%bash cell: a %%bash cell shows nothing until it ends, `!` streams, so the
# progress line printed every 15 minutes reaches the Kaggle log while the session runs.
set -u
inputs=${1:-/kaggle/input} work=${2:-/kaggle/working}
out=$work/runs
bash kaggle/unpack_cache.sh "$inputs" /tmp || exit 1
wm=$(dirname "$(find -L "$inputs" -path "*world_model_s0_20261213-141121*" -name meta.json | head -1)")
[ -e "$wm/checkpoint.pt" ] || { echo "world model missing: attach crossvla-runs"; exit 1; }

train() { python scripts/train.py --config "configs/experiments/$1.yaml" --seed "$2" --set cache_dir=/tmp/cache "runs_dir=$out"; }
libero() { printf 'N\n' | python scripts/evaluate.py --run "$(ls -d "$out/$1_s$2_"* | tail -1)" --robot franka_libero --world-model "$wm"; }
progress() { for g in 0 1; do echo "$(date +%H:%M) gpu$g: $(grep -a -E '^step|success=' "$work/gpu$g.log" | tail -1)"; done; }

# Measured on round-1 T4s: 20,000 steps take about 2.7 h, 200 LIBERO episodes about 1.25 h.
# GPU 0: 5.4 + 1.25 + 2.65 h. GPU 1: 2.8 + 1.25 + 2.7 + 1.25 h. Both under the 12-hour limit.
date
pids=()
(export CUDA_VISIBLE_DEVICES=0; train joint_semantic_40k 0 && libero joint_semantic_40k 0; train spec_metaworld 1) > "$work/gpu0.log" 2>&1 &
pids+=($!)
(export CUDA_VISIBLE_DEVICES=1; train joint_wm_aux 0 && libero joint_wm_aux 0; train spec_libero 1 && libero spec_libero 1) > "$work/gpu1.log" 2>&1 &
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
grep -c "success=" "$work"/gpu*.log  # expect 200 on gpu0, 400 on gpu1
ls "$out"
