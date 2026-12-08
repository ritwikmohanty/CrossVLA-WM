#!/usr/bin/env bash
# Meta-World evaluation of every attached policy run that has none yet, split over two GPUs.
#   bash kaggle/evaluate_metaworld.sh <inputs dir> <world model run> <output runs dir>
# Runs whose config has no Meta-World robot (spec_libero) and runs already evaluated (round 1) are skipped.
# Padded-schema runs evaluate without the world model: it was trained on the semantic schema.
set -u
inputs=$1 world_model=$2 out=$3
logs=$(dirname "$out")
mkdir -p "$out"

jobs=()
for run in $(find -L "$inputs" -name checkpoint.pt -exec dirname {} \; | sort -u); do
  case $(basename "$run") in world_model_*) continue ;; esac
  if grep -q sawyer_metaworld_padded.yaml "$run/config.yaml"; then robot=sawyer_metaworld_padded wm=""
  elif grep -q sawyer_metaworld.yaml "$run/config.yaml"; then robot=sawyer_metaworld wm="--world-model $world_model"
  else continue; fi
  [ -e "$run/eval/$robot/task09.json" ] && continue
  cp -r "$run" "$out/"  # inputs are read-only; results go to <run>/eval
  jobs+=("python scripts/evaluate.py --run $out/$(basename "$run") --robot $robot $wm")
done

printf 'to evaluate:\n'; printf '  %s\n' "${jobs[@]}"
for gpu in 0 1; do
  (
    export CUDA_VISIBLE_DEVICES=$gpu
    for ((i = gpu; i < ${#jobs[@]}; i += 2)); do ${jobs[$i]}; done
  ) > "$logs/metaworld_gpu$gpu.log" 2>&1 &
done
wait
