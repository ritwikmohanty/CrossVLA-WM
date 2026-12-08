#!/usr/bin/env bash
# Puts the feature cache at <dest>/cache from an attached dataset, and fails loudly if it is missing.
#   bash kaggle/unpack_cache.sh /kaggle/input /tmp
# Kaggle sometimes unpacks an uploaded cache.tar itself, so both a cache.tar and an unpacked cache/ count.
set -eu
inputs=$1 dest=$2

tarball=$(find -L "$inputs" -name cache.tar | head -1)
index=$(find -L "$inputs" -path "*/sawyer_metaworld/index.json" | head -1)
if [ -n "$tarball" ]; then
  tar -xf "$tarball" -C "$dest"
elif [ -n "$index" ]; then
  cp -rL "$(dirname "$(dirname "$index")")" "$dest/cache"
else
  echo "no feature cache under $inputs: attach the crossvla-cache dataset. Attached:" >&2
  find -L "$inputs" -maxdepth 3 >&2
  exit 1
fi

robots=$(ls "$dest"/cache/*/index.json | wc -l)
[ "$robots" -eq 2 ] || { echo "expected 2 robots in $dest/cache, found $robots" >&2; exit 1; }
echo "feature cache ready: $dest/cache ($(du -sh "$dest/cache" | cut -f1))"
