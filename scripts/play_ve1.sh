#!/usr/bin/env bash
# Deterministic rollout & visual play for VE1 B2 + ROKAE AR5 checkpoints.
set -euo pipefail
ve1_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
ve1_cache="$(mktemp -d "${VE1_CACHE_ROOT:-/dev/shm}/ve1_play_XXXXXXXX")"
mkdir -p "$ve1_cache/cache" "$ve1_cache/tmp" "$ve1_cache/assets" "$ve1_cache/mpl"
export PYTHONPATH="$ve1_root/source/b2_z1${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export XDG_CACHE_HOME="$ve1_cache/cache" TMPDIR="$ve1_cache/tmp" MPLCONFIGDIR="$ve1_cache/mpl"
export VE1_ASSET_CACHE="$ve1_cache/assets"
cd "$ve1_root"
exec "${VE1_PYTHON:-/home/dong/anaconda3/envs/env_isaaclab/bin/python}" -B scripts/diagnostics/play_ve1.py \
    '--kit_args=--/persistent/isaac/asset_root/cloud=/home/dong/isaacsim_assets/Assets/Isaac/4.5' "$@"
