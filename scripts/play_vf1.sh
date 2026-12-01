#!/usr/bin/env bash
# Deterministic rollout & visual play for VF1 closed-loop B2 + ROKAE AR5 checkpoints.
set -euo pipefail
vf1_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
vf1_cache="$(mktemp -d "${VF1_CACHE_ROOT:-/dev/shm}/vf1_play_XXXXXXXX")"
mkdir -p "$vf1_cache/cache" "$vf1_cache/tmp" "$vf1_cache/assets" "$vf1_cache/mpl"
export PYTHONPATH="$vf1_root/source/b2_z1${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export XDG_CACHE_HOME="$vf1_cache/cache" TMPDIR="$vf1_cache/tmp" MPLCONFIGDIR="$vf1_cache/mpl"
export VE1_ASSET_CACHE="$vf1_cache/assets"
cd "$vf1_root"
exec "${VF1_PYTHON:-/home/dong/anaconda3/envs/env_isaaclab/bin/python}" -B scripts/diagnostics/play_vf1.py \
    '--kit_args=--/persistent/isaac/asset_root/cloud=/home/dong/isaacsim_assets/Assets/Isaac/4.5' "$@"
