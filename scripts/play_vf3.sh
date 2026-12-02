#!/usr/bin/env bash
# Deterministic rollout & visual play for VF3 decoupled leg/arm closed-loop B2 + ROKAE AR5 checkpoints.
set -euo pipefail
vf3_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
vf3_cache="$(mktemp -d "${VF3_CACHE_ROOT:-/dev/shm}/vf3_play_XXXXXXXX")"
mkdir -p "$vf3_cache/cache" "$vf3_cache/tmp" "$vf3_cache/assets" "$vf3_cache/mpl"
export PYTHONPATH="$vf3_root/source/b2_z1${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export XDG_CACHE_HOME="$vf3_cache/cache" TMPDIR="$vf3_cache/tmp" MPLCONFIGDIR="$vf3_cache/mpl"
export VE1_ASSET_CACHE="$vf3_cache/assets"
cd "$vf3_root"
exec "${VF3_PYTHON:-/home/dong/anaconda3/envs/env_isaaclab/bin/python}" -B scripts/diagnostics/play_vf1.py \
    --series vf3 \
    '--kit_args=--/persistent/isaac/asset_root/cloud=/home/dong/isaacsim_assets/Assets/Isaac/4.5' "$@"
