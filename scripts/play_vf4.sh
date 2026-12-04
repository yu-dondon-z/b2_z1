#!/usr/bin/env bash
# Deterministic rollout & visual play for VF4 constant-speed decoupled leg/arm closed-loop B2 + ROKAE AR5 checkpoints.
set -euo pipefail
vf4_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
vf4_cache="$(mktemp -d "${VF4_CACHE_ROOT:-/dev/shm}/vf4_play_XXXXXXXX")"
mkdir -p "$vf4_cache/cache" "$vf4_cache/tmp" "$vf4_cache/assets" "$vf4_cache/mpl"
export PYTHONPATH="$vf4_root/source/b2_z1${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export XDG_CACHE_HOME="$vf4_cache/cache" TMPDIR="$vf4_cache/tmp" MPLCONFIGDIR="$vf4_cache/mpl"
export VE1_ASSET_CACHE="$vf4_cache/assets"
cd "$vf4_root"
exec "${VF4_PYTHON:-/home/dong/anaconda3/envs/env_isaaclab/bin/python}" -B scripts/diagnostics/play_vf1.py \
    --series vf4 --stage speed-track \
    '--kit_args=--/persistent/isaac/asset_root/cloud=/home/dong/isaacsim_assets/Assets/Isaac/4.5' "$@"
