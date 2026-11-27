#!/usr/bin/env bash
# Visual inspection launcher for VE1 B2 + ROKAE AR5-5_07R-W4C4A2 (right arm).
set -euo pipefail
ve1_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
ve1_urdf_hash="$(sha256sum "$ve1_root/source/b2_z1/b2_z1/assets/b2_z1/b2_ar5_ve1.urdf" | cut -c 1-12)"
ve1_cache="${VE1_ASSET_CACHE_ROOT:-/dev/shm/ve1_ar5_inspect_${ve1_urdf_hash}}"
mkdir -p "$ve1_cache/cache" "$ve1_cache/tmp" "$ve1_cache/assets" "$ve1_cache/mpl"
export PYTHONPATH="$ve1_root/source/b2_z1${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export XDG_CACHE_HOME="$ve1_cache/cache" TMPDIR="$ve1_cache/tmp" MPLCONFIGDIR="$ve1_cache/mpl"
export VE1_ASSET_CACHE="$ve1_cache/assets"
cd "$ve1_root"
ve1_python="${VE1_PYTHON:-/home/dong/anaconda3/envs/env_isaaclab/bin/python}"
exec "$ve1_python" -B scripts/inspect_ve1_ar5.py \
    '--kit_args=--/persistent/isaac/asset_root/cloud=/home/dong/isaacsim_assets/Assets/Isaac/4.5' "$@"
