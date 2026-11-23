#!/usr/bin/env bash
# Independent fixed-config run. Do not resume the VD17 standing policy.
set -euo pipefail
vd18_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
vd18_cache="$(mktemp -d "${VD18_CACHE_ROOT:-/dev/shm}/vd18_train_XXXXXXXX")"
mkdir -p "$vd18_cache/cache" "$vd18_cache/tmp" "$vd18_cache/assets" "$vd18_cache/mpl"
export PYTHONPATH="$vd18_root/source/b2_z1${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export XDG_CACHE_HOME="$vd18_cache/cache" TMPDIR="$vd18_cache/tmp" MPLCONFIGDIR="$vd18_cache/mpl"
export VD13_ASSET_CACHE="$vd18_cache/assets" VD10_ASSET_CACHE="$vd18_cache/unused_vd10"
cd "$vd18_root"
exec "${VD18_PYTHON:-/home/dong/anaconda3/envs/env_isaaclab/bin/python}" scripts/rsl_rl/train.py \
    --task Unitree-b2z1-VD18-Velocity --headless --num_envs 256 --max_iterations 20000 \
    --experiment_name b2_z1_vd18_dense_tracking_amp --run_name vd18_dense_tracking_long \
    --logger tensorboard --keep-last-checkpoints 0 --log-root "$vd18_root/logs/rsl_rl" \
    '--kit_args=--/persistent/isaac/asset_root/cloud=/home/dong/isaacsim_assets/Assets/Isaac/4.5' \
    agent.save_interval=500 "$@"
