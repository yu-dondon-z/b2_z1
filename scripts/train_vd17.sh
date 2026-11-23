#!/usr/bin/env bash
set -euo pipefail
vd17_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
# Deliberately fresh: neither the degraded VD16 nor an unadapted old-gun actor.
vd17_cache="$(mktemp -d "${VD17_CACHE_ROOT:-/dev/shm}/vd17_train_XXXXXXXX")"
mkdir -p "$vd17_cache/cache" "$vd17_cache/tmp" "$vd17_cache/assets" "$vd17_cache/mpl"
export PYTHONPATH="$vd17_root/source/b2_z1${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export XDG_CACHE_HOME="$vd17_cache/cache" TMPDIR="$vd17_cache/tmp" MPLCONFIGDIR="$vd17_cache/mpl"
export VD13_ASSET_CACHE="$vd17_cache/assets" VD10_ASSET_CACHE="$vd17_cache/unused_vd10"
cd "$vd17_root"
exec "${VD17_PYTHON:-/home/dong/anaconda3/envs/env_isaaclab/bin/python}" scripts/rsl_rl/train.py \
    --task Unitree-b2z1-VD17-Velocity --headless --num_envs 256 --max_iterations 20000 \
    --experiment_name b2_z1_vd17_amp_reference --run_name vd17_amp_reference_long \
    --logger tensorboard --keep-last-checkpoints 0 --log-root "$vd17_root/logs/rsl_rl" \
    '--kit_args=--/persistent/isaac/asset_root/cloud=/home/dong/isaacsim_assets/Assets/Isaac/4.5' \
    agent.save_interval=500 "$@"
