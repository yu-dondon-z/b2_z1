#!/usr/bin/env bash
set -euo pipefail
vd15_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
vd15_source="$vd15_root/test_ckpt/b2_z1_vd14_posture_amp/2026-11-16_10-41-45_vd14_posture_long_20261116/model_5999.pt"
vd15_load=(--vd15-from "$vd15_source")
for vd15_arg in "$@"; do
    if [[ "$vd15_arg" == --resume || "$vd15_arg" == --vd15-from || "$vd15_arg" == --vd15-from=* ]]; then
        vd15_load=()
    fi
done
vd15_cache="$(mktemp -d "${VD15_CACHE_ROOT:-/dev/shm}/vd15_train_XXXXXXXX")"
mkdir -p "$vd15_cache/cache" "$vd15_cache/tmp" "$vd15_cache/assets" "$vd15_cache/mpl"
export PYTHONPATH="$vd15_root/source/b2_z1${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export XDG_CACHE_HOME="$vd15_cache/cache" TMPDIR="$vd15_cache/tmp" MPLCONFIGDIR="$vd15_cache/mpl"
export VD13_ASSET_CACHE="$vd15_cache/assets" VD10_ASSET_CACHE="$vd15_cache/unused_vd10"
cd "$vd15_root"
exec "${VD15_PYTHON:-/home/dong/anaconda3/envs/env_isaaclab/bin/python}" scripts/rsl_rl/train.py \
    --task Unitree-b2z1-VD15-Velocity --headless --num_envs 256 --max_iterations 8000 \
    --experiment_name b2_z1_vd15_swing_rhythm_amp --run_name vd15_swing_rhythm_long \
    --logger tensorboard --keep-last-checkpoints 0 --log-root "$vd15_root/logs/rsl_rl" \
    '--kit_args=--/persistent/isaac/asset_root/cloud=/home/dong/isaacsim_assets/Assets/Isaac/4.5' \
    agent.save_interval=100 "${vd15_load[@]}" "$@"
