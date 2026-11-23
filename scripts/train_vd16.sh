#!/usr/bin/env bash
set -euo pipefail
vd16_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
vd16_source="$vd16_root/logs/rsl_rl/b2_z1_vd15_swing_rhythm_amp/2026-11-16_17-15-23_vd15_swing_rhythm_long_20261116/model_7999.pt"
vd16_load=(--vd16-from "$vd16_source")
for vd16_arg in "$@"; do
    if [[ "$vd16_arg" == --resume || "$vd16_arg" == --vd16-from || "$vd16_arg" == --vd16-from=* ]]; then
        vd16_load=()
    fi
done
vd16_cache="$(mktemp -d "${VD16_CACHE_ROOT:-/dev/shm}/vd16_train_XXXXXXXX")"
mkdir -p "$vd16_cache/cache" "$vd16_cache/tmp" "$vd16_cache/assets" "$vd16_cache/mpl"
export PYTHONPATH="$vd16_root/source/b2_z1${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export XDG_CACHE_HOME="$vd16_cache/cache" TMPDIR="$vd16_cache/tmp" MPLCONFIGDIR="$vd16_cache/mpl"
export VD13_ASSET_CACHE="$vd16_cache/assets" VD10_ASSET_CACHE="$vd16_cache/unused_vd10"
cd "$vd16_root"
exec "${VD16_PYTHON:-/home/dong/anaconda3/envs/env_isaaclab/bin/python}" scripts/rsl_rl/train.py \
    --task Unitree-b2z1-VD16-Velocity --headless --num_envs 256 --max_iterations 10000 \
    --experiment_name b2_z1_vd16_load_balance_amp --run_name vd16_load_balance_long \
    --logger tensorboard --keep-last-checkpoints 0 --log-root "$vd16_root/logs/rsl_rl" \
    '--kit_args=--/persistent/isaac/asset_root/cloud=/home/dong/isaacsim_assets/Assets/Isaac/4.5' \
    agent.save_interval=100 "${vd16_load[@]}" "$@"
