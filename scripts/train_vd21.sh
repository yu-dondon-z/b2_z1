#!/usr/bin/env bash
set -euo pipefail
vd21_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
vd21_source="$vd21_root/logs/rsl_rl/b2_z1_vd20_alignment_amp/2026-11-18_13-53-31_vd20_alignment_long_20261118/model_1000.pt"
vd21_load=(--vd21-from "$vd21_source")
for vd21_arg in "$@"; do
    if [[ "$vd21_arg" == --resume || "$vd21_arg" == --vd21-from || "$vd21_arg" == --vd21-from=* ]]; then
        vd21_load=()
    fi
done
vd21_cache="$(mktemp -d "${VD21_CACHE_ROOT:-/dev/shm}/vd21_train_XXXXXXXX")"
mkdir -p "$vd21_cache/cache" "$vd21_cache/tmp" "$vd21_cache/assets" "$vd21_cache/mpl"
export PYTHONPATH="$vd21_root/source/b2_z1${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export XDG_CACHE_HOME="$vd21_cache/cache" TMPDIR="$vd21_cache/tmp" MPLCONFIGDIR="$vd21_cache/mpl"
export VD13_ASSET_CACHE="$vd21_cache/assets" VD10_ASSET_CACHE="$vd21_cache/unused_vd10"
cd "$vd21_root"
exec "${VD21_PYTHON:-/home/dong/anaconda3/envs/env_isaaclab/bin/python}" scripts/rsl_rl/train.py \
    --task Unitree-b2z1-VD21-Velocity --headless --num_envs 256 --max_iterations 10000 \
    --experiment_name b2_z1_vd21_split_velocity_amp --run_name vd21_split_velocity_long \
    --load_run '.*vd21_split_velocity_long.*' \
    --logger tensorboard --keep-last-checkpoints 0 --log-root "$vd21_root/logs/rsl_rl" \
    '--kit_args=--/persistent/isaac/asset_root/cloud=/home/dong/isaacsim_assets/Assets/Isaac/4.5' \
    agent.save_interval=250 "${vd21_load[@]}" "$@"
