#!/usr/bin/env bash
set -euo pipefail
vd20_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
vd20_source="$vd20_root/logs/rsl_rl/b2_z1_vd14_posture_amp/2026-11-16_10-41-45_vd14_posture_long_20261116/model_5999.pt"
vd20_load=(--vd20-from "$vd20_source")
for vd20_arg in "$@"; do
    if [[ "$vd20_arg" == --resume || "$vd20_arg" == --vd20-from || "$vd20_arg" == --vd20-from=* ]]; then
        vd20_load=()
    fi
done
vd20_cache="$(mktemp -d "${VD20_CACHE_ROOT:-/dev/shm}/vd20_train_XXXXXXXX")"
mkdir -p "$vd20_cache/cache" "$vd20_cache/tmp" "$vd20_cache/assets" "$vd20_cache/mpl"
export PYTHONPATH="$vd20_root/source/b2_z1${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export XDG_CACHE_HOME="$vd20_cache/cache" TMPDIR="$vd20_cache/tmp" MPLCONFIGDIR="$vd20_cache/mpl"
export VD13_ASSET_CACHE="$vd20_cache/assets" VD10_ASSET_CACHE="$vd20_cache/unused_vd10"
cd "$vd20_root"
exec "${VD20_PYTHON:-/home/dong/anaconda3/envs/env_isaaclab/bin/python}" scripts/rsl_rl/train.py \
    --task Unitree-b2z1-VD20-Velocity --headless --num_envs 256 --max_iterations 10000 \
    --experiment_name b2_z1_vd20_alignment_amp --run_name vd20_alignment_long \
    --load_run '.*vd20_alignment_long.*' \
    --logger tensorboard --keep-last-checkpoints 0 --log-root "$vd20_root/logs/rsl_rl" \
    '--kit_args=--/persistent/isaac/asset_root/cloud=/home/dong/isaacsim_assets/Assets/Isaac/4.5' \
    agent.save_interval=250 "${vd20_load[@]}" "$@"
