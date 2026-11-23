#!/usr/bin/env bash
set -euo pipefail
vd19_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
vd19_source="$vd19_root/logs/rsl_rl/b2_z1_vd14_posture_amp/2026-11-16_10-41-45_vd14_posture_long_20261116/model_5999.pt"
vd19_load=(--vd19-from "$vd19_source")
for vd19_arg in "$@"; do
    if [[ "$vd19_arg" == --resume || "$vd19_arg" == --vd19-from || "$vd19_arg" == --vd19-from=* ]]; then
        vd19_load=()
    fi
done
vd19_cache="$(mktemp -d "${VD19_CACHE_ROOT:-/dev/shm}/vd19_train_XXXXXXXX")"
mkdir -p "$vd19_cache/cache" "$vd19_cache/tmp" "$vd19_cache/assets" "$vd19_cache/mpl"
export PYTHONPATH="$vd19_root/source/b2_z1${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export XDG_CACHE_HOME="$vd19_cache/cache" TMPDIR="$vd19_cache/tmp" MPLCONFIGDIR="$vd19_cache/mpl"
export VD13_ASSET_CACHE="$vd19_cache/assets" VD10_ASSET_CACHE="$vd19_cache/unused_vd10"
cd "$vd19_root"
exec "${VD19_PYTHON:-/home/dong/anaconda3/envs/env_isaaclab/bin/python}" scripts/rsl_rl/train.py \
    --task Unitree-b2z1-VD19-Velocity --headless --num_envs 256 --max_iterations 10000 \
    --experiment_name b2_z1_vd19_clearance_heading_amp --run_name vd19_from_vd14_long \
    --logger tensorboard --keep-last-checkpoints 0 --log-root "$vd19_root/logs/rsl_rl" \
    '--kit_args=--/persistent/isaac/asset_root/cloud=/home/dong/isaacsim_assets/Assets/Isaac/4.5' \
    agent.save_interval=250 "${vd19_load[@]}" "$@"
