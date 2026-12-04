#!/usr/bin/env bash
set -euo pipefail
vf4_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
vf4_stage="${1:-speed-track}"
vf4_run_stem="${vf4_stage//-/_}"
case "$vf4_stage" in
  speed-track) vf4_task=SpeedTrack; vf4_iterations=1500 ;;
  *)
    echo 'Usage: bash scripts/train_vf4.sh speed-track [--vf4-from ckpt | --resume ...] [extra options]' >&2
    exit 2 ;;
esac
shift || true

vf4_explicit_load=false
for vf4_arg in "$@"; do
    if [[ "$vf4_arg" == --resume || "$vf4_arg" == --vf4-from || "$vf4_arg" == --vf4-from=* ]]; then
        vf4_explicit_load=true
    fi
done
if [[ "$vf4_explicit_load" == false ]]; then
    echo "Stage '$vf4_stage' requires --vf4-from <vf3-or-vf4-ckpt> or --resume." >&2
    exit 2
fi

vf4_cache="$(mktemp -d "${VF4_CACHE_ROOT:-/dev/shm}/vf4_train_XXXXXXXX")"
mkdir -p "$vf4_cache/cache" "$vf4_cache/tmp" "$vf4_cache/assets" "$vf4_cache/mpl"
export PYTHONPATH="$vf4_root/source/b2_z1${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export XDG_CACHE_HOME="$vf4_cache/cache" TMPDIR="$vf4_cache/tmp" MPLCONFIGDIR="$vf4_cache/mpl"
export VE1_ASSET_CACHE="$vf4_cache/assets"
cd "$vf4_root"
exec "${VF4_PYTHON:-/home/dong/anaconda3/envs/env_isaaclab/bin/python}" scripts/rsl_rl/train.py \
    --task "Unitree-b2ar5-VF4-$vf4_task" --headless --num_envs 256 --max_iterations "$vf4_iterations" \
    --experiment_name b2_ar5_vf4_constant_speed_amp --run_name "vf4_${vf4_run_stem}" \
    --load_run ".*_vf4_${vf4_run_stem}.*" --checkpoint 'model_[0-9]+\.pt$' \
    --logger tensorboard --keep-last-checkpoints 0 --log-root "$vf4_root/logs/rsl_rl" \
    '--kit_args=--/persistent/isaac/asset_root/cloud=/home/dong/isaacsim_assets/Assets/Isaac/4.5' \
    agent.save_interval=250 \
    agent.algorithm.learning_rate=3.0e-5 \
    agent.algorithm.schedule=fixed \
    agent.algorithm.entropy_coef=0.002 "$@"
