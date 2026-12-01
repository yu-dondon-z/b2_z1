#!/usr/bin/env bash
set -euo pipefail
vf1_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
vf1_stage="${1:-}"
vf1_run_stem="${vf1_stage//-/_}"
case "$vf1_stage" in
  gait)           vf1_task=Gait;         vf1_iterations=6000 ;;
  arm-small25)    vf1_task=ArmSmall25;   vf1_iterations=3000 ;;
  arm-mid25)      vf1_task=ArmMid25;     vf1_iterations=3000 ;;
  arm-full25)     vf1_task=ArmFull25;    vf1_iterations=4000 ;;
  arm-full50)     vf1_task=ArmFull50;    vf1_iterations=4000 ;;
  arm-full75)     vf1_task=ArmFull75;    vf1_iterations=4000 ;;
  track)          vf1_task=Track;        vf1_iterations=6000 ;;
  track-rear-fov) vf1_task=TrackRearFov; vf1_iterations=6000 ;;
  *)
    echo 'Usage: bash scripts/train_vf1.sh {gait|arm-small25|arm-mid25|arm-full25|arm-full50|arm-full75|track|track-rear-fov} [--vf1-from ckpt | --resume ...] [extra options]' >&2
    exit 2 ;;
esac
shift

vf1_explicit_load=false
vf1_is_transfer=false
for vf1_arg in "$@"; do
    if [[ "$vf1_arg" == --resume || "$vf1_arg" == --vf1-from || "$vf1_arg" == --vf1-from=* ]]; then
        vf1_explicit_load=true
    fi
    if [[ "$vf1_arg" == --vf1-from || "$vf1_arg" == --vf1-from=* ]]; then
        vf1_is_transfer=true
    fi
done
if [[ "$vf1_stage" != gait && "$vf1_explicit_load" == false ]]; then
    echo "Stage '$vf1_stage' requires --vf1-from <previous-vf1-or-ve1-ckpt> or --resume." >&2
    exit 2
fi

vf1_transfer_args=()
if [[ "$vf1_is_transfer" == true || "$vf1_stage" != gait ]]; then
    vf1_transfer_args=(
        agent.algorithm.learning_rate=3.0e-5
        agent.algorithm.schedule=fixed
        agent.algorithm.entropy_coef=0.002
    )
fi

vf1_cache="$(mktemp -d "${VF1_CACHE_ROOT:-/dev/shm}/vf1_train_XXXXXXXX")"
mkdir -p "$vf1_cache/cache" "$vf1_cache/tmp" "$vf1_cache/assets" "$vf1_cache/mpl"
export PYTHONPATH="$vf1_root/source/b2_z1${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export XDG_CACHE_HOME="$vf1_cache/cache" TMPDIR="$vf1_cache/tmp" MPLCONFIGDIR="$vf1_cache/mpl"
export VE1_ASSET_CACHE="$vf1_cache/assets"
cd "$vf1_root"
exec "${VF1_PYTHON:-/home/dong/anaconda3/envs/env_isaaclab/bin/python}" scripts/rsl_rl/train.py \
    --task "Unitree-b2ar5-VF1-$vf1_task" --headless --num_envs 256 --max_iterations "$vf1_iterations" \
    --experiment_name b2_ar5_vf1_closed_loop_amp --run_name "vf1_${vf1_run_stem}" \
    --load_run ".*_vf1_${vf1_run_stem}.*" --checkpoint 'model_[0-9]+\.pt$' \
    --logger tensorboard --keep-last-checkpoints 0 --log-root "$vf1_root/logs/rsl_rl" \
    '--kit_args=--/persistent/isaac/asset_root/cloud=/home/dong/isaacsim_assets/Assets/Isaac/4.5' \
    agent.save_interval=250 "${vf1_transfer_args[@]}" "$@"
