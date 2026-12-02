#!/usr/bin/env bash
set -euo pipefail
vf3_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
vf3_stage="${1:-}"
vf3_run_stem="${vf3_stage//-/_}"
case "$vf3_stage" in
  gait)           vf3_task=Gait;         vf3_iterations=6000 ;;
  arm-auto)       vf3_task=ArmAuto;      vf3_iterations=8000 ;;
  arm-small25)    vf3_task=ArmSmall25;   vf3_iterations=3000 ;;
  arm-mid25)      vf3_task=ArmMid25;     vf3_iterations=3000 ;;
  arm-full25)     vf3_task=ArmFull25;    vf3_iterations=4000 ;;
  arm-full50)     vf3_task=ArmFull50;    vf3_iterations=4000 ;;
  arm-full75)     vf3_task=ArmFull75;    vf3_iterations=4000 ;;
  track)          vf3_task=Track;        vf3_iterations=6000 ;;
  track-stop)     vf3_task=TrackStop;    vf3_iterations=1500 ;;
  track-rear-fov) vf3_task=TrackRearFov; vf3_iterations=6000 ;;
  *)
    echo 'Usage: bash scripts/train_vf3.sh {gait|arm-auto|arm-small25|arm-mid25|arm-full25|arm-full50|arm-full75|track|track-stop|track-rear-fov} [--vf3-from ckpt | --resume ...] [extra options]' >&2
    exit 2 ;;
esac
shift

vf3_explicit_load=false
vf3_is_transfer=false
for vf3_arg in "$@"; do
    if [[ "$vf3_arg" == --resume || "$vf3_arg" == --vf3-from || "$vf3_arg" == --vf3-from=* ]]; then
        vf3_explicit_load=true
    fi
    if [[ "$vf3_arg" == --vf3-from || "$vf3_arg" == --vf3-from=* ]]; then
        vf3_is_transfer=true
    fi
done
if [[ "$vf3_stage" != gait && "$vf3_explicit_load" == false ]]; then
    echo "Stage '$vf3_stage' requires --vf3-from <previous-vf3-or-ve1-ckpt> or --resume." >&2
    exit 2
fi

vf3_transfer_args=()
if [[ "$vf3_is_transfer" == true || "$vf3_stage" != gait ]]; then
    vf3_transfer_args=(
        agent.algorithm.learning_rate=3.0e-5
        agent.algorithm.schedule=fixed
        agent.algorithm.entropy_coef=0.002
    )
fi

vf3_cache="$(mktemp -d "${VF3_CACHE_ROOT:-/dev/shm}/vf3_train_XXXXXXXX")"
mkdir -p "$vf3_cache/cache" "$vf3_cache/tmp" "$vf3_cache/assets" "$vf3_cache/mpl"
export PYTHONPATH="$vf3_root/source/b2_z1${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export XDG_CACHE_HOME="$vf3_cache/cache" TMPDIR="$vf3_cache/tmp" MPLCONFIGDIR="$vf3_cache/mpl"
export VE1_ASSET_CACHE="$vf3_cache/assets"
cd "$vf3_root"
exec "${VF3_PYTHON:-/home/dong/anaconda3/envs/env_isaaclab/bin/python}" scripts/rsl_rl/train.py \
    --task "Unitree-b2ar5-VF3-$vf3_task" --headless --num_envs 256 --max_iterations "$vf3_iterations" \
    --experiment_name b2_ar5_vf3_split_closed_loop_amp --run_name "vf3_${vf3_run_stem}" \
    --load_run ".*_vf3_${vf3_run_stem}.*" --checkpoint 'model_[0-9]+\.pt$' \
    --logger tensorboard --keep-last-checkpoints 0 --log-root "$vf3_root/logs/rsl_rl" \
    '--kit_args=--/persistent/isaac/asset_root/cloud=/home/dong/isaacsim_assets/Assets/Isaac/4.5' \
    agent.save_interval=250 "${vf3_transfer_args[@]}" "$@"
