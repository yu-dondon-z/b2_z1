#!/usr/bin/env bash
set -euo pipefail
ve1_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
ve1_stage="${1:-}"
ve1_run_stem="${ve1_stage//-/_}"
case "$ve1_stage" in
  gait)           ve1_task=Gait;         ve1_iterations=6000 ;;
  arm-small25)    ve1_task=ArmSmall25;   ve1_iterations=3000 ;;
  arm-mid25)      ve1_task=ArmMid25;     ve1_iterations=3000 ;;
  arm-full25)     ve1_task=ArmFull25;    ve1_iterations=4000 ;;
  arm-full50)     ve1_task=ArmFull50;    ve1_iterations=4000 ;;
  arm-full75)     ve1_task=ArmFull75;    ve1_iterations=4000 ;;
  track)          ve1_task=Track;        ve1_iterations=6000 ;;
  track-rear-fov) ve1_task=TrackRearFov; ve1_iterations=6000 ;;
  *)
    echo 'Usage: bash scripts/train_ve1.sh {gait|arm-small25|arm-mid25|arm-full25|arm-full50|arm-full75|track|track-rear-fov} [--ve1-from ckpt | --resume ...] [extra options]' >&2
    exit 2 ;;
esac
shift

ve1_explicit_load=false
ve1_is_transfer=false
for ve1_arg in "$@"; do
    if [[ "$ve1_arg" == --resume || "$ve1_arg" == --ve1-from || "$ve1_arg" == --ve1-from=* ]]; then
        ve1_explicit_load=true
    fi
    if [[ "$ve1_arg" == --ve1-from || "$ve1_arg" == --ve1-from=* ]]; then
        ve1_is_transfer=true
    fi
done
if [[ "$ve1_stage" != gait && "$ve1_explicit_load" == false ]]; then
    echo "Stage '$ve1_stage' requires --ve1-from <previous-stage-ckpt> or --resume." >&2
    exit 2
fi

ve1_transfer_args=()
if [[ "$ve1_is_transfer" == true || "$ve1_stage" != gait ]]; then
    # Align VE1 stage transfer / continuation with VD11-VD22's conservative optimizer
    # so both --ve1-from transfers and --resume chunks keep warm-started gait stability
    # and arm noise inside 35 mm rim clearance (explicit "$@" args still override).
    ve1_transfer_args=(
        agent.algorithm.learning_rate=3.0e-5
        agent.algorithm.schedule=fixed
        agent.algorithm.entropy_coef=0.002
    )
fi

ve1_cache="$(mktemp -d "${VE1_CACHE_ROOT:-/dev/shm}/ve1_train_XXXXXXXX")"
mkdir -p "$ve1_cache/cache" "$ve1_cache/tmp" "$ve1_cache/assets" "$ve1_cache/mpl"
export PYTHONPATH="$ve1_root/source/b2_z1${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export XDG_CACHE_HOME="$ve1_cache/cache" TMPDIR="$ve1_cache/tmp" MPLCONFIGDIR="$ve1_cache/mpl"
export VE1_ASSET_CACHE="$ve1_cache/assets"
cd "$ve1_root"
exec "${VE1_PYTHON:-/home/dong/anaconda3/envs/env_isaaclab/bin/python}" scripts/rsl_rl/train.py \
    --task "Unitree-b2ar5-VE1-$ve1_task" --headless --num_envs 256 --max_iterations "$ve1_iterations" \
    --experiment_name b2_ar5_ve1_staged_amp --run_name "ve1_${ve1_run_stem}" \
    --load_run ".*_ve1_${ve1_run_stem}.*" --checkpoint 'model_[0-9]+\.pt$' \
    --logger tensorboard --keep-last-checkpoints 0 --log-root "$ve1_root/logs/rsl_rl" \
    '--kit_args=--/persistent/isaac/asset_root/cloud=/home/dong/isaacsim_assets/Assets/Isaac/4.5' \
    agent.save_interval=250 "${ve1_transfer_args[@]}" "$@"
