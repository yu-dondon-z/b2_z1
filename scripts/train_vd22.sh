#!/usr/bin/env bash
set -euo pipefail
vd22_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
vd22_stage="${1:-}"
vd22_run_stem="${vd22_stage//-/_}"
case "$vd22_stage" in
  gait) vd22_task=Gait; vd22_iterations=6000 ;;
  arm) vd22_task=Arm; vd22_iterations=4000 ;;
  arm-soft-descent) vd22_task=ArmSoftDescent; vd22_iterations=4000 ;;
  arm-reward-lite) vd22_task=ArmRewardLite; vd22_iterations=4000 ;;
  arm-mix25|arm-mix50|arm-mix75) vd22_task="ArmMix${vd22_stage#arm-mix}"; vd22_iterations=4000 ;;
  arm-mix25-xy) vd22_task=ArmMix25XY; vd22_iterations=4000 ;;
  arm-mix25-xy20) vd22_task=ArmMix25XY20; vd22_iterations=4000 ;;
  arm-hold-xy20) vd22_task=ArmHoldXY20; vd22_iterations=4000 ;;
  arm-small-xy20) vd22_task=ArmSmallXY20; vd22_iterations=4000 ;;
  mid25|full25|full50|full75) vd22_task="${vd22_stage^}"; vd22_iterations=4000 ;;
  track) vd22_task=Track; vd22_iterations=6000 ;;
  track-only) vd22_task=TrackOnly; vd22_iterations=6000 ;;
  track-rear-fov) vd22_task=TrackRearFov; vd22_iterations=6000 ;;
  *) echo 'Usage: bash scripts/train_vd22.sh {gait|arm|arm-soft-descent|arm-reward-lite|arm-mix25|arm-mix25-xy|arm-mix25-xy20|arm-hold-xy20|arm-mix50|arm-mix75|track|track-only|track-rear-fov} [--vd22-from checkpoint | --resume ...] [extra options]' >&2; exit 2 ;;
esac
shift
vd22_explicit_load=false
for vd22_arg in "$@"; do
    if [[ "$vd22_arg" == --resume || "$vd22_arg" == --vd22-from || "$vd22_arg" == --vd22-from=* ]]; then
        vd22_explicit_load=true
    fi
done
vd22_source=()
if [[ "$vd22_explicit_load" == false ]]; then
    case "$vd22_stage" in
        gait)
            vd22_source=(--vd22-from "$vd22_root/logs/rsl_rl/b2_z1_vd20_alignment_amp/2026-11-18_13-53-31_vd20_alignment_long_20261118/model_1000.pt") ;;
        arm-small-xy20)
            vd22_source=(--vd22-from "$vd22_root/logs/rsl_rl/b2_z1_vd22_staged_amp/2026-11-19_20-24-08_vd22_arm_hold_xy20_long/model_500.pt") ;;
        arm-soft-descent|arm-reward-lite|arm-mix25|arm-mix25-xy|arm-mix25-xy20|arm-hold-xy20)
            vd22_source=(--vd22-from "$vd22_root/logs/rsl_rl/b2_z1_vd22_staged_amp/2026-11-19_09-25-54_vd22_arm_long/model_750.pt")
            if [[ ! -f "${vd22_source[1]}" ]]; then
                echo 'Reviewed arm model_750.pt not found. Pass its actual path with --vd22-from.' >&2
                exit 2
            fi ;;
        *) echo 'Pass --vd22-from with the reviewed previous-stage checkpoint, or --resume for this stage.' >&2; exit 2 ;;
    esac
fi
vd22_cache="$(mktemp -d "${VD22_CACHE_ROOT:-/dev/shm}/vd22_train_XXXXXXXX")"
mkdir -p "$vd22_cache/cache" "$vd22_cache/tmp" "$vd22_cache/assets" "$vd22_cache/mpl"
export PYTHONPATH="$vd22_root/source/b2_z1${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export XDG_CACHE_HOME="$vd22_cache/cache" TMPDIR="$vd22_cache/tmp" MPLCONFIGDIR="$vd22_cache/mpl"
export VD13_ASSET_CACHE="$vd22_cache/assets" VD10_ASSET_CACHE="$vd22_cache/unused_vd10"
cd "$vd22_root"
exec "${VD22_PYTHON:-/home/dong/anaconda3/envs/env_isaaclab/bin/python}" scripts/rsl_rl/train.py \
    --task "Unitree-b2z1-VD22-$vd22_task" --headless --num_envs 256 --max_iterations "$vd22_iterations" \
    --experiment_name b2_z1_vd22_staged_amp --run_name "vd22_${vd22_run_stem}_long" \
    --load_run ".*_vd22_${vd22_run_stem}_long.*" --checkpoint 'model_[0-9]+\.pt$' \
    --logger tensorboard --keep-last-checkpoints 0 --log-root "$vd22_root/logs/rsl_rl" \
    '--kit_args=--/persistent/isaac/asset_root/cloud=/home/dong/isaacsim_assets/Assets/Isaac/4.5' \
    agent.save_interval=250 "${vd22_source[@]}" "$@"
