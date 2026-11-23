#!/usr/bin/env bash
# Final VD15 candidate, local simulation only; no learning/export/hardware.
set -euo pipefail
vd15_play_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
vd15_play_cache="$(mktemp -d /dev/shm/vd15_play_XXXXXXXX)"
mkdir -p "$vd15_play_cache/cache" "$vd15_play_cache/tmp" "$vd15_play_cache/assets" "$vd15_play_cache/mpl"
export PYTHONPATH="$vd15_play_root/source/b2_z1${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export XDG_CACHE_HOME="$vd15_play_cache/cache" TMPDIR="$vd15_play_cache/tmp"
export MPLCONFIGDIR="$vd15_play_cache/mpl" VD13_ASSET_CACHE="$vd15_play_cache/assets"
export VD10_ASSET_CACHE="$vd15_play_cache/unused_vd10"
export VD15_PLAY_RESULT_FILE="$vd15_play_cache/result.json"
cd "$vd15_play_root"
vd15_play_python="${VD15_PYTHON:-/home/dong/anaconda3/envs/env_isaaclab/bin/python}"
vd15_play_exit=0
"$vd15_play_python" -B scripts/diagnostics/play_vd15_checked.py \
  '--kit_args=--/persistent/isaac/asset_root/cloud=/home/dong/isaacsim_assets/Assets/Isaac/4.5' "$@" || vd15_play_exit=$?
if (( vd15_play_exit != 0 )); then exit "$vd15_play_exit"; fi
for vd15_play_arg in "$@"; do
  if [[ "$vd15_play_arg" == --help || "$vd15_play_arg" == -h ]]; then exit 0; fi
done
if [[ ! -s "$VD15_PLAY_RESULT_FILE" ]]; then
  printf '%s\n' 'VD15 Play has no completed result; Kit exit(0) does not imply a pass.' >&2
  exit 1
fi
"$vd15_play_python" -c 'import json, os, sys; result=json.load(open(os.environ["VD15_PLAY_RESULT_FILE"])); sys.exit(result["exit_code"])'
