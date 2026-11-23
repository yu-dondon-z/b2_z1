#!/usr/bin/env bash
# Fixed VD16 candidate, local simulation only; no learning/export/hardware.
set -euo pipefail
vd16_play_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
vd16_play_cache="$(mktemp -d /dev/shm/vd16_play_XXXXXXXX)"
mkdir -p "$vd16_play_cache/cache" "$vd16_play_cache/tmp" "$vd16_play_cache/assets" "$vd16_play_cache/mpl"
export PYTHONPATH="$vd16_play_root/source/b2_z1${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export XDG_CACHE_HOME="$vd16_play_cache/cache" TMPDIR="$vd16_play_cache/tmp"
export MPLCONFIGDIR="$vd16_play_cache/mpl" VD13_ASSET_CACHE="$vd16_play_cache/assets"
export VD10_ASSET_CACHE="$vd16_play_cache/unused_vd10"
export VD16_PLAY_RESULT_FILE="$vd16_play_cache/result.json"
cd "$vd16_play_root"
vd16_play_python="${VD16_PYTHON:-/home/dong/anaconda3/envs/env_isaaclab/bin/python}"
vd16_play_exit=0
"$vd16_play_python" -B scripts/diagnostics/play_vd16_checked.py \
  '--kit_args=--/persistent/isaac/asset_root/cloud=/home/dong/isaacsim_assets/Assets/Isaac/4.5' "$@" || vd16_play_exit=$?
if (( vd16_play_exit != 0 )); then exit "$vd16_play_exit"; fi
for vd16_play_arg in "$@"; do
  if [[ "$vd16_play_arg" == --help || "$vd16_play_arg" == -h ]]; then exit 0; fi
done
if [[ ! -s "$VD16_PLAY_RESULT_FILE" ]]; then
  printf '%s\n' 'VD16 Play has no completed result; Kit exit(0) does not imply a pass.' >&2
  exit 1
fi
"$vd16_play_python" -c 'import json, os, sys; result=json.load(open(os.environ["VD16_PLAY_RESULT_FILE"])); sys.exit(result["exit_code"])'
