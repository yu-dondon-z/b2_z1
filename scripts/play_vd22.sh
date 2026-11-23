#!/usr/bin/env bash
# Local simulation only; no training, export or robot IO.
set -euo pipefail
vd22_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
vd22_cache="$(mktemp -d "${VD22_CACHE_ROOT:-/dev/shm}/vd22_play_XXXXXXXX")"
mkdir -p "$vd22_cache/cache" "$vd22_cache/tmp" "$vd22_cache/assets" "$vd22_cache/mpl"
export PYTHONPATH="$vd22_root/source/b2_z1${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export XDG_CACHE_HOME="$vd22_cache/cache" TMPDIR="$vd22_cache/tmp" MPLCONFIGDIR="$vd22_cache/mpl"
export VD13_ASSET_CACHE="$vd22_cache/assets" VD10_ASSET_CACHE="$vd22_cache/unused_vd10"
export VD22_PLAY_RESULT_FILE="$vd22_cache/result.json"
cd "$vd22_root"
vd22_python="${VD22_PYTHON:-/home/dong/anaconda3/envs/env_isaaclab/bin/python}"
"$vd22_python" -B scripts/diagnostics/play_vd22_checked.py \
    '--kit_args=--/persistent/isaac/asset_root/cloud=/home/dong/isaacsim_assets/Assets/Isaac/4.5' "$@"
for vd22_arg in "$@"; do
    if [[ "$vd22_arg" == --help || "$vd22_arg" == -h ]]; then exit 0; fi
done
if [[ ! -s "$VD22_PLAY_RESULT_FILE" ]]; then
    echo 'VD22 Play did not produce a completion status.' >&2
    exit 1
fi
"$vd22_python" -B -c 'import json, os, sys; sys.exit(json.load(open(os.environ["VD22_PLAY_RESULT_FILE"]))["exit_code"])'
