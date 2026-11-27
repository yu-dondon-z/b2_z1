#!/usr/bin/env bash
# One-command launcher for VE1 gated automatic Stage 2 arm progression:
#   arm-mid25 -> arm-full25 -> arm-full50 -> arm-full75
# Resumable after interruption via outputs/ve1_auto_arm_v1/state.json.
set -euo pipefail
ve1_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
ve1_out="$ve1_root/outputs/ve1_auto_arm_v1"
mkdir -p "$ve1_out"
export PYTHONPATH="$ve1_root/source/b2_z1${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd "$ve1_root"
"${VE1_PYTHON:-/home/dong/anaconda3/envs/env_isaaclab/bin/python}" -u \
    scripts/auto_ve1_arm.py "$@" 2>&1 | tee -a "$ve1_out/auto_ve1_arm.log"
