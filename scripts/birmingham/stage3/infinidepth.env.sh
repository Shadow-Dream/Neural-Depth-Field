#!/usr/bin/env bash
set -euo pipefail

# Canonical InfiniDepth runtime for Stage 3. Source this file or use
# run_infinidepth_pred_fill.sh; do not guess conda envs in individual sessions.
export STAGE3_UAV_ROOT="${STAGE3_UAV_ROOT:-/data/data_jyz/uav}"
export STAGE3_INFINIDEPTH_REPO="${STAGE3_INFINIDEPTH_REPO:-/data/data_jyz/uav/third_party/InfiniDepth}"
export STAGE3_INFINIDEPTH_PYTHON="${STAGE3_INFINIDEPTH_PYTHON:-/data/clawdex-cityrepair/envs/infinidepth-py310/bin/python}"
export STAGE3_INFINIDEPTH_PRED_FILL_SCRIPT="${STAGE3_INFINIDEPTH_PRED_FILL_SCRIPT:-/data/data_jyz/uav/pipeline_workspace/step01_satellite_completion_infinidepth/code/original_scripts/run_infini_pred_fill_completion.py}"
export STAGE3_INFINIDEPTH_DEPTHSENSOR_CKPT="${STAGE3_INFINIDEPTH_DEPTHSENSOR_CKPT:-/data/data_jyz/uav/third_party/InfiniDepth/checkpoints/depth/infinidepth_depthsensor.ckpt}"

export PYTHONPATH="${STAGE3_INFINIDEPTH_REPO}${PYTHONPATH:+:${PYTHONPATH}}"
