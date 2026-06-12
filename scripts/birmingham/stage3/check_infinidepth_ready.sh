#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/stage3/infinidepth.env.sh
source "${SCRIPT_DIR}/infinidepth.env.sh"

cd "${STAGE3_INFINIDEPTH_REPO}"

env \
  -u LD_LIBRARY_PATH \
  -u CONDA_PREFIX \
  -u CONDA_DEFAULT_ENV \
  PYTHONPATH="${STAGE3_INFINIDEPTH_REPO}${PYTHONPATH:+:${PYTHONPATH}}" \
  "${STAGE3_INFINIDEPTH_PYTHON}" - <<'PY'
from pathlib import Path
import torch
import xformers
import open3d
import timm
import tyro
import inference_depth

ckpt = Path("/data/data_jyz/uav/third_party/InfiniDepth/checkpoints/depth/infinidepth_depthsensor.ckpt")
assert ckpt.is_file(), ckpt
print("InfiniDepth ready")
print("python OK")
print("torch", torch.__version__, torch.version.cuda, torch.cuda.is_available())
print("xformers", xformers.__version__)
print("repo import OK")
PY

"${SCRIPT_DIR}/run_infinidepth_pred_fill.sh" --help >/dev/null
echo "pred-fill CLI OK"

