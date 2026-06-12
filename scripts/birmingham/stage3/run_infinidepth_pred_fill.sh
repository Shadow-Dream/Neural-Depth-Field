#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/stage3/infinidepth.env.sh
source "${SCRIPT_DIR}/infinidepth.env.sh"

if [[ ! -x "${STAGE3_INFINIDEPTH_PYTHON}" ]]; then
  echo "Missing InfiniDepth python: ${STAGE3_INFINIDEPTH_PYTHON}" >&2
  exit 2
fi
if [[ ! -d "${STAGE3_INFINIDEPTH_REPO}" ]]; then
  echo "Missing InfiniDepth repo: ${STAGE3_INFINIDEPTH_REPO}" >&2
  exit 2
fi
if [[ ! -f "${STAGE3_INFINIDEPTH_PRED_FILL_SCRIPT}" ]]; then
  echo "Missing pred-fill script: ${STAGE3_INFINIDEPTH_PRED_FILL_SCRIPT}" >&2
  exit 2
fi
if [[ ! -f "${STAGE3_INFINIDEPTH_DEPTHSENSOR_CKPT}" ]]; then
  echo "Missing DepthSensor checkpoint: ${STAGE3_INFINIDEPTH_DEPTHSENSOR_CKPT}" >&2
  exit 2
fi

cd "${STAGE3_INFINIDEPTH_REPO}"

exec env \
  -u LD_LIBRARY_PATH \
  -u CONDA_PREFIX \
  -u CONDA_DEFAULT_ENV \
  PYTHONPATH="${STAGE3_INFINIDEPTH_REPO}${PYTHONPATH:+:${PYTHONPATH}}" \
  "${STAGE3_INFINIDEPTH_PYTHON}" \
  "${STAGE3_INFINIDEPTH_PRED_FILL_SCRIPT}" \
  --depth-model-path "${STAGE3_INFINIDEPTH_DEPTHSENSOR_CKPT}" \
  "$@"

