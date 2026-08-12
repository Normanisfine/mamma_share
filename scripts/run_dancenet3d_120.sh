#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MAMMA_REPO="$ROOT/repos/mamma"
PYTHON3_BIN="${PYTHON3:-python3}"
MAMMA_PYTHON_BIN="${MAMMA_PYTHON:-python3}"
# MAMMA's trusted Lightning checkpoint contains OmegaConf metadata. PyTorch
# 2.6+ otherwise defaults torch.load() to weights_only=True and rejects it.
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="${TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD:-1}"
# Keep visualization helpers headless; prevents Tk shutdown crashes in batch runs.
export MPLBACKEND="${MPLBACKEND:-Agg}"

"$PYTHON3_BIN" "$ROOT/scripts/prepare_dancenet3d_120.py"
"$PYTHON3_BIN" "$ROOT/scripts/convert_colmap_to_mamma_calib.py"

for SEQ in AttitudePromenade SalsaTurns; do
  CALIB="$ROOT/data/dancenet3d_120/calib/${SEQ}.yaml"
  CAPTURE="$ROOT/configs/captures/${SEQ}.json"
  if [[ ! -f "$CALIB" ]]; then
    echo "Missing calibration: $CALIB" >&2
    exit 1
  fi
  cd "$MAMMA_REPO"
  "$MAMMA_PYTHON_BIN" -m inference run \
    --cfg "$ROOT/configs/presets/dancenet3d_120.yaml" \
    --capture "$CAPTURE" \
    --out-tag dancenet3d_120 -v
done
