#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MAMMA_REPO="$ROOT/repos/mamma"
PYTHON3_BIN="${PYTHON3:-python3}"
MAMMA_PYTHON_BIN="${MAMMA_PYTHON:-python3}"

export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="${TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD:-1}"
export MPLBACKEND="${MPLBACKEND:-Agg}"

"$PYTHON3_BIN" "$ROOT/scripts/prepare_dancenet3d_120.py" \
  --out-root "$ROOT/data/dancenet3d_full" --all-frames
"$PYTHON3_BIN" "$ROOT/scripts/convert_colmap_to_mamma_calib.py" \
  --out-dir "$ROOT/data/dancenet3d_full/calib"

cd "$MAMMA_REPO"
"$MAMMA_PYTHON_BIN" -m inference run \
  --cfg "$ROOT/configs/presets/dancenet3d_full_ap.yaml" \
  --capture "$ROOT/configs/captures/AttitudePromenade_full.json" \
  --out-tag dancenet3d_full -v
"$MAMMA_PYTHON_BIN" -m inference run \
  --cfg "$ROOT/configs/presets/dancenet3d_full_salsa.yaml" \
  --capture "$ROOT/configs/captures/SalsaTurns_full.json" \
  --out-tag dancenet3d_full -v
