#!/usr/bin/env bash
# Make LightGBM's arm64 wheel find an OpenMP runtime on Apple Silicon.
#
# `brew install libomp` does NOT help when Homebrew is the Intel build running
# under Rosetta (HOMEBREW_PREFIX=/usr/local): it installs an x86_64 dylib that an
# arm64 wheel cannot load. The scikit-learn and PyTorch wheels already ship an
# arm64 libomp, so we reuse one instead of installing anything.
set -euo pipefail

VENV="${1:-.venv}"
SITE="$VENV/lib/python3.11/site-packages"
LGB_LIB="$SITE/lightgbm/lib"
SRC="$SITE/sklearn/.dylibs/libomp.dylib"
[ -f "$SRC" ] || SRC="$SITE/torch/lib/libomp.dylib"

if [ ! -f "$SRC" ]; then
  echo "no arm64 libomp found in $SITE (install scikit-learn or torch first)" >&2
  exit 1
fi
if [ ! -d "$LGB_LIB" ]; then
  echo "lightgbm not installed in $SITE" >&2
  exit 1
fi

cp -n "$SRC" "$LGB_LIB/libomp.dylib" || true
# harmless if the rpath is already present
install_name_tool -add_rpath @loader_path "$LGB_LIB/lib_lightgbm.dylib" 2>/dev/null || true

"$VENV/bin/python" -c "import lightgbm; print('lightgbm', lightgbm.__version__, 'OK')"
