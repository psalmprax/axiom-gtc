#!/usr/bin/env bash
# Build the wheel and native library from the same source distribution.
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
python -m build --no-isolation --sdist -o "$tmp"
tar xzf "$tmp"/*.tar.gz -C "$tmp"
cd "$tmp"/axiom_gtc-*/
python -m build --no-isolation --wheel
python -m pip install --no-deps --target "$tmp/pkg" dist/*.whl
cmake -S native -B "$tmp/native" -DCMAKE_BUILD_TYPE=Release
cmake --build "$tmp/native" --parallel 2
ctest --test-dir "$tmp/native" --output-on-failure
cmake --install "$tmp/native" --prefix "$tmp/install"
cd "$tmp"
PYTHONPATH="$tmp/pkg" python - <<'PY'
from axiom_gtc.model_resource import ModelReceipt, select_model
from axiom_gtc.graph_verifier import verify_shared_graph
from pathlib import Path
import ctypes
lib = ctypes.CDLL(str(next(Path("install").rglob("libaxiom_gtc_native.so")).resolve()))
assert lib.gtc_neox_windows
PY
