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
assert lib.gtc_neox_create_budget and lib.gtc_corpus_score
from axiom_gtc.fx_roundoff import certify, verify
from axiom_gtc.native_neox import blas_tile_rows
assert blas_tile_rows(10240)==192
PY
# The optional platform wheel builds directly from the unpacked sdist.
cd "$tmp"/axiom_gtc-*/
GTC_BUILD_NATIVE=1 python -m build --no-isolation --wheel -o "$tmp/platform"
python -m pip install --no-deps --target "$tmp/platform-pkg" "$tmp"/platform/*linux*.whl
cd "$tmp"
PYTHONPATH="$tmp/platform-pkg" python - <<'PY'
from axiom_gtc.native_library import bundled_library
from axiom_gtc.native import NativeEngine
from axiom_gtc.corpus_score import CorpusScorer
import numpy as np
library = bundled_library()
assert library.is_relative_to(__import__('pathlib').Path("platform-pkg").resolve())
NativeEngine(library)
loss, best = CorpusScorer(library, 1, threads=1)(np.zeros((1, 2), np.float32), np.array([0], np.int64))
assert best == [0] and abs(loss - np.log(2)) < 1e-10
PY
