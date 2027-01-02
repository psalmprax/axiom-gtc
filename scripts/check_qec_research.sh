#!/usr/bin/env bash
# Explicit gate: module-level pytest tests are not collected by unittest discover.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 -m pytest -q \
    tests/test_hardware_code_core.py \
    tests/test_hardware_css_geometry.py \
    tests/test_hardware_joint_r11.py \
    tests/test_hardware_posterior.py \
    tests/test_qwp_gtc_r14.py \
    tests/test_exact_logical_mass.py \
    tests/test_qwp_research_oracles.py
build=$(mktemp -d)
trap 'rm -rf -- "$build"' EXIT
cmake -S research/nexus-qec -B "$build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$build" --parallel 2
ctest --test-dir "$build" --output-on-failure --no-tests=error
