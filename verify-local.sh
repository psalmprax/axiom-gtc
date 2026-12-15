#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
for cmd in cmake c++ python3; do command -v "$cmd" >/dev/null || { echo "Missing $cmd" >&2; exit 1; }; done
build=$(mktemp -d)
trap 'rm -rf -- "$build"' EXIT
cmake -S native -B "$build/release" -DCMAKE_BUILD_TYPE=Release
cmake --build "$build/release" --parallel 2
ctest --test-dir "$build/release" --output-on-failure
cmake --install "$build/release" --prefix "$build/install"
test -f "$build/install/include/gtc.h"
find "$build/install" -name libaxiom_gtc_native.so -type f | grep -q .
GTC_NATIVE_LIBRARY="$build/release/libaxiom_gtc_native.so" PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 -m axiom_gtc.demo
cmake -S native -B "$build/sanitized" -DCMAKE_BUILD_TYPE=Debug -DGTC_SANITIZE=ON
cmake --build "$build/sanitized" --parallel 2
ctest --test-dir "$build/sanitized" --output-on-failure
