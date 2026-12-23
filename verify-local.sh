#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
for cmd in cmake c++ python3; do command -v "$cmd" >/dev/null || { echo "Missing $cmd" >&2; exit 1; }; done
build=$(mktemp -d)
trap 'rm -rf -- "$build"' EXIT

# Report which batch kernels this host can execute. Without AVX-512F/DQ the
# release build also runs the scalar batch code, so the scalar/vector
# comparison below degenerates to scalar/scalar; the exact oracle still runs.
if grep -qw avx512f /proc/cpuinfo 2>/dev/null && grep -qw avx512dq /proc/cpuinfo 2>/dev/null; then
  if grep -qw avx512vl /proc/cpuinfo; then simd="AVX-512F/DQ/VL"; else simd="AVX-512F/DQ (no VL: 4-lane kernel inactive)"; fi
  echo "verify-local: batch SIMD available ($simd); scalar/vector comparison is active"
else
  echo "verify-local: AVX-512F/DQ unavailable; both builds run scalar batch code, validators check the exact oracle only"
fi

cmake -S native -B "$build/release" -DCMAKE_BUILD_TYPE=Release
cmake --build "$build/release" --parallel 2
ctest --test-dir "$build/release" --output-on-failure
cmake --install "$build/release" --prefix "$build/install"
test -f "$build/install/include/gtc.h"
find "$build/install" -name libaxiom_gtc_native.so -type f | grep -q .
release="$build/release/libaxiom_gtc_native.so"
GTC_NATIVE_LIBRARY="$release" PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 -m axiom_gtc.demo

# Scalar reference: identical sources with every AVX-512 batch and int32
# chain path compiled out. The full suite must pass unchanged, and the exact
# validators must agree between scalar (old) and release (new) for every batch
# lane count 1..128, both int32 paths, and all arithmetic rejections.
cmake -S native -B "$build/scalar" -DCMAKE_BUILD_TYPE=Release -DGTC_DISABLE_BATCH_SIMD=ON
cmake --build "$build/scalar" --parallel 2
ctest --test-dir "$build/scalar" --output-on-failure
scalar="$build/scalar/libaxiom_gtc_native.so"
GTC_NATIVE_LIBRARY="$scalar" PYTHONPATH=src python3 -m unittest discover -s tests
python3 benchmarks/csr_chain_mixed_validate.py "$scalar" "$release"
python3 benchmarks/csr_chain_compact_i32_validate.py "$scalar" "$release"

cmake -S native -B "$build/sanitized" -DCMAKE_BUILD_TYPE=Debug -DGTC_SANITIZE=ON
cmake --build "$build/sanitized" --parallel 2
ctest --test-dir "$build/sanitized" --output-on-failure

# Run the batch kernels themselves under ASan/UBSan through Python. The ASan
# runtime must be preloaded, together with libstdc++ so its __cxa_throw
# interceptor resolves before the library's ordinary error-path exceptions.
sanitized="$build/sanitized/libaxiom_gtc_native.so"
asan_preload="$(c++ -print-file-name=libasan.so) $(c++ -print-file-name=libstdc++.so)"
sanitize() {
  env LD_PRELOAD="$asan_preload" ASAN_OPTIONS=detect_leaks=0:abort_on_error=1 \
      UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 "$@"
}
sanitize env GTC_NATIVE_LIBRARY="$sanitized" PYTHONPATH=src python3 -m unittest discover -s tests -p 'test_csr*.py'
sanitize python3 benchmarks/csr_chain_mixed_validate.py "$sanitized" "$sanitized"
sanitize python3 benchmarks/csr_chain_compact_i32_validate.py "$sanitized" "$sanitized"
