#!/usr/bin/env bash
# Run on a dedicated Linux host, not evidence that the current host is dedicated.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
dest="${1:-build/dedicated-evidence}"
energy="${2:-}"
mkdir -p "$dest"
dest="$(realpath "$dest")"
if test -n "$energy"; then
  test -r "$energy" && test -r "$(dirname "$energy")/max_energy_range_uj" || { echo "Unreadable energy counter" >&2; exit 1; }
fi
{
  date -u +%FT%TZ
  git rev-parse HEAD
  git status --porcelain
  uname -a
  lscpu
  grep -E '^Cpus_allowed_list:|^Mems_allowed_list:' /proc/self/status
  python3 --version
  g++ --version
  pkg-config --modversion gmp 2>/dev/null || true
  pkg-config --modversion flint 2>/dev/null || true
  printf 'energy_counter=%s\n' "${energy:-unavailable}"
  for f in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
    if test -r "$f"; then printf '%s ' "$f"; cat "$f"; fi
  done
} > "$dest/host.txt"
cmake -S native -B "$dest/native" -DCMAKE_BUILD_TYPE=Release
cmake --build "$dest/native" --parallel 2
g++ -std=c++17 -O3 -Wall -Wextra -Wpedantic -Werror -DWITH_FLINT -fPIC -shared benchmarks/direct_scalar.cpp -lflint -lgmpxx -lgmp -o "$dest/direct_scalar.so"
export PYTHONPATH=src
export GITHUB_SHA="$(git rev-parse HEAD)"
python3 benchmarks/compare_scalar_backends.py --library "$dest/native/libaxiom_gtc_native.so" --adapter "$dest/direct_scalar.so" --energy-path "$energy" | tee "$dest/scalar-evidence.jsonl"
python3 benchmarks/calibrate_sparse_workers.py "$dest/native/libaxiom_gtc_native.so" > "$dest/worker-calibration.json"
