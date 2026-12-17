#!/usr/bin/env bash
set -euo pipefail
model="$1";dest="$2";energy="${3:-}"
mkdir -p "$dest"
for arm in fp32 uniform mixed; do
  args=()
  if test -n "$energy"; then args+=(--energy-path "$energy"); fi
  PYTHONPATH=src python benchmarks/hybrid_resource_probe.py "${args[@]}" --output "$dest/$arm.jsonl" -- python benchmarks/pretrained_mixed.py --model "$model" --arm "$arm" > "$dest/$arm-resource.jsonl"
done
