#!/usr/bin/env bash
# Matched CPU evidence using a new local directory per run.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
: "${GTC_NATIVE_LIBRARY:=$PWD/build/native/libaxiom_gtc_native.so}"
export GTC_NATIVE_LIBRARY
base=${1:-build/workload-validation}
mkdir -p "$base"
mkdir "$base/results"
args=(--path "$base/model" --library "$GTC_NATIVE_LIBRARY")
out=$base/results
for arm in prepare dense packed int8; do
  python benchmarks/billion_sharded.py "${args[@]}" --model-id EleutherAI/pythia-70m \
    --revision a39f36b100fe8a5377810d56c3f4789b9c53ac42 --joint-vocab --vocab-bits 16 \
    --body-precision adaptive --body-atol .0001 --body-rtol .0001 --arm "$arm" | tee "$out/$arm.jsonl"
done
python benchmarks/native_mixed_bundle.py "${args[@]}" | tee "$out/native.jsonl"
for arm in dense packed int8 native dense-windows native-windows; do
  batch=1
  if [[ $arm = *-windows ]]; then batch=4; fi
  python benchmarks/standard_corpus.py "${args[@]}" --sharded --arm "$arm" --threads 2 \
    --batch-size "$batch" --max-tokens 2048 | tee "$out/corpus-$arm.jsonl"
done
python benchmarks/compare_native_corpus.py "$out" "$base/model" | tee "$out/corpus-comparison.jsonl"
python benchmarks/compare_model_receipts.py --path "$base/model" --receipts "$out" --require-corpus | tee "$out/selection.jsonl"
python benchmarks/paired_corpus.py "${args[@]}" | tee "$out/paired.jsonl"
panels=()
if [[ ${RUN_PANELS:-0} = 1 ]]; then
  panels=(--panels)
  python benchmarks/paired_corpus.py "${args[@]}" --panels | tee "$out/panels.jsonl"
fi
for scoring in native both; do
  python benchmarks/paired_corpus.py "${args[@]}" "${panels[@]}" --scoring "$scoring" --offset 98304 | tee "$out/paired-$scoring.jsonl"
done
python benchmarks/pretrained_long_neox.py | tee "$out/pretrained-long.jsonl"
python benchmarks/long_neox.py | tee "$out/long.jsonl"
python benchmarks/full_model_adaptation.py --steps 128 --seeds 4321 4322 4323 | tee "$out/adaptation.jsonl"
python benchmarks/onnx_native_model.py "${args[@]}" | tee "$out/competitive.jsonl"
