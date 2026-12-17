#!/usr/bin/env bash
# Matched Pythia-1B corpus evidence; 0 evaluates the entire pinned test split.
set -euo pipefail

max_tokens="${1:-256}"
out="${2:-build/pythia-1b-joint-corpus}"
library="${3:-build/native/libaxiom_gtc_native.so}"
export PYTHONPATH="${PYTHONPATH:-src}"
[[ "$max_tokens" =~ ^(0|[2-9]|[1-9][0-9]{1,5}|1000000)$ ]] || { echo "Invalid token budget" >&2; exit 2; }
test -f "$library"
mkdir -p "$out"
work="$(mktemp -d "$out/.bundles.XXXXXX")"
trap 'rm -rf -- "$work"' EXIT
rm -f -- "$out/summary.json"

prepare() {
  local mode="$1"
  shift
  python benchmarks/billion_sharded.py --arm prepare --path "$work/$mode" \
      --library "$library" --threads 2 "$@" | tee "$out/prepare-$mode.jsonl"
}
evaluate() {
  local label="$1" arm="$2" mode="$3"
  python benchmarks/standard_corpus.py --sharded --arm "$arm" --path "$work/$mode" \
      --library "$library" --threads 2 --window 64 --stride 32 --max-tokens "$max_tokens" \
      | tee "$out/$label.jsonl"
}

prepare body
prepare joint --joint-vocab
evaluate dense dense body
evaluate body int8 body
evaluate joint int8 joint

python - "$work" "$out" "$max_tokens" <<'PY'
import json
import hashlib
import math
import sys
from pathlib import Path

work, out = map(Path, sys.argv[1:3])
cap = int(sys.argv[3])
labels = ("dense", "body", "joint")
records = {label: json.loads((out / f"{label}.jsonl").read_text()) for label in labels}
dense = records["dense"]
identity = (
    "dataset", "dataset_revision", "dataset_sha256", "split", "tokenizer_model",
    "model_revision", "token_ids_sha256", "corpus_tokens", "evaluated_tokens", "window", "stride", "full_test_split",
)
sources = {
    label: json.loads((work / label / "source.json").read_text())
    for label in ("body", "joint")
}
# Same original model; exactly the vocabulary policy differs.
def base_identity(source):
    return {k: v for k, v in source.items() if k != "compression_policy"}
def body_policy(source):
    return {k: v for k, v in source["compression_policy"].items() if k != "joint_vocab"}
if (base_identity(sources["body"]) != base_identity(sources["joint"])
    or body_policy(sources["body"]) != body_policy(sources["joint"])
    or sources["body"]["compression_policy"]["joint_vocab"] is not False
    or sources["joint"]["compression_policy"]["joint_vocab"] is not True
    or sources["body"]["model"] != "EleutherAI/pythia-1b"):
    raise ValueError("unmatched checkpoint identities")
for label, mode in (("dense", "body"), ("body", "body"), ("joint", "joint")):
    digest = hashlib.sha256((work / mode / "source.json").read_bytes()).hexdigest()
    if records[label]["source_sha256"] != digest:
        raise ValueError("checkpoint receipt digest mismatch")
source = sources["body"]
target_tokens = (min(cap, dense["corpus_tokens"]) if cap else dense["corpus_tokens"]) - 1
if (
    dense["evaluated_tokens"] != target_tokens
    or dense["model_revision"] != source["revision"]
    or dense["tokenizer_model"] != source["path"]
    or dense["split"] != "test"
    or dense["window"] != 64
    or dense["stride"] != 32
    or dense["full_test_split"] != (target_tokens == dense["corpus_tokens"] - 1)
):
    raise ValueError("unexpected corpus receipt")
for label, expected_arm in zip(labels, ("dense", "int8", "int8"), strict=True):
    row = records[label]
    if row["arm"] != expected_arm or any(row[k] != dense[k] for k in identity):
        raise ValueError(f"unmatched corpus arm: {label}")
    if not math.isfinite(row["nll"]) or row["nll"] < 0:
        raise ValueError(f"invalid loss: {label}")

weights = sum(p.stat().st_size for p in Path(source["path"]).glob("*.safetensors"))
if not weights:
    raise ValueError("missing original checkpoint weights")
def size(label, want_vocab):
    root = work / label / "bundle"
    info = json.loads((root / "manifest.json").read_text())
    if ("vocab" in info) != want_vocab:
        raise ValueError(f"unexpected vocabulary representation: {label}")
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file())

summary = {
    "model": source["model"], "revision": source["revision"],
    "scope": "full" if dense["full_test_split"] else "bounded_prefix",
    "evaluated_tokens": dense["evaluated_tokens"],
    "delta_nll_nats_per_token": {
        "body_minus_dense": records["body"]["nll"] - dense["nll"],
        "joint_minus_dense": records["joint"]["nll"] - dense["nll"],
        "joint_minus_body": records["joint"]["nll"] - records["body"]["nll"],
    },
    "original_safetensors_bytes": weights,
    "compressed_bundle_bytes": {"body": size("body", False), "joint": size("joint", True)},
    "peak_rss_kib": {k: records[k]["peak_rss_kib"] for k in labels},
    "evaluation_seconds": {k: records[k]["elapsed_seconds"] for k in labels},
}
(out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
PY
