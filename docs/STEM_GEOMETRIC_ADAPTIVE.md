# Geometric and adaptive quantum STEM plan Transformer

Opt-in sidecar based on AXIOM-GTC `164393113f130fb025f8f2312e7a29b3500d630f`.
Original 12-domain STEM checkpoints and curricula are unchanged. This
experiment starts from the actual seed-261247 **canonical** hybrid and
classical PlanTransformer checkpoints; canonicalization is explicitly
unordered keyword prompts and role-slot pairs, not general natural language.
All models use the same 30 known task families and 12 domains. No task-specific
formula or answer lookup enters the new model or plan generator.

## Implementation

- Train-only calibration estimates affine input covariance on 192 training
  prompts. Existing geometric Q/K compression directly factorizes each
  head's bilinear score kernel, preserving original score scale; value,
  output and FFN operators use genuine learned two-factor linear subspaces.
  Global rank allocation targets 30% total parameter reduction. Execution
  uses the zero-padded exact score layout for equal-width causal SDPA.
- The adaptive quantum FFN reuses the actual 8-qubit differentiable RY/CNOT
  feature circuit and readout. A stride-four candidate anchor is evaluated
  if its projected latent mean-squared change from the previous candidate
  exceeds the train-only 70th-percentile threshold, or at the first/every
  third anchor. Padded candidate positions are skipped. A first route is
  always defined even for an all-padding negative control. For contiguous
  valid prefixes, forced anchors bound the evaluation gap to twelve tokens.
  At other positions, the exact most recent evaluated feature is reused.
  No future token influences a previous route: hidden states are causal,
  novelty only compares current/past candidates, cumulative anchor lookup
  only uses the current/past prefix. The discrete threshold is not a
  differentiably learned routing policy. Actual selected rows alone are
  passed to the native circuit, with ordinary gradients through those rows.
- Shared geometry initialization for fixed and adaptive hybrid arms.
  Five continued models see the exact same 228 AdamW updates (seeded
  train-only batch-order hash) and validation-only checkpoint selection.
  Dense continued hybrid and classical are strong controls. No test tuning.

## Quality, storage and measured circuit work

Both heldout panels have 360 known-family prompts; the fresh panel uses
independently generated binding assignments disjoint from all original
train/validation/test mappings and randomly permuted unordered keywords.
All seven arms generate **360/360 exact plans** and execute all three
fresh numeric assignments exactly per prompt in both panels. Execution
is independent Fraction stack interpretation and separate formula reference,
not a claim for new task families or unevaluated open-ended STEM.

| Arm | Parameters | Raw parameter bytes | Heldout NLL | Fresh NLL |
|---|---:|---:|---:|---:|
|Frozen classical|51,867|207,468|.00206481|.00207235|
|Continued dense classical|51,867|207,468|.00007331|.00007365|
|Geometry classical|36,283|145,132|.00164430|.00166434|
|Frozen hybrid|51,881|207,524|.00205770|.00206271|
|Continued dense hybrid|51,881|207,524|.00006332|.00006361|
|Geometry fixed hybrid|36,289|145,156|.00193414|.00196677|
|Geometry adaptive hybrid|36,289|145,156|.00195881|.00198319|

The adaptive hybrid has 30.05% fewer parameters, raw parameter storage
30.05% lower and actual NPZ bytes 145,795 versus 200,554 (27.30% lower).
Relative to frozen quality its NLL improves slightly; relative to equally
continued dense hybrid its NLL remains ~31× larger, despite tied exact
execution. The geometrically compressed classical control also has better
NLL than the adaptive hybrid. No general hybrid advantage claim.

Actual generation rows evaluated by the circuit (test/fresh):
fixed 32,160/32,160; adaptive 8,424/8,556 (73.81%/73.40% reduction).
Nonpadding-only fixed anchor candidates number 14,520 in each panel,
so routing removes a further 41.98%/41.07% beyond eliminating padded rows.
Teacher-forced test circuit rows drop 3,600→1,101 (69.42%).
The count is actual simulator input rows observed by a circuit hook,
not hypothetical qubits or hardware operations.

## Repeat CPU execution and memory

Separate fresh process per model, three greedy plan generations per panel
on identical sequences. Every prediction hash matched the first receipt.
The same numerical plan outputs were independently executed and checked.

| Arm | Test median generation s | Fresh median generation s | Peak RSS KiB |
|---|---:|---:|---:|
|Frozen classical|.709|.626|237,840|
|Continued dense classical|.471|.501|237,800|
|Geometry classical|.770|.610|238,004|
|Frozen hybrid|1.047|1.167|239,528|
|Continued dense hybrid|1.414|1.314|239,592|
|Geometry fixed hybrid|1.487|1.502|240,688|
|Geometry adaptive hybrid|1.173|1.153|242,928|

The adaptive route is 1.27× faster than fixed-geometry hybrid on the test
panel and 1.30× on fresh. It is not consistently faster than the original
frozen hybrid and remains slower than the classical arms. Peak RSS includes
Torch runtime, model and allocator; **no process RSS saving** despite reduced
parameter payload. Local wall-clock variation is substantial, and all
training time excludes validation. Matched continued training time was
6.389s adaptive, 7.916s fixed geometry, 7.092s dense hybrid, 5.518s
geometry classical and 5.007s dense classical. No equal-time classical
loss claim, no physical quantum/QPU or arbitrary domain superiority.

## Reproduction and integration

```sh
PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python benchmarks/stem_geometric_adaptive.py \
    --out /tmp/stem-geometric-adaptive-receipt.json \
    --checkpoint-dir benchmarks/data/stem-geometric-adaptive-checkpoints-replay
PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python benchmarks/stem_geometric_adaptive_replay.py --out /tmp/stem-geometric-adaptive-replay.json
PYTHONPATH=src python -m unittest discover -s tests -p test_stem_geometric_adaptive.py
```

Local PyTorch CPU 2.10.0+cpu, deterministic algorithms, one CPU thread.
No new model or binary dependency beyond the already-existing quantum
feature/native circuit. Train receipt and separate fresh-process replay
pin original source hashes, actual selected config and numeric-only NPZ
files. Inference API:

```python
import json
from pathlib import Path
from axiom_gtc.stem_geometric_adaptive import load_plan_model, generate_plan

checkpoint = Path("benchmarks/data/stem-geometric-adaptive-checkpoints/geometry_adaptive_hybrid.npz")
config = json.loads(checkpoint.with_suffix(".json").read_text())
model = load_plan_model(checkpoint, config)
plan = generate_plan(model, ["task","geometry","triangle","area","baseheight",
                             "given","slot1","base","slot2","height","solve"],
                     config["vocabulary"])
# plan is a proposal; independently validate and execute it.
```

Tests verify exact original state-dict/logits, zero-threshold prefix
equivalence, prefix invariance under future edits/length changes,
actual circuit row counts, nonzero circuit parameter gradients,
safe checkpoint replay and greedy plan interface. One trained seed,
two heldout binding panels within known task families. The strict
broader quality, latency and RSS promotion gates are not met; all
deployment/default behavior remains frozen.
