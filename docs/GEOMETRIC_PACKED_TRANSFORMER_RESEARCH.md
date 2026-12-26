# Geometry-driven packed Transformer weights

This independent research extension starts from the actual trained classical
wall-matched checkpoint and sparse hybrid checkpoint in the previous
Transformer pilot. It uses the identical 24-character causal blocks and
20,324 held-out targets, not a synthetic layer-only quality metric. No change
to the existing model, binary, checkpoint or default execution path.

## Representation and selection

For a linear weight matrix W, an orthogonal signed dyadic Walsh-Hadamard
coordinate basis T satisfies (xT)(WT)^T=xW^T in real arithmetic. The
implementation uses a block-diagonal dyadic decomposition of widths that
are not powers of two (e.g. 23); seed-fixed input-coordinate signs precede
Hadamard blocks. Independent tests check inverse basis equivalence and
linear outputs. Only the subsequent groupwise symmetric quantization is
approximate. 2/4/8-bit codes are genuinely byte-packed, per-row/per-group
scales are FP32, bias is unchanged, and planned bit/basis/group metadata
is stored separately. No persistent dense weight cache is kept in the
packed route.

For each model compare direct coordinate packing, orthogonal-only packing,
and mixed basis packing, using the same allowed bit widths and group sizes
16/32. Evaluate isolated layer sensitivities on **validation only**, rank
the choices by error/bytes, then greedily accept combined changes only
within ΔNLL=.005. Test is read only after configurations fixed. Mixed arm has
more trials; no claim that selection is globally optimal. Test quality must
also pass the same gate to admit a checkpoint.

## Results on actual trained checkpoints

| Model / policy | Tensor payload reduction | Actual archive + metadata reduction | Held-out ΔNLL | Gate |
|---|---:|---:|---:|---|
| Classical, direct mixed bits |61.95%|51.19%|+0.007243|Fail|
| Classical, orthogonal mixed bits |60.31%|49.56%|+0.003501|Pass|
| Classical, mixed basis |62.53%|51.75%|+0.006780|Fail|
| Sparse hybrid, direct mixed bits |64.35%|52.46%|+0.005639|Fail|
| Sparse hybrid, orthogonal mixed bits |66.30%|54.47%|+0.006215|Fail|
| Sparse hybrid, mixed basis |66.57%|54.74%|+0.013404|Fail|

The successful classical aggressive geometry policy did not transfer to a
separate longer-trained classical checkpoint (ΔNLL+.006464). The aggressive
hybrid orthogonal policy also failed on the other initialization seed.
Neither is a generally admitted compression configuration.

The fixed standard 8-bit group32 tier is a separate exploratory follow-up,
with both direct and orthogonal basis results retained (no hidden retuning).
On the original models the orthogonal tier preserves the quality gate at
57.70% classical /57.29% hybrid tensor payload reduction, and 46.99%/45.70%
actual compressed archive+metadata reduction. Held-out ΔNLL -0.000130 on
classical and +0.000022 on hybrid. Frozen policies also pass on both other
trained checkpoints (orthogonal ΔNLL +.000191 and -.000057, respectively);
direct 8-bit also passes. This tests checkpoint transfer on the same book,
not independent-text or LLM-scale generalization.

## Execution trade-off

The optional actual Linux native packed linear performs signed-int8 temporary
decode, float accumulation and basis transform, no persistent FP32 matrix.
Maximum model logit error vs Torch packed is below 5.85e-6 across the selected
arms. However both packed routes are slower than dense BLAS for these tiny
models; native C does not beat the optimized Torch packed route consistently
either. It is an exact-layout/reproducibility experiment, **not promoted** as
an acceleration kernel.

Explicit materialization-on-load is also measured: disk remains compressed,
but load reconstructs ordinary FP32 weights once. Resident weight payload
returns to dense size and inference is similar (0.91–0.97x original speed in
the observed run). This is a legitimate storage trade-off, not a resident
memory or runtime multiplication win. Temporary allocations and archive
metadata are distinguished from raw tensor payload.

## Compound low-rank plus packed hybrid

The separately trained geometry factor checkpoint (11,554 vs16,531
parameters) uses real QK/attention/FFN factor matrices and passes the frozen
original hybrid's quality gate, but misses an equally continued-dense
comparison. Pack only these already learned rank factors at the fixed 8-bit
tier, both direct and orthogonal. Actual arrays and compression plan are
stored and reloaded. Materialize *only the low-rank factors* on load, use exact
padded QK layout and same native quantum feature backend on dense controls.

Orthogonal compound checkpoint achieves:
- 65.62% lower packed tensor payload vs full original hybrid;
- 44.17% lower actual serialized archive+metadata;
- 30.11% lower resident FP32 coefficient payload after factor expansion;
- +0.000090 held-out NLL vs the selected fine-tuned rank model;
- -0.038009 NLL vs original frozen hybrid, but +0.041075 vs equally
  fine-tuned dense hybrid (strict matched-continuation gate fails).
- 9,231 rather than 14,144 linear MACs/token (34.73% lower), excluding
  attention score/value products, embeddings, circuit simulation and other
  ops. Direct/padded actual matched native inference was 0.795x/0.867x
  original speed in a separate replay, not an end-to-end speed win.

This is a storage and structural arithmetic improvement, with an explicit
quality/latency trade-off. The stronger continued dense model remains the
quality winner. No physical quantum advantage, full LLM compression rate,
or hardware/circuit threshold claim.

## Reproduce

Optional CPU PyTorch, use one thread as in receipts:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src python -m unittest discover -s tests -p test_geometric_packed_linear.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src python benchmarks/geometric_packed_transformer.py --out /tmp/packed.json --checkpoint-dir benchmarks/data/geometric-packed-transformer
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src python benchmarks/native_geometric_packed_transformer.py --out /tmp/native-packed.json --checkpoint-dir benchmarks/data/geometric-packed-transformer
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src python benchmarks/geometric_packed_transfer.py --out /tmp/transfer.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src python benchmarks/compound_geometric_compression.py --out /tmp/compound.json --checkpoint-dir benchmarks/data/compound-geometric-compression
```

All original checkpoints and source hashes unchanged; packed policies and
checkpoints are opt-in research artifacts.
