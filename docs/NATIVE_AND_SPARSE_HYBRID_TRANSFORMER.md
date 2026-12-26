# Exact native gradients, causal quantum reuse, and encoded Transformer replay

This research builds on the frozen two-block causal character Transformer
benchmark, rather than claiming the original hybrid already beats a
classical model. The same pinned public-domain corpus, 24-character context,
contiguous train/validation/test partitions, 20,324 held-out targets,
AdamW updates, random training batch schedule, and validation checkpoint
selection are used. These are tiny character language models, not
large-scale LLM evaluations.

## Native differentiable block

The exact real-amplitude eight-qubit RY/CNOT block has a new opt-in classical
native CPU implementation with joint input and trainable-angle derivatives.
Initial input RY and first trainable RY commute on each site, so merging them
is exact. Reverse gate evolution reconstructs the state and adjoint; the
gradient with respect to the input angle and first trainable angle differs
by pi/2. Full feature and weight/input derivatives agree with the separate
NumPy implementation and finite differences. On five alternating CPU
trials at each matched batch size, native forward+backward acceleration
against vectorized NumPy exact adjoint is 6.53x (64 rows), 8.43x (256),
9.37x (512), 6.11x (1024). Feature max error 1.56e-15, gradient max error
3.1e-16. The actual shared library is reproducibly built; it is not quantum
hardware. The separate opt-in PyTorch bridge uses double numeric
forward/backward, returns the model's FP32 dtype, and provides first-order
autograd only.

At identical trained FP32 weights, the matched Transformer step test finds
1.34x forward and 1.47x forward+backward speedups versus the Torch circuit,
logit max error 1.91e-6 and full-model gradient max error 1.12e-8. Whole-fit
time on this noisy local comparison is 14.80s vs 15.04s in the original Torch
pilot, so the kernel speedup does not translate to a 9x model training
claim. Native hybrid test NLL 1.995978/perplexity 7.35940 essentially matches
the original Torch hybrid. Classical equal-update PPL 7.33398 and native-wall
matched classical PPL 5.59578 still favor classical at equal compute.

## Sparse causal quantum reuse (predeclared exploratory variant)

Instead of executing the quantum FFN at every token, evaluate it at one
anchor every four positions, and reuse the most recent anchor output on
subsequent positions. Shared 32->8 projection, local GELU, quantum
23->8 projection and shared 8->32 output maintain per-token classical
computation and causal dependence. No future anchor is exposed to earlier
tokens. A 24-token window uses six instead of 24 quantum evaluations.
The last classical comparison has hidden width11; total params are
16,243 sparse hybrid vs16,230 matched classical (only13 difference).
Old full hybrid has16,531 params. Two seeds, same train protocol:

| Seed | Sparse hybrid at 600 updates PPL | Matched classical at 600 PPL | Classical equal training time PPL |
|---|---:|---:|---:|
|261226|7.31492|7.38870|6.51840|
|261227|7.31327|7.26123|6.49809|

The tiny same-update win does **not** replicate; equal-wall classical
quality wins both seeds. The sparse hybrid's active training takes
6.34s/6.40s vs full Torch hybrid 15.04s/16.41s, approximately 2.37x/2.57x
faster across separate runs. First-seed full-test inference 0.145s vs
0.332s, ~2.30x faster. These are workload-specific elapsed times, not
same-quality superiority. Smaller quantum execution count is the actual
architectural change; a higher training update budget is not hidden.
This exploratory variant reuses the same corpus and must be retested on
fresh unseen texts before any broader quality claim.

## Actual encoded inference

The native-trained full hybrid checkpoint is replayed unchanged through the
actual selected eight-site 64-data/12-logical affine sector. For four held-out
nonoverlap blocks (96 token circuits), the Transformer remains classical
apart from its exact quantum FFN feature circuit. The 8 active logical
sites use the actual dual-native X physical-minweight and Z packed-ML
decoders in a batched affine sector, with four logical sites fixed.
After each of 38 abstract logical gates per token, conditioned physical X
weight1 or5 and physical Z weight3 injected, ideal syndrome and explicit
recovery. All 7,296 recovery rounds preserve the tested class predictions,
96/96 per panel, max full Transformer logit error1.43e-6 vs original FP32
statevector circuit. There is no physical extraction model, gate gadgets,
threshold, or quantum training speed claim. The sample's perplexity is
not the full corpus metric. Error correction preserves the ideal feature
computation but does not make the ideal language predictor more accurate.

All checkpoints and exact sources/receipts are retained; earlier tiny
two-character pilot and all QEC frozen benchmarks remain unchanged.
No promotion or production change is warranted; the next experiment
should use independent longer-context/text families, stronger classical
and tensor-compression baselines, equal compute and comparable quality.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src python -m unittest discover -s tests -p test_native_qfeat8.py
# Optional CPU PyTorch (same dependency as the base Transformer experiment):
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src python benchmarks/native_hybrid_quantum_transformer.py --out /tmp/native-transformer.json --checkpoint-dir /tmp/native-transformer
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src python benchmarks/sparse_causal_qtransformer.py --out /tmp/sparse.json --checkpoint-dir /tmp/sparse-transformer
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src python benchmarks/encoded_hybrid_transformer.py --checkpoint benchmarks/data/qtransformer-native/hybrid-matched-seed261226.npz --out /tmp/encoded-transformer.json
```
