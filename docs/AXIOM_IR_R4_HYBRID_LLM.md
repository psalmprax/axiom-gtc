# R4-derived exact lifetime and repeated-factor evaluation on the hybrid model

R4 measurement/reset rewrites and reaction-depth accounting were developed for the reversible DQI decoder; the 8-qubit ideal RY/CNOT learned readout does not contain those HMR/Toffoli operations. Directly replacing its circuit with the 900-qubit decoder would be invalid. Instead, transfer the R4 principles: exact lifetime reuse, finite structural optimization, repeated-region common factor extraction, and proof-gated compilation. No QEC model or trainable weights are changed.

## Exact numerical compiler

The existing R11 frozen readout evaluates 68 Pauli monomial terms with a 106-node prefix trie. A subset dynamic program counts distinct prefix projections for each of the 8 coordinate additions and certifies the minimum prefix-node count among all 8! order permutations: 99, attained at order `(0,6,7,2,4,5,3,1)`. It is not a general arithmetic circuit lower bound. Depth-first emit-on-discovery with the heaviest child last needs only 3 live intermediate value slots versus the original portable 107-row trie work array. Both plans retain 68 output monomial values per row.

The next route uses the R4 repeated-motif principle: bounded structural pair co-occurrence search (160 deterministic trials, no labels/model weights used for selection of topology) finds a verified shared-factor DAG with **59 actual multiplications and 6 live scratch slots**. Initial trig factors need no multiplication. An independent symbolic slot replay checks all monomial products and exact term correspondence; a generated static C kernel uses those same verified operations. This is not a proof of globally minimal multiplication count. For the 68-term frozen transformer the old trie includes roots multiplied by one, so 106→59 is a 44.34% reduction in executed trie-node multiplications; the nontrivial old multiplication count is lower than 106. The trained proof ranker's original direct score polynomial uses 190 factor multiplications→59. Numerical rounding is bounded against prior routes, not asserted bit-identical in general.

Workspace counts are explicit algorithm buffers, not process RSS or peak memory of the full model. The portable previous trie plus emitted monomials uses 175 values per sample; the slot trie uses 71 and the DAG 74, excluding common input trig values, model, BLAS and outputs. The C interpreted implementations use bounded stack capacities (16/64, rather than actual logical slot peaks), while the generated unrolled route uses six named intermediates. The proof scorer's old native direct algorithm does not have the same buffer structure; no universal memory reduction for proof ranking is claimed.

## Isolated readout

Same flags `cc -O3 -fPIC -shared ... -lm`. The rebuilt R11 same-flags library is byte-identical to the pinned binary. Same 384 synthetic hidden inputs, 41 deterministically interleaved calls per checkpoint. The unrolled DAG median paired speedups over rebuilt R11: 1.4191x, 1.4145x, 1.6065x, 1.6005x (37/41, 39/41, 41/41, 38/41 faster pairs). All readout errors below tolerance. This is isolated classic CPU arithmetic, not whole-model or hardware quantum acceleration.

## Actual language and proof evaluations

Four previously trained **small character-model** checkpoints use the exact pinned Alice split; 20,324 held-out targets each (81,296 total). Unlabeled validation chooses only a route at least 1.05x faster than the fastest earlier numerically equivalent route, else retains the earlier route. Five interleaved held-out full corpus passes. Candidate numerical equivalence across all routes, no changed target predictions. This is a retrospective evaluation on the existing benchmark, not a fresh independent training/quality panel. Stronger extended-training classical pilot remains lower-perplexity on all four. An isolated faster quantum kernel does not prove end-to-end superiority.

The archived 180-case STEM proof panel (144 constructive positive, 36 invalid) and actual two frozen cost-ranker seeds were replayed with the source-pinned existing typed rollout, proof checks, fast feature extraction, and per-goal score cache; the separate persisted theorem memory was not used, equally for every arm. Pure functions extracted by exact source hashes so Torch training runtime is not required. New DAG scores are exactly identical on 3,672 encountered feature vectors; all proof hashes and node counts match each corresponding incumbent hybrid trace. Seed 261264: 132/144 hybrid vs131/144 matched classical, seed 261265:128/144 hybrid vs135/144 classical; all 36 invalid controls rejected by each arm. Five interleaved timings showed one seed slightly slower and one faster, no universal proof-solver acceleration or new scientific discovery. No retraining or new formal Lean campaign.

## Reproduction
From GTC root, compile optional local libraries and run explicit evaluation routes. The generated static source is reproducible and tested from the shape of the actual frozen operator. No production default route changes.

```sh
mkdir -p /tmp/r4-hybrid
cc -O3 -fPIC -shared native/lifetime_trie/lifetime_trie.c -o /tmp/r4-hybrid/lifetime.so -lm
cc -O3 -fPIC -shared native/lifetime_trie/frozen_r4_dag.c -o /tmp/r4-hybrid/unrolled.so -lm
cc -O3 -fPIC -shared native/monomial_trie/monomial_trie.c -o /tmp/r4-hybrid/control.so -lm
export PYTHONPATH="$PWD/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/benchmark_r4_hybrid_lifetime.py --library /tmp/r4-hybrid/lifetime.so --unrolled-library /tmp/r4-hybrid/unrolled.so --out /tmp/r4-hybrid/language.json
python scripts/benchmark_r4_hybrid_kernel.py --library /tmp/r4-hybrid/lifetime.so --unrolled-library /tmp/r4-hybrid/unrolled.so --control-library /tmp/r4-hybrid/control.so --out /tmp/r4-hybrid/kernel.json
python scripts/benchmark_r4_stem_lifetime.py --library /tmp/r4-hybrid/lifetime.so --out /tmp/r4-hybrid/stem.json
python -m pytest -q tests/test_axiom_ir_r4_hybrid_lifetime.py tests/test_r12_research_overlay.py
```

The archived isolated-kernel experiment was taken before the separate STEM scorer entrypoint was appended to the same native C file; the old experimental library is retained in the private evidence archive. The unrolled faster operator binary and original R11 control are identical between evaluations. The final language confirmation uses the combined final C source artifact. No claim is made of quantum hardware advantage, 64-qubit usable physical quantum computation, or improvement to the 889-qubit decoder target.

## Final confirmation with the combined native library

| Checkpoint | Old fastest validation-selected median (s) | New unrolled median (s) | Hybrid PPL | Extended classical PPL |
|---|---:|---:|---:|---:|
| qtransformer-checkpoints | 0.16978 | 0.16832 | 7.35940 | 5.58672 |
| qtransformer-native | 0.16293 | 0.18127 | 7.35940 | 5.59578 |
| qtransformer-sparse | 0.17723 | 0.17293 | 7.31492 | 6.51840 |
| qtransformer-sparse-second | 0.15887 | 0.15867 | 7.31327 | 6.49809 |

None of the four R4 full-model routes cleared the 5% validation admission gate on this final rerun. Earlier confirmation admitted two but their held-out timing gains did not reproduce consistently. Preserve the prior default/selection behavior; keep the new exact lower-work readout opt-in. The 81,296 distinct per-checkpoint test predictions remain unchanged, all tested score traces unchanged, no evidence of improved perplexity. Fresh GTC scoped regression 36/36 passed (plus six subtests).
