# R33 — learned coherent readouts, full-model training and exact compressed memory

R32 accelerated the existing ideal phase feature block, but copying its
repeated local readouts into wider registers did not create more learned
information. R33 instead implements a genuinely different noncommuting
amplitude/phase channel, trains the complete model, and tests both
prediction improvement and information-theoretic memory compression.

## 1. Quantum-native representation and limits

Prepare each of eight sites in Rz(b_i) Ry(b_i)|0>, then apply commuting
edge ZZ gates. Although the ZZ stage commutes internally, amplitude-state
preparation and the ZZ gates do not in general commute. A readout P
anticommuting with generator A transforms under exp(-ia A/2) as

    P -> cos(a) P + sin(a) i A P.

The final product-state expectation has local Bloch factors
(sin b cos b, sin² b, cos b). Integer coefficient character polynomials
are compiled into shared products, differentiated analytically, and
independently checked against Qiskit full 256-amplitude statevectors
and finite differences. Matched product-state controls use the exact same
16 scalar angles without entangling ZZ gates. An interference ablation
drops the anticommuting sine branch. The adaptive entangled variant
starts from the identical product state and learns eight bounded signed
ZZ strengths; an equal-parameter local-only variant learns local phase
scales instead.

The formal feature-span audit reduces sine² to 1-cosine² and computes a
prime-field lower bound on independence over the rationals. For each of
three tested geometries, 288 of 332 entangled observables contain
monomials absent from the formal product-state and bounded classical
trig dictionaries. Projected rank is 288 modulo the prime 65521. This
certifies 288 new independent directions within that specific formal
dictionary comparison (16 independently variable angle arguments),
not a claim about arbitrary classical neural-network expressivity,
learned predictive value or physical quantum advantage.

## 2. Actual full-model training, not a feature-only timing experiment

A NumPy analytic Transformer implementation differentiates *all* tensors
(two causal attention blocks, layer norms, embedding, FFNs, shared
angles and prediction head). Independent centered differences check
all parameter groups. Existing archived 1,200-update 64-wire R6 trained
checkpoints are identical warm starts; added output columns begin at
zero. All arms use the same 800 AdamW updates (307,200 target presentations
per arm), training-only feature selection, and minimum validation NLL
checkpoint selection. The original held-out character corpus has been
tested before; this is a regression experiment, not a new blind corpus.

### Static and grow/prune/retrain controls

| Arm | Original seed test PPL | Sparse-source seed test PPL |
|---|---:|---:|
| Original trained R6 | 6.17405 | 6.17892 |
| Continued original R6, same 800 updates | 5.98101 | 5.93726 |
| Static noncommuting quantum residual | 5.96732 | 5.92442 |
| Static matched product-state residual | 5.95669 | 5.91528 |
| Adaptive grow/prune quantum residual | 5.95231 | 5.91636 |
| Adaptive grow/prune product-state residual | 5.93959 | 5.90302 |
| Adaptive grow/prune classical trig residual | 5.93823 | 5.90074 |
| Adaptive grow/prune mixed residual | 5.94787 | 5.90554 |
| Strong warm classical expanded, near equal parameters | **5.88101** | **5.87785** |

The adaptive method begins with 96 residual channels, learns for 400
updates, then distills learned outputs onto 23 retained readouts and
fine-tunes for 400 updates (75 to 18 units for a matched learned-GELU
control). Model-selection scores use validation, not test labels. All
residual arms deploy about 17,267 parameters; warm expanded GELU within
a few parameters. Expanded stages have approximately 19,600 parameters;
the static comparison has no such expansion. Training elapsed times are
illustrative because some separate arms ran concurrently, not a strict
equal wall-clock claim.

Learned entangling strengths did not consistently outperform the
identical-start local-only strength control (5.95633 vs 5.95639,
5.91527 vs 5.91405). New entangled features improve their own continued
incumbent, but the product and classical control results show no
consistent entanglement-specific superiority. The strongest standalone
warm classical control is still better.

All 34 saved checkpoints are included, independently reopened and
replayed on complete validation and test panels. Report both favorable
and unfavorable evidence. No prior weights or defaults overwritten.

## 3. Calibrated conditional-information memory

Use only the original training split to build context counts for orders
0–12. Witten-Bell or absolute discount smoothing is calibrated on the
first chronological half of validation; the second half selects the
memory and gate configuration. Temperature-calibrated expert and
memory mixtures use the same token prefix available to every model.
The gate uses context evidence, prediction entropy/confidence and expert
disagreement, not hidden test labels. Compare equal memory and two experts.

The best unrestricted train-only memory predicts the held-out characters
at PPL 3.91219 by itself; a compact 256 KiB pruned count table at 4.10229.
With the unrestricted exact memory, the genuine entangled hybrid plus
best warm classical model reaches **3.83615** and **3.84098** on the
two panels. The two-classical-model control with the same memory reaches
3.83690 and 3.83830. Therefore the hybrid marginally wins the first
panel and loses the second. This is complementary information in a
model pair, not universal hybrid superiority. The 256 KiB pruned
memory results are separately retained in the receipt.

## 4. The major storage result: reverse-text bitplane FM memory

The full explicit count table uses 7,241,164 packed bytes. Instead of
storing repeated contexts, index the *reversed* training text with a
Burrows-Wheeler transform and exact rank checkpoints. If the original
context is s, its reversed substring occupies an interval in the suffix
order. Original next symbols are preceding symbols of that interval in
the BWT. Extending the latest-token suffix uses an exact rank update;
the next-character histogram is the difference of rank counts at the
two boundaries. The suffix array is used only during index construction.

Store each BWT symbol in five bitplanes across a 64-symbol word; rank
uses Boolean equality masks and popcount. Fixed 16-bit counters are
validated against the actual training alphabet totals. This is lossless,
not a lossy pruning of the probability model.

| Exact memory representation | Packed bytes | Reduction vs full count table | Same-output count-query speedup |
|---|---:|---:|---:|
| Full explicit table | 7,241,164 | — | 1.00x |
| Weighted continuation automaton | 1,374,839 | 81.01% | 2.15x |
| Byte FM, stride 64 | 177,959 | 97.54% | 2.17x |
| Bitplane FM, stride 256 | **80,184** | **98.89%** | **1.11x** |
| Bitplane FM, stride 1024 | **64,616** | **99.11%** | 0.71x |

The 98.89% and 99.11% figures compare against the **redundant explicit
count table**, not the original training text or a general compression baseline.
The 70% training split contains 94,846 symbols; with the 27-symbol alphabet, plain five-bit packing needs 59,279 bytes,
before framing/metadata. Both admitted bitplane indexes are larger than this
raw packed representation. Their benefit is exact indexed context counts
without rebuilding/scanning the text for every lookup, with a measured
space/query-time trade-off against the explicit lookup table.

The balanced 80 KB index retains the *entire* count table's predictive
information, unlike the approximate 256 KiB pruned table. For each of
the two selected bitplane variants, exhaustively verify all **465,661**
observed training context rows against explicit count tables, plus every
validation and held-out context. Zero count differences and zero changes
in the smoothed memory probabilities. As a result, all calibrated mixtures
produce the same predictions/PPL when using this exact index. Query
timings use 11 interleaved full-panel repetitions, matching float64
output arrays; index setup and process RSS are separate. The smaller
index is slower than the full explicit lookup; the balanced and fast
routes give useful alternatives.

## 5. Reproduction and admission

- `analytic_transformer_r33.py`, `coherent_amplitude_phase_r33.py`
  and `conditional_information_memory_r33.py` implement the analytic
  neural and compact memory paths. `CalibratedContextEnsemble` is an
  opt-in inference wrapper returning probabilities for the supported
  27-character model.
- Scripts under `scripts/benchmark_r33_*.py` and
  `scripts/verify_r33_checkpoints.py` reproduce all training, calibration,
  storage, controls and saved-weight replays.
- Native Linux x86-64 memory query binary rebuilt from
  `native/continuum_phase/context_automaton_r33.c` using
  `cc -O3 -fPIC -shared -fno-fast-math -Wl,--build-id=none -o
  libcontext_automaton_r33.so context_automaton_r33.c`.
- Checkpoints (all 34), compressed exact indexes, receipts, hashes and
  validation are in `benchmarks/coherent_residual_r33/`. The redundant
  full 7.24 MB explicit table can be regenerated; it is not shipped.
- R31's **bounded internal observable-compiler rubric** remains 9.3708/10;
  this is not an overall repository implementation rating or an independent
  assessment of general-purpose compiler superiority. R32 remains the
  separately verified CPU execution improvement. R33 adds new learning
  and exact predictive-memory benchmark evidence without inflating the
  frozen compiler rating. No claim of physical quantum advantage,
  unrestricted QEC improvement, or general-purpose LLM superiority.

The actual shipped compact-ensemble inference entry point was replayed
on both full 20,324-target panels with the 80,184-byte bitplane index,
archived entangled and classical experts, and original calibrated gate:
PPL 3.8361517284 / 3.8409840322, next-character accuracy 58.77% /
58.85%, with identical NLL and accuracy to the full-table benchmark.
See `scripts/replay_r33_compact_ensemble.py` and the compact-ensemble
receipt. This is measured information-assisted prediction, not a pure
quantum model or a larger LLM capability claim.
