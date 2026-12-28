# R32 — exact factorized hybrid execution and 4,096-wire structured phase family

## What changed

R31 reduced quantum circuit resources but did not accelerate CPU execution
of the existing hybrid character model. R32 attacks the mathematical
execution graph itself, not the physical gate count. It also fuses the
ordinary causal attention and normalization operations, because profiling
showed that the classical trunk dominates end-to-end inference.

For a Pauli readout `(x,z)`, only phase generators `m` with odd
`popcount(m & x)` contribute. Partition those active generators by
overlapping physical support. Their disconnected components are tensor
factors of the ideal phase expectation; with the original shared-angle
IDs, each component produces an integer sine/cosine polynomial. Components
that coincide after parameter tying can reuse the same symbolic expression.
Factor common monomials, share products globally, and independently expand
the final arithmetic DAG over integer coefficients. Reject any graph
whose polynomial differs from the original exact character polynomial.
There is no division by trigonometric values, no approximation to the
symbolic identity, no changed weights and no state-vector truncation.

| Fixed R6 geometry | Old equivalent graph arithmetic | R32 factor graph | Reduction |
|---|---:|---:|---:|
| 8 wires | 91 | 87 | 4.40% |
| 64 wires | 251 | **85** | **66.14%** |

These graph counts include multiplications and additions, including output
coefficient multiplication. The older R6 report's 71 and 153 counts
refer only to shared monomial multiplications, not the entire arithmetic
graph. In the equal representation, 64-wire multiplication count is
197 to 79 and additions 54 to 6. This is not a minimality theorem.

Emit equivalent scalar, AVX2 and AVX512 native programs with exact graph
signatures and runtime ISA checks. The SIMD routes evaluate independent
rows using glibc's vector math library, not an approximate quantum state.
The compiler uses no fast-math or fused multiply-add contraction. A
portable scalar-only build preserves all public route names and fallbacks.
A same-code-generation R6 control separates the mathematical graph effect
from unrolling and vectorization.

## Actual trained hybrid model results

Four archived 1,200-update R6 checkpoints, original and independent
sparse-source seeds at both 8 and 64 wires, were tested on the identical
held-out regression corpus. CPU: Intel Xeon Platinum 8573C, NumPy on a
single requested OpenBLAS/OMP thread. Route selection was performed on
a separate validation panel, requiring at least 3% faster median
end-to-end inference. Five randomized interleaved full passes per route
on validation and test; 61 paired kernel calls at 384 actual hidden rows.
The model's first FP32 QK dot product is retained; fusion replaces only
the subsequent double-precision triangular softmax / value mix and the
existing double-precision attention/norm. Their native computations
preserve the actual model semantics within measured binary64 tolerance.

| Checkpoint | SIMD feature + VJP speedup vs R6 native DAG | SIMD feature forward speedup | Validation-selected end-to-end speedup |
|---|---:|---:|---:|
| Phase 8 original | 5.58x | 5.76x | 1.83x |
| Phase 8 sparse-source | 5.18x | 5.54x | 1.87x |
| Phase 64 original | **8.77x** | 7.48x | 1.76x |
| Phase 64 sparse-source | 8.64x | 7.46x | 1.86x |

Validation selects a fused-vector route for all four checkpoints, but
selects the factor graph for two and the equal-codegen baseline for two.
This is intentional, not a universal-win claim. On 64 wires factor
SIMD beats equal-codegen baseline SIMD by 1.055–1.056x on VJP and
1.052–1.072x on forward; the larger quoted speedup includes native
unrolling and SIMD. Most end-to-end gain comes from the common fused
causal trunk. All **81,296** held-out predictions are unchanged, with
zero argmax discrepancies and maximum full-logit discrepancy <1.3e-14.
The independent eight-wire dense amplitude/gradient check, direct
trie, directional shared-offset checks and trig-zero stress cases pass.

### Training replay and classical controls

Using precomputed frozen trunk features, run 120 identical AdamW head-only
updates on 46,080 training target presentations for each checkpoint.
Compared with the old R6 DAG, R32's actual phase factor SIMD engine
accelerates this head-only update loop by 1.37–1.52x. Terminal trained
parameter differences are below 3e-16; loss traces agree numerically.
This is not full-model training and does not replace any trained weights.

Matched fresh GELU and warm GELU checkpoints receive the same fused
classical trunk. Measured fresh GELU remains slightly faster on both
panels (approximately 0.097 and 0.091 seconds vs hybrid 0.100–0.091
seconds on the same test split). PPL remains about 6.16–6.18 for the
fresh phase/GELU models; the warm GELU controls are stronger at 6.126
and 6.094. R32 is a genuine execution acceleration of our hybrid model,
not proof of an architecture-level advantage over classical LLMs.

## Structured 64 to 4,096 virtual wires

Extend the exact repeated plaquette geometry using the same sixteen
shared angles and twenty-three readouts. Build an independent global
GF(2) elimination reference directly over all active phase generators,
then verify the local factor products *exactly* against those global
integer polynomials. For every admitted width, 22 of 23 readouts have
the identical polynomial to width 64. The global X expectation is
the 64-wire global expectation raised to the integer width ratio.
Thus the state family represents an exponentially large structured
phase state, but it does not gain 64x learned independence or arbitrary
quantum computation. The global feature is different and can change
model predictions.

| Virtual wires | Phase generators | Shared angles | Runtime arithmetic operations |
|---:|---:|---:|---:|
| 64 | 144 | 16 | 85 |
| 128 | 288 | 16 | 86 |
| 256 | 576 | 16 | 87 |
| 512 | 1,152 | 16 | 88 |
| 1,024 | 2,304 | 16 | 89 |
| 2,048 | 4,608 | 16 | 90 |
| 4,096 | 9,216 | 16 | **91** |

The 4,096-wire graph adds six arithmetic nodes, not six physical gates.
Its 32 trig inputs and 92 arithmetic/constant nodes are a logical
execution graph, not measured process memory. The compilation certificate
uses O(width) physical-mask metadata and a bounded global reference;
the numerical kernel does not allocate the 2^4096 amplitudes. Runtime
evaluates only the supported structured readouts. Arbitrary dense circuit
simulation remains outside this result.

On both real trained 64-wire checkpoints, the new native 4,096-width
kernel agreed with the independent direct polynomial and shared-angle
derivative reference (maximum stress feature error <4e-13, VJP <7e-13).
The width-64 to width-4096 kernel latency increased only about 7–10%
on actual 384-row batches. For full-model inference the width change
caused one argmax change on the original seed and none on the second;
the maximum logit changes were 0.0461 and 0.0332 respectively. PPL
barely changed. This is not an increase in model capability or a new
trained 4,096-qubit model. The user can treat it as a bounded structured
virtual phase backend and test new informative readouts separately.

## Reproduction and admission

- `scripts/build_factored_phase_r32.py` and
  `scripts/build_wide_phase_r32.py` produce exact signed graph manifests,
  generated sources, and the Linux x86-64 binary artifacts. Use
  `--portable` for scalar-only Linux builds. No model weights changed.
- `R32ContinuumCausalModel` is an explicit opt-in entry point in
  `axiom_gtc.causal_fusion_r32`; retain the old CPU route where measured
  validation does not admit a faster candidate. Example:
  `model = R32ContinuumCausalModel(checkpoint, "wide-phase",
  phase_library, route="factor_avx512", fusion_library=fusion_library,
  fusion="vector")`; `model(tokens)` produces logits.
- `FactoredPhaseGraph` is a portable independently verified executor
  for other bounded phase polynomials; `WidePhasePlan` and
  `make_wide_plan` provide the repeated-geometry source.
- Complete paired timing, gradients, classical controls, independent
  wide-width verification and training replay are in
  `benchmarks/factored_phase_r32/`.
- R31 remains the canonical general observable compiler at 9.3708/10.
  R32 is a new hybrid CPU execution benchmark, not additional credit
  on the frozen compiler rating. No hardware/hosted-CI credit,
  arbitrary-unitary advantage, new QEC, or full-model superior
  language quality claim.

### Further exact sharing search

A fixed 288-trial product-sharing search found an **83-operation** 64-wire
graph (two fewer than the first 85-operation factor graph). The entire
integer polynomial certificate was replayed; the separate native SIMD
kernel was 1.22–1.23x faster than the 85-operation SIMD kernel on the two
stored actual hidden-row batches. The 83-operation kernel is shipped as
`search_avx512` (also scalar/AVX2), with the same signature and precision
checks. A separate complete-model validation selected it on one seed,
but held-out full-model speed was essentially tied there (0.997x);
on the second seed it was not admitted by validation despite a 1.029x
held-out speedup. Do not replace the measured whole-model incumbent
on this evidence alone. The 85/91-operation width scaling figures above
remain the verified width-family implementation, and 83 is an improved
specialist kernel candidate, not an unrestricted optimum.

All main and specialist receipts preserve historic checkpoint and
compiler benchmark evidence. Portable scalar-only build and both public
SIMD fallback entry points were separately exercised.
