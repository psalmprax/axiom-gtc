# Fourier multiplication research gate (2026-12-17)

This document addresses the last two research workstreams from the scalar
roadmap. It does not mark the published asymptotic algorithms implemented.

## Primary sources and model boundaries

* OpenAI, [Integer multiplication below n log n, September 23, 2026](https://github.com/openai/math/tree/main/preprints/Integer-multiplication-below-n-log-n-September-23-2026).
  The claimed bound is O(n log(n)^(1-2^-182)) for exact integer multiplication
  on a single fixed finite-alphabet multitape Turing machine. The introduction
  explicitly notes enormous constants and thresholds.
* OpenAI, [An explicit power saving for the exact discrete Fourier transform,
  September 25, 2026](https://github.com/openai/math/tree/main/preprints/An-explicit-power-saving-for-the-exact-discrete-Fourier-transform-September-25-2026).
  The uniform exact-complex-register result uses unrestricted constants and
  specified roots; it does not assert a stable floating-point FFT or bit-cost
  bound for arbitrary complex inputs.
* OpenAI, [November 24 family 379 release](https://github.com/openai/math/blob/main/history.md)
  and [research catalog](https://github.com/openai/math/blob/main/overview.tex):
  the reported exact integer multiplication time on tapes is
  n(1+log n)^(1/2+o(1)), with the matching logarithmic exponent conditional
  on variable-count Weak ETH. The companion finite Fourier result has
  logarithmic exponent 1/2 in its model. See
  [formalization scope](https://github.com/openai/math/blob/main/lean/docs/379.md).
  The catalog is not a proof audit; scope must be checked before translating
  a statement to another model. No local Lean rebuild or independent proof
  validation has been performed.

These are different models from CPU/GMP measurements. A faster structured
product with compressed output is not evidence for a general dense-input
dense-output asymptotic theorem.

## Finite implementation

`axiom_gtc.fourier_lab` implements two exact modular transform schedules
over p=998244353, primitive root 3: conventional radix-two NTT and
rectangular Cooley-Tukey factorization N=r*c. The grid calculation
uses x[n1+r*n2], transforms n2 along length c, applies the twiddle
w^(n1*k2), and transforms n1 along length r to output k2+c*k1.
The inverse uses inverse roots and normalizations 1/r and 1/c.
These identities are finite and independently testable. This is a
layout experiment motivated by data movement, not the paper's coded
transposition, tensor amplification, or short Fourier construction.

Exact integer multiplication uses unsigned base-256 digits, padding
to >=len(a)+len(b)-1, convolution via two forward and one inverse NTT,
and integer carry reconstruction. Admission requires
min(len(a),len(b))*max_digit(a)*max_digit(b)<p, eliminating modular
ambiguity. Input width <=65536 bits, transform length <=16384. Zero
and sign handled explicitly. No float, no silent fallback.

Local direct-DFT and Python integer oracle: 344 checks (256 transform
and inverse checks, 88 integer multiplication checks). Five measured
sizes, randomized five rounds, Python full function timing including
transforms and carry. [Raw timing](fourier-layout-isolated.csv).
At 65536 bits: Python builtin 839.779 us, radix 130162.295 us, grid
133373.854 us. Grid was slower in all five cases, ratio 0.513--0.976.
No positive production speed claim. Keep experiment separate, not a
default scalar backend. The test/benchmark source is reproducible.

## Proof-to-implementation gates still required

1. Pin exact source revisions and formalization statements; independently
   replay the selected proof scope. Do not equate exact complex arithmetic,
   fixed tapes, and a random-access CPU.
2. Extract the actual coded address-rearrangement and butterfly motifs from
   the source, including finite certificates. Verify each on basis vectors
   over its specified field/ring. Count scalar preparation and routing.
3. Build native memory-layout baselines (radix, tiled transpose, cache-aware
   schedule); measure bytes moved and cache effects with matched full
   arithmetic. Then compare a faithful finite motif rather than a generic
   tiled FFT.
4. Compose verified short transforms and exact coefficient recovery with
   explicit root construction, padding, CRT/carry bounds, and cost for
   data representation. Reproduce the tape-machine proof recurrence
   including uniformity, alphabet, storage and all index work.
5. Establish practical crossover with native GMP/FLINT and dense random,
   adversarial and structured holdouts. If there is no measured advantage,
   retain the experiment rather than enabling it. An implementation of the
   full published sub-n-log-n algorithm, a proof of its claimed bit cost,
   and a CPU speedup remain OPEN.

This is a research baseline and acceptance plan, not completion of the
last two theoretical roadmap items.
