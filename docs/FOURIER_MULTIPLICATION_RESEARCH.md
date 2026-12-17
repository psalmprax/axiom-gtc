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

## Source-pinned finite motifs (additional research evidence)

Source snapshot [openai/math d8a83e9](https://github.com/openai/math/commit/d8a83e95f2784780115951f4e26343f0de305676),
December 14 release merge. Source sections fetched at that revision:
[repair.tex](https://github.com/openai/math/blob/d8a83e95f2784780115951f4e26343f0de305676/preprints/The-logarithmic-exponent-of-finite-Fourier-transforms-November-24-2026/build/repair.tex)
(blob 36bee65ff0264aba1c2204892a88462dc311ceaf) and
[kernel.tex](https://github.com/openai/math/blob/d8a83e95f2784780115951f4e26343f0de305676/preprints/The-logarithmic-exponent-of-finite-Fourier-transforms-November-24-2026/build/kernel.tex)
(blob beb61a0fc290887a2cf525744eba24639407a4d0).

`fourier_motifs.py` reproduces the binary three-query count predictor with
window [1,2] and the Hermite repair identity in the odd field F_998244353.
Three queries XOR individual address bits; their product XORs all three.
Eight independently populated rows use all eight shifts. At each
frequency exactly two exceptional rows occur. Two Vandermonde checks
recover their errors; four forward and four inverse length-eight Walsh
transforms on check rows, a Hermite lift and four predictor applications
produce the exact output. All 64 basis inputs and 500 seeded random
batches matched direct XOR reference. This verifies the finite identity
but NOT the asymptotic exceptional-row fraction (here 2/8), shared-pencil
routing savings, recursive algorithm or a CPU speedup.

The second motif constructs the binary label rectangle identity from the
kernel section: match-subset terms reconstruct p(distance), and free
rectangles cancel the remaining odd-distance entries. Over Q with exact
rational weights, all four lengths 2..5 passed complete identity-matrix
and orthogonality checks (4,8,16,32 labels; charged/free rectangle counts
4/8, 7/32, 32/128, 51/512). It verifies the finite routing coefficient
certificate, NOT the endpoint transform sharing or the full geometric
Fourier complexity result. 568 total local finite motif checks.

The full source-derived recursive construction, fixed-tape bit-cost
implementation and proof replay remain open. Next gate: build the actual
shared-query pencil using the quotient Gram coordinates, verify the
endpoint maps and compare charged/free call counts and data movement.

## Actual shared-query geometric pencil, finite binary instance

`shared_pencil.py` implements a finite specialization of the
source-pinned kernel section, beyond the previous rectangle coefficient
certificate. Parameters q=ell=2, label length L=2, four labels, Gram
rank two with directions e_0/e_1 indexed by label parity; three
distinguished axes and one auxiliary axis per half, one digit per axis.
Four independent rows of 256 field residues. The charged rectangles are
the two letter classes for each coordinate, weight 1/2. Free rectangles
connect opposite parity, weight -1/2. For each query j, charged transfers
enter common coordinates via exchanging j and the auxiliary axis for
odd labels; apply the pair kernels in both directions, then return to
destination coordinates. For a free rectangle the two directions are
orthogonal, so the two pair kernels factor into one auxiliary transform
at the source and one at the destination with a coordinate exchange
between them. Source and destination auxiliary transforms are shared
across the three weighted queries. The independent reference uses
a full Walsh transform, diagonal spectral multipliers and inverse.

All 1024 basis inputs and 30 random weighted batches passed exactly
over F_998244353. The finite schedule performs 32 pair-kernel calls
(24 charged + 8 shared free endpoints) vs 24 direct calls with three
nonzero weights. Hence NO total call-count or CPU speedup claim for
this instance. This is actual finite endpoint sharing, not the general
quotient-Gram/dual-basis machinery or large-parameter saving. The
general construction requires larger q,L,m, multiple digit columns,
matrix row weights and the recursive predictor/repair program;
the fixed-tape address interchange and uniform bit-cost proof are
still unimplemented. This is not a proof of the complete theorem.

## Finite coordinate plans and stronger direct comparator

Baseline 3b605df08136483422968008bec8aeb160458fb2.
Precompute the small coordinate exchange and pair-kernel block maps.
For the free rectangles of the four-label binary pencil, all sources
of a fixed parity have the same weight and destination class. By
linearity, sum those two source rows before their auxiliary transform,
share weighted coordinate exchanges, and transform once for the
destination class. This halves the free endpoint calls from eight
to four, reducing the three-active-query geometric schedule from 32
to 28 pair transforms. Zero weights are skipped.

A stronger direct comparator factors the common auxiliary transform:
K3 commutes with every Kj, so sum(cj K3 Kj) = K3 sum(cj Kj).
This needs 4*(active_queries+1) pair calls when any weight is nonzero,
or 16 calls for three. It is an elementary finite simplification,
not the general paper's geometric algorithm.

2148 local exact comparisons (1024 basis inputs and 50 seeded random
weighted batches for each of the two new routes) against the full
independent Walsh spectral reference. [Four matched medians](shared-pencil-plans-isolated.csv),
11 randomized arm-order rounds, same finite input, full Python
function including validation, reusable plans precomputed at import.
Two active queries: original 4835.596 us, optimized geometry
2001.855 us (2.416x), factored direct 676.238 us (7.151x).
The second three-query case: 6761.417 vs 2849.445 vs 859.809 us.
Despite improvement, the geometric route still loses to the stronger
direct baseline. Retain all three routes as research comparators.
No general recursive Fourier, tape complexity or sub-n-log-n
multiplication completion claim.

## Generalized finite count predictor and matrix-root pencil

Source pinned repair.tex (d8a83e9, blob 36bee65f). The new
fourier_general.py evaluates the finite binary count predictor using
the truncated Newton/binomial expansion on an ordinary-coordinate
XOR query pencil. It generalizes Vandermonde check recovery, Hermite
lift and g(P)X-PZ+FZ to m=2..7 with at most 16 exceptional rows per
frequency. Tested windows m=3 [1,2], m=5 [1,4], m=7 [2,5],
m=3 [0,3]. Respective check counts 2,2,16,0; conversion counts
8,8,64,0. Small windows do NOT satisfy the theorem's asymptotic
exception fraction; the finite-field Newton divisions do not implement
the integral ring generalization.

The separate matrix-root module constructs the paper's twisted shifts
S_i, Z on b**h independent rows and applies L=sum Z-prefix times S_i
exactly b times. b=2,4, h<=3, binary XOR query forms with arbitrary
field coefficients, m<=5. Independent spectral reference computes
sum of products of affine eigenvalues rowwise. 304 total exact local
comparisons (128 repair basis +12 repair random, 144 matrix basis
+20 matrix random). This verifies finite source lemmas, not the general
matrix-root expansion or recursive geometric scheduling. The predictor,
matrix-root and shared-pencil modules have not yet been composed into
the complete recursive Fourier algorithm; fixed-tape bit-cost proof
and general sub-n-log-n multiplication remain open.

## Composed finite geometry and spectral repair

fourier_composed.py combines existing source-derived components on
16 independent rows of 256 field entries. Each shift beta has two
rows, L(a,b)=(b,P_beta a) gives L^2=P_beta I. Its linear operator
is evaluated through the finite optimized geometric shared-pencil,
using row-scaled single-query transfers. The common spectral
coordinates are Walsh, query eigenvalues come from the distinguished
and auxiliary bit-pair products. Four exceptional rows per frequency
are corrected by four Vandermonde checks and the Hermite lift.
16 selected basis inputs (one per row) and six seeded random batches
matched an independent full spectral product reference. This is not
exhaustive basis validation. Each execution uses four predictor
applications, eight matrix-root stages, 16 full row conversions
and 576 geometric pair-kernel calls. The small construction does
not save total work; no recursive general geometric execution or
fixed-tape sub-n-log-n algorithm/proof audit is claimed.
