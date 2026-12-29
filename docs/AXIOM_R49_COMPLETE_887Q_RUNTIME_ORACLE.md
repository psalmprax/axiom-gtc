# R49: a complete 887-wire dynamic research oracle with runtime masks

**Correctness fallback, not the competitive candidate.** R39+ remains the
frozen complete-decoder research comparator (900Q, 317,207 static
Toffoli-like gates). R48 remains the substantially cheaper but incomplete
projective architecture. This R49 study joins earlier exact dynamic Laurent
synthesis and runtime-mask normalization into an actual complete signed
research oracle. No default, competition input, KMB submission, or stage
change. The native output is a literal gate-macro expansion rather than an
official KMB artifact; no official verifier score or arbitrary dense
state-vector/hardware execution is claimed.

## 1. End-to-end algorithm and scope

R43's dynamic bidirectional quotient register maps any legal 70-word
GF4096 syndrome to a proper rational transform (P(x)/Q(x)), retaining a
degree register. Pad both by (x^{35-t}), where t is the actual error
weight. At every nonzero root r of the padded Q, the ratio
(P(r)/(r Q'(r))) is the corresponding error magnitude. No host
degree selection occurs: the coherent R43 transcript, packed synthesis
and padding are the same fixed gate stream for all inputs. Padding
adds only the zero root, which the scan never queries.

Earlier R43/R44 complete native tests baked a single mask into their root
scan. R39+ separately demonstrated a runtime rank-contraction phase
stage on small complete oracles and eight full-field location blocks.
Here they are composed for all 4,095 locations and 49,140 independently
varied runtime classical mask bits per shot. Root normalization occurs
via actual reversible derivative inversion on the padded rational bank,
not a supplied normalized evaluator, and all gate operations are
uncomputed. Hence neither R46's nonzero projective pivot promise nor its
exceptional synthesis gap is required by this alternative. R48's
distinct contextual missing-symbol representation is not lowered here.

### Compact emitted stream

The 6,550,874 forward macro records are byte-identical to R43's SHA-pinned
stream; each GF4096 multiplication and controlled multiplication expands
the literal rank-product template into CX/CCX/SWAP gates. The 4,095-location
scan replays the emitted chart, runtime phase and advance templates,
with each site's explicitly emitted nonzero monic coefficient. The
independent C++ interpreter executes **all** primitive gates; it never
evaluates a finite-field multiplication as a shortcut. X-measurements
are sampled in the signed bit-slice model, reset their target, and
apply the exact parity debt gates. The initial raw syndrome, currently
stored degree metadata, and all quantum scratch are checked and restored.
The optimized emitted stream totals about 49 MB before compression.
No precomputed polynomial or evaluator is supplied to the executable.

## 2. New optimized runtime dual root phase

For inverse derivative word Y, numerator P, root flag z and classical
mask m, the phase exponent is z times the bit inner product of m with
P·Y. Instead of 42 rank-product ANDs, compute d=12 classically selected
linear parities
[
  L_i(P;m)=igoplus_j P_j,langle m, e_i e_jangle.
]
Then the exponent is (igoplus_i zY_iL_i). Compute L_i in a clean
existing routing helper by PCX parity-controlled CNOTs, compute z·Y_i
in a second helper, mark CZ, X-measure/reset that AND and repay the
measurement-conditioned phase on z,Y_i. Undo L_i with the inverse
PCX stream. The inverse field-computation scaffold is not overwritten.
Use R46's measured selector to compute and erase the root flag,
repaying every conjunction's X-measurement sign with PCZ. All new
identities hold for arbitrary masks including zero. No Z-basis data
measurement.

All 1,728 trilinear GF4096 coefficients compared against independently
implemented polynomial multiplication with reduction 0x1053. Exhaust
all 4,096 local GF8 P,Q,derivative,mask tuples, including zero derivative
(inv0 convention); additionally exhaust all 1,079 legal GF8 syndromes
with varying runtime masks through complete forward/scan/reverse.
Three regression tests pass. Root stage goes from 216 to 165 CCX/site,
a saving of 208,845 CCX over the complete scan; explicit PCX introduces
a classical-control tradeoff. This optimization is combined with the
previously checked R44 rolling rank-product expansion, conservative
bounded involution cancellation and shared-input macro batching.

## 3. Actual complete native replay

Frozen 90 adversarial R46 examples (exact locations, magnitudes and
forced initial zero-node count rechecked against the historical receipt)
plus 38 fresh cases, including every weight 0–35 and edge symbols.
Two independent 64-lane batches use genuinely different runtime masks,
including zero-mask and one-site controls. An independent polynomial
construction from planted errors checks all 128 midpoint P,Q banks and
degree metadata; no gate-generation recurrence is used in that check.
All 128 matched expected masked phases, restored all syndrome/scratch,
and had no failures in either arm.

| Actual expanded complete research stream | Rank-root baseline | Optimized dual-root + R44 |
|---|---:|---:|
| Addressed width |887|887|
| CCX |13,999,352|**13,355,367**|
| CX |233,597,526|**87,750,118**|
| X |2,246,152|2,113,504|
| SWAP |1,660,588|1,660,496|
| CZ |0|49,140|
| HMR |171,990|135,135|
| PCZ |343,980|135,135|
| PCX |0|1,179,360|
| Phase/restoration errors |0/128|0/128|

Optimized CCX −4.60%, CX −62.44%, HMR −21.43%. Two native negative
controls: changing the expected masked sign rejected exactly one phase
mismatch; deleting one of the 12 desired CZ operations from the repeated
root template (4,095 actual phase gates omitted) produced 31 wrong
phase bits in the first 64 lanes while restoring all values. This
rules out the runtime-mask sign being disconnected in that test.

These are modeled exact signed basis/measurement branches, not physical
error-rate data. The 128 cases are deliberate adversarial/stratified
coverage, not a probability-estimation or official-score sample.
The arithmetic reason for correct behavior throughout the legal degree
domain is the previously derived dynamic rational recovery, nonzero
root scan, and exact reversible inverse/phase restoration; exhaustive
all-field syndromes and all full-size HMR transcripts are not enumerated.

## 4. Decision and remaining blockers

Complete dynamic R49 costs about **42.10 times** R39+'s static
Toffoli-like count, under different implementation interfaces. Even
though its addressed width 887 is below 889 and it addresses the
historical low-weight failure on these samples, this is **not** a
competitive replacement. The result is a concrete end-to-end research
correctness comparator, not a promotion over R39+. This study refutes
the idea that a narrow complete research phase algorithm is impossible,
but does not demonstrate a narrow competitive decoder. The missing
R48 coherent evaluator normalization and compact contextual
exceptional-pivot synthesis, actual full official-compatible emission,
and resource/phase verification still need to be solved.

## Reproduction

From GTC root, Python+NumPy and g++:
```sh
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:scripts python -m unittest discover -s tests -p test_r49_runtime_oracle.py -v
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:scripts python scripts/benchmark_r49_runtime_oracle.py --out /tmp/r49-base --receipt /tmp/r49-base.json
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:scripts python scripts/benchmark_r49_runtime_oracle.py --out /tmp/r49-opt --receipt /tmp/r49-opt.json --optimized
```
Original Kickmix not needed for this research macro replay. Independent
C++ source, immutable template hashes and phase/state receipts are
included; generated large streams are reproducible locally and not
required in Git. Native output does not pretend to be official KMB.
