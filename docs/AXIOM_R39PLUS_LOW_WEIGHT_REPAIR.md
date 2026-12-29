# R39+ low-weight domain diagnostic and optional runtime-mask root phase

**Research candidate only. No official decoder, competition input, R39 binary,
or frozen benchmark change.** The previous optimized decoder has a correctness
gap outside its distributional test panel. The mathematical domain repair
and partial runtime-mask coherent lowering below are verified, but are **not**
a repaired full-size complete KMB.

## Direct inherited-defect evidence

The independent official R39 192-lane stratified test covers legal planted
weights 0–35 deliberately instead of drawing weights from the competition
distribution. Every one of 90 weight 1–17 lanes failed restoration, all 96
weight 18–35 lanes passed, six weight-zero lanes restored (one raw phase error).
No alternative interpretation of the masks is sufficient: the observed
failure includes hundreds of syndrome-bit changes per low-weight lane.

A fresh independent 64-lane panel (seed 39004570, 2 of each weight 1–17;
all other weights 0 and 18–35 included) was emitted against identical named
registers of SHA-pinned raw R37 and R39. The same independent native signed
basis-branch evaluator produced the **same restoration failure bitmask
9007130535526398** in both: exactly all 34 lower-weight cases and no others.
The two raw native phase counts differ and even some restored lanes have
native phase disagreement; these native phase observations are not official
phase evidence and no successful phase equivalence is inferred from them.
This confirms the restoration defect predates R39's physical wire-frame
rewrite. The archived R37 and R38 proof history points back to an opaque
user-supplied decoder, not a fully recovered algorithmic source generator.
The precise original failing algorithmic stage is therefore unlocalized.

The official DQI tridiagonal distribution (m=4095, l=35, q=4096, r=2016)
places only 7.712609753985087e-7 probability on weights 1–17, ~0.00316
expected in 4,096 independent draws and ~0.079 in 102,400. Hence lack of
observed low-weight failures in official-distributed samples is no evidence
of low-weight correctness. This calculation uses the unchanged official
formula; no altered competition verifier or scoring is proposed.

## Mathematical alternatives

The independent host polynomial and field calculation constructs a fresh
syndrome using bitwise GF(4096) multiplication with modulus 0x1053, checks
the degree and exact root set by Berlekamp–Massey and Chien search, then
compares R41 complete Laurent quotient reconstruction/inverse and R45/R46
projective interpolation with the generic guard and its existing
allow-tail zero-pivot chart. Full error magnitudes, not just phase bits,
are compared with independently planted nonzero values.

- 192 exact frozen R39 weight-stratified cases + 102 fresh forced-gap
  cases (first nonzero syndrome at 1, midpoint or weight for all w=1..35).
- R41 dynamic full quotient: 294/294 exact roots/amplitudes and exact
  original syndrome restoration; independent BM degree/root set 294/294.
- R45/R46 projective generic guard: 8 exact, 286 explicit refusals
  (187/192 original, 99/102 forced cases refuse).
- R45/R46 word-level swap chart: 294/294 exact amplitudes, including
  weight zero and forced leading gaps. This is not a coherent reversible
  implementation of zero-pivot extraction.

Thus the low-weight obstruction is not inherent in the finite-field
problem, and safe repair means computing the dynamic-degree rational
representation and uncomputing it correctly, not appending a phase
correction to already corrupted syndromes.

## Runtime-classical masks on the R43 dynamic rational bank

R43's earlier fully emitted 887-wire research oracle handles dynamic
quotient degrees, but baked a single mask into its root phase. Its native
full-size cost was 13,925,642 CCX before R44 optimization; R44 optimized
13,490,502. Neither is competitive with 317,271 static R39 T-like gates;
the accounting and interface differ.

For padded P,Q with Q monic, at each nonzero root x use
(e=P(x)/(x Q'(x))). Both P,Q are padded by x^(35-t), preserving this ratio
at nonzero roots even for w=0. R43's coherent root chart computes
P(x), Q(x) and xQ'(x) in-place. Keep old inverse and root flag. For GF4096
rank terms (u,v,c), compute h=(u·P)(v·inv(xQ')), apply CZ(root,h) conditioned
by the runtime **classical** mask parity (mask·c), then HMR h and repay
the measured phase with CZ(u·P,v·inv(xQ')) conditioned by the measurement
bit. Invert all linear frames and inverse/root computation. No syndrome
Z-basis measurement; no extra quantum wire; zero masks naturally give
zero desired phase. All terms are exact bilinear identities. PCZ guard
parities are an abstract research IR, not yet lowered to official KMB.

### Signed gates actually replayed

| Actual replay | Lanes | Width | CCX | HMR | Error |
|---|---:|---:|---:|---:|---:|
| GF8 n=4 dynamic transcript/packed/scan/reverse |1,079|27|2,044|42|0|
| GF8 n=6 dynamic transcript/packed/scan/reverse |13,084|33|4,718|42|0|
| GF4096 padded root blocks, 8 locations |576|887|1,728|336|0|

Every correctable small-domain syndrome is covered once with independently
varied random masks (including zero). Large-field inputs are separately
constructed padded P,Q banks, tested 280 root and 296 nonroot lanes across
8 locations, including all weights 0–35 and mask-zero lanes. Each site
uses 216 CCX and 42 HMR versus R43 fixed nonzero-mask 198 CCX; the
full 4095-location runtime scan and full dynamic synthesis have **not**
been emitted/replayed together. The old R43/R44 dynamic general
synthesis remains very expensive. R46 low-cost extraction/synthesis and
derivative normalization, coherent swap-chart zero pivots, integrated
width, actual KMB lowering, official verification and competitive
performance remain open.

## Reproduction

From GTC root with NumPy and Python, no other installation required:
```sh
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:scripts python scripts/benchmark_r39plus_lowweight.py benchmarks/r39plus-lowweight/frozen-r39-panel.json /tmp/word-diagnostic.json
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:scripts python scripts/benchmark_r39plus_runtime_root.py /tmp/runtime-root.json
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:scripts python -m unittest discover -s tests -p test_r39plus_runtime_root.py -v
```
For the independent ancestor test provide authorized raw R37/R39 binaries
with the recorded SHA-256, exact AXIOM-LOOP native source header matching
the receipt, and g++:
```sh
PYTHONPATH=src:scripts python scripts/benchmark_r39plus_ancestor.py /authorized/R37.kmb /authorized/R39.kmb /tmp/ancestor.bin /tmp/meta.json
g++ -std=c++17 -O3 -I /authorized/axiom-loop/scripts/native scripts/r39plus_ancestor_native.cpp -o /tmp/ancestor
/tmp/ancestor /authorized/R37.kmb /tmp/ancestor.bin
/tmp/ancestor /authorized/R39.kmb /tmp/ancestor.bin
```
The archived raw phase outcome is retained, not used as a correctness
claim. All source/receipts are additive. No remote push by this study.
