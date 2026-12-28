# AXIOM R17 — External QEC controls and simultaneous extraction

## Conclusions and scope

R16's exact `[[64,12,8]]` code is retained. R17 changes how its stabilizers
are measured, then discovers a coordinate-sheared second `[[64,12,8]]`
code with minimum stabilizer weight 8 instead of 12. No new code-distance record, universal fault tolerance, hardware
performance or quantum advantage is claimed. The 64-data/12-logical research
simulator is a structured classical computation. All comparisons below are
simulated physical Clifford/Pauli circuits, not results from an IBM device.

The first result is a **resource-controlled, low-noise comparison**:
at 92 total allocated qubits, AXIOM's simultaneous distance-8 extraction
had 62 strict block-restoration failures in 28,000 trajectories, versus
153 in 28,000 for the published IBM 72-data-qubit code compiled by our
same 20-ancilla streamed scheduler and observed-only recovery architecture.
IBM's full native schedule, which uses 144 qubits, remains the strongest
high-noise reference. Do not equate our 92-wire comparison with beating
IBM's published full implementation.

## 1. External references

- Bravyi et al., *High-threshold and low-overhead fault-tolerant quantum
  memory*, Nature 627, 778–782 (2024), [paper](https://doi.org/10.1038/s41586-024-07107-7),
  [reference source](https://github.com/sbravyi/BivariateBicycleCodes/blob/main/decoder_setup.py).
  The fetched reference source SHA-256 was
  `e919e1830b88468c5d257c0119656576a7999f92743dfeccd389a967524b3d2c`.
  Only the published polynomial terms and direction order were used;
  no upstream Python source executed or copied into AXIOM-GTC.
- 72-data and 144-data BB reference geometries use
  (A=x^3+y+y^2), (B=y^3+x+x^2), over the 6×6 and 12×6 translation
  groups. Independent scalar GF(2) reference masks are used so that
  the existing uint64/native execution and its source-pinned receipts
  remain unchanged. The reference schedule uses **all** published check
  rows, including dependent measurements, with 7 entangling layers
  and 9 isolated-round ticks. The original paper can overlap boundary
  measurements/preparations into an 8-tick steady-state cycle; here 9
  ticks are charged consistently for each isolated BB round.
- Yan et al., [OmniQEC preprint](https://arxiv.org/abs/2607.25865):
  reports BB improvements at 98 and 240 allocated physical qubits
  under its own per-logical/per-round metric. Its illustrated representative
  small codes include `[[48,4,8]]` and `[[58,2,7]]`, not a matched k=12
  comparison. Their [repository](https://github.com/GrahamYan/OmniQEC)
  at `ed4cd8af9b5844805fe235b4bf0af0931f725272` had only release-placeholder
  README files in code/ and data/. Candidate matrices, circuits and
  full implementation were not available to reproduce directly.
  We use its public BB references and tested physical error rates 0.002
  and 0.005 with a local BP+OSD protocol, not its unreleased
  candidate data. Do **not** compare our raw block-error numbers with its
  published per-logical/per-round LER.

## 2. Translation-cancellation schedule

For a two-block CSS code on finite abelian group (G),
(H_X=[A|B]), (H_Z=[B^T|A^T]), where (A,B) are the binary
convolution operators. Partition the directions of A into equal
sets (A_e,A_l). The X-check ancillas traverse (A_e,B,A_l);
the Z-check ancillas traverse (A_l,B,A_e) with inverse translations
and complementary data halves. At each paired time slot the two banks
access disjoint halves of the data block. For every overlapping
X/Z check pair, the two complementary data crossings associated with
a term pair ((a,b)) are ordered consistently; their binary coupling
parity cancels. Duplicate sums do not invalidate the parity argument.
Arbitrary batches of independent checks preserve the same ideal channel.
The implementation checks every physical measurement pullback and the
output stabilizer and logical observable channels, then checks all
single-Pauli input basis responses. Optional full-translate readouts
are physically measured, not inferred from hidden terminal syndrome.

R16 distance-8 uses 6 terms in A and 6 in B; selected checks have weight
12. Retaining its exact code:

| Variant | Data | Ancilla budget | Total | Base CNOT | Base ticks |
|---|---:|---:|---:|---:|---:|
| R16 sequential distance | 64 | 20 | 84 | 624 | 57 |
| R17 distance-20 basis | 64 | 20 | 84 | 624 | 42 |
| R17 distance-28 basis | 64 | 28 | 92 | 624 | 28 |
| R17 distance-52 basis | 64 | 52 | 116 | 624 | 14 |
| R17 distance-64 full | 64 | 64 | 128 | 768 | 14 |
| IBM 72 streamed | 72 | 20 | 92 | 360 | 32 |
| IBM 72 native | 72 | 72 | 144 | 432 | 9 |
| IBM 144 native | 144 | 144 | 288 | 864 | 9 |

The 20-ancilla variant offers the strongest **same-width** upgrade over
our own R15/R16 on the low-noise panel. The 28-ancilla variant is the
equal-total-wire external comparison. The 52-ancilla variant makes the
low-noise reliability point competitive with IBM 72 native at lower
width, but is slower and uses more CNOTs. Retain all as opt-in research
variants, not a global replacement.

## 3. Repeated adaptive, observed-only memory test

Same held-out four heterogeneous R15/R16 profiles (CNOT up to 3e-5,
including correlated idle and noisy recovery), actual physical conditional
probe/confirmation, herald rejection/retry and stateful beam-128.
8,000 three-cycle and 6,000 eight-cycle trajectories per design per seed.
R16's original seed panel reproduced; seven central variants then run
again with seed offset 171001. Counts are strict restoration failures
(nontrivial syndrome **or** logical residual, or abort), not standard
logical-only failure probabilities. No ideal terminal checks are available
to the runtime correction. 95% Wilson intervals below are descriptive
over the prespecified mixed strata, not universal noise or threshold bounds.

| Variant | 3-cycle (16,000) | 8-cycle (12,000) | Total /28,000 | Mean CNOT/cycle | Mean ticks/cycle |
|---|---:|---:|---:|---:|---:|
| R15 (84 wires) | 90 | 78 | 168 | 717.10 | 48.03 |
| R17 d8 (84) | 64 | 34 | 98 | 632.09 | 42.76 |
| IBM 72 streamed (92) | 82 | 71 | 153 | 365.90 | 32.56 |
| R17 d8 (92) | 38 | 24 | 62 | 629.39 | 28.51 |
| R17 d8 (116) | 25 | 27 | 52 | 628.32 | 14.40 |
| R17 d8 full (128) | 22 | 30 | 52 | 773.01 | 14.46 |
| IBM 72 native (144) | 31 | 24 | 55 | 434.27 | 9.20 |

- 84-wire R17 vs 84-wire R15: 41.67% fewer strict failures, 11.85%
  fewer extraction CNOTs, 10.97% fewer ticks, higher minimum code distance.
- Equal 92-wire R17 vs IBM streamed: 59.48% fewer strict failures
  (0.2214%, descriptive 95% interval 0.1728–0.2837%, versus 0.5464%,
  0.4666–0.6398%). R17 uses **72.0% more CNOTs**, but fewer ticks.
- 116-wire R17 vs IBM native 144: 19.44% fewer allocated wires,
  52 vs 55 strict failures. Intervals overlap; no superiority claim.
  IBM native has 30.9% fewer CNOTs and 36.1% fewer ticks than R17's
  116-wire variant. These are modeled resource counts, not latency.
- No zero-syndrome logical failure was observed in these seven two-seed
  arms; finite samples do not certify its absence.
- The other first-seed arms (including the lower-distance 62+2 geometry
  and IBM144) are retained in the raw receipts. All results, including
  worse configurations, remain available.

## 4. Independent external-decoder stress test

The second protocol uses the same fixed **base extraction** schedules, not
the adaptive low-noise recovery, across all designs, three rounds and noisy
destructive final data readout in each of two memory bases. Preparation,
readout, idle and CNOT total Pauli-fault probabilities are all p; no
correlated-idle channel in this separate test. CNOT errors are uniformly
distributed over the 15 nonidentity Paulis; idles over X/Y/Z.
The final data readout has binary flip probability p at every data site.
Preparations have their basis-flip channel. No perfectly measured terminal
syndrome is given to the decoder.

Differential detectors are constructed from explicit circuit signatures.
Every fault contributes its within-round readout flip h and subsequent
syndrome difference (s\oplus h). Final readout contributes the actual
terminal measured-check changes and logical-observable flips. A separate
forward replay of 2,816 three-fault cases with noisy boundary readouts
verified this detector construction. We use `ldpc==2.4.0` BP+OSD-CS
(order 5, max 40, serial minimum-sum) on sparse event columns.
The decoder's independent-column model is an approximation to mutually
exclusive categorical gate faults; samples are exact categorical draws,
not samples from the decoder's approximation. This is separate from the
adaptive panel; the raw rates cannot be directly compared with Section 3.
Source-level program timings are measured on shared CPU, not hardware
real-time decoding latencies.


## 5. Exact stabilizer-weight obstruction (new mathematical result)

The full binary stabilizer spaces of the R16 distance-8 code were enumerated,
not just a sample of generator products. The native audit uses two independent
traversals (Gray-code traversal and two half-span subset products), compares
their complete weight histograms, validates span dimension and counts, and
records the result. For each of X and Z there are exactly 67,108,864
stabilizer words (including identity) and exactly 64 words of minimum positive
weight **12**. The identical X/Z census includes no weight 1–11 stabilizers.
Therefore any nonidentity mixed stabilizer also has support at least 12
(the support is the union of X and Z supports). Any independent complete
52-generator stabilizer basis needs at least **624 data-check interactions**
when implementing each generator by a direct, one-interaction-per-supported-site
measurement. The R16 basis already attains this bound. This is not a bound
on arbitrary syndrome-extraction protocols, gauge-measurement designs,
shared ancilla-assisted parity factoring or code-changing transformations.

This explains why mere generator replacement cannot turn the current
distance-8 code into a weight-6-code circuit. The independent physical noise
benchmark also exposes the consequences of long, high-degree measurements
and approximate decoder inference. This motivates changing the physical coordinates rather than optimizing
only the old generator basis. Section 6 demonstrates a successful
weight-reducing coordinate transformation; shared parity/subsystem
measurements remain another open avenue.

## 6. Coordinate-shear discovery: preserve distance, lower intrinsic check weight

Over the ring GF(2)[x,y]/(x^4−1,y^8−1), the invertible block-column
shear replaces B with B+A*C; the dual opposite-axis block automatically
transforms by the inverse transpose. The second shear replaces A with
A+B'*D. The geometry's logical count remains 12, but the physical distance
is not invariant under these transformations; it must be certified again.
The exact search considered every element of the corresponding translation
span cosets: 1,048,576 in the first B coset, 2,097,152 in the first A
coset, and 2,097,152 in the second A coset. Among the 16 and 40 first-stage
minimal-weight endpoints, eight in each direction retained distance >=8;
eight of 40 second-stage minimizers retained >=8. No random lucky sample
or distance inferred from code equivalence.

The chosen two-shear endpoint has polynomial supports:

- A = x*y^2 + x^2*y^2 + x^2*y^7 + x^3*y^3
- B = y^2 + x + x*y^7 + x^2*y

Using the mask convention bit (8*i+j) for x^i*y^j, these are
A=142869504 and B=164100. The original A=268501412, B=3217412,
and explicit shear masks C=136056131, D=117702922 independently replay
the two polynomial identities. Exact CSS X/Z distance certificates give
8/8 at both intermediate and final selected endpoints. The full stabilizer
weight census (two traversal algorithms, each 2^26 per axis) confirms that
the minimum nonzero stabilizer weight changes **12 → 10 → 8**.

| Geometry | Data | Logical | Exact X/Z d | Min check weight | Direct CNOT lower bound |
|---|---:|---:|---:|---:|---:|
| Original distance-8 | 64 | 12 | 8/8 | 12 | 624 |
| One shear | 64 | 12 | 8/8 | 10 | 520 |
| Two shears | 64 | 12 | 8/8 | 8 | 416 |

The actual independent generator basis attains each direct bound.
A further arbitrary single polynomial shear from either side of the
selected weight-8 endpoint has minimum coset weight 4 (full 2^21
enumeration each), so no immediate single shear lowers total check weight
further. This is a bounded local obstruction, not global optimality.
The resulting code is not claimed to be new to the scientific literature.

The weight-8 endpoint supports the translated simultaneous circuits from
Section 2. At 116 total wires it requires 416 CNOTs and ten ticks per base
round; at 92 wires it requires 416 and twenty ticks; at 84 wires it uses
416 and thirty ticks. These are explicit physical gate schedules, verified
by exact pullbacks and complete input basis tests.

The two-seed observed-only panel for the sheared code (same noise as
Section 3) is now complete:

| Sheared variant | Total qubits | 3-cycle /16,000 | 8-cycle /12,000 | Total /28,000 | Mean CNOT/cycle | Mean ticks/cycle |
|---|---:|---:|---:|---:|---:|---:|
| Shear-20 basis | 84 | 62 | 34 | 96 | 421.16 | 30.52 |
| Shear-28 basis | 92 | 32 | 31 | 63 | 419.76 | 20.38 |
| Shear-52 basis | 116 | 26 | 13 | 39 | 418.65 | 10.26 |
| Shear-64 full | 128 | 19 | 18 | 37 | 514.69 | 10.26 |

At matched 84-wire budget versus R15: 42.86% fewer strict failures,
41.27% fewer mean CNOTs and 36.46% fewer mean ticks. At 92 wires
versus the streamed IBM code, 58.82% fewer strict failures and 37.41%
fewer ticks, but about 14.7% more CNOTs. At 116 wires versus BB72
native, the point count 39 versus 55 favors AXIOM, with fewer total
wires and mean CNOTs, but overlapping 95% Wilson intervals and more
ticks. This is not a robust general win. The fresh seed reproduced
the improvement over our old 116-wire geometry (19 vs 26 failures).
No zero-syndrome logical failure was observed in the sheared adaptive
runs.

The independent BP+OSD stress test already shows a large improvement
relative to our original distance-8 code with the same 116-wire budget,
and the remaining gap to the full BB72 reference:

| Same decoder, 2,000 basis-specific shots (1,000 per basis) | p=0.002 block failures | p=0.005 block failures |
|---|---:|---:|
| Original distance-8, 116 wires | 392 | 1,675 |
| Sheared distance-8, 116 wires | 32 | 624 |
| IBM 72 native, 144 wires | 7 | 193 |

The shear lowers block failures by 91.84% at p=0.002 and 62.75% at
p=0.005 compared with our matched original code, but BB native remains
better at both error rates. The 116-wire shear uses 19.44% fewer allocated
wires than full BB72 and 3.70% fewer base CNOTs, but one more isolated
tick. These measured comparisons establish a concrete internal advance,
not a universal superiority claim.

The full redundant 128-wire sheared variant yielded 29/2,000 and
445/2,000 block failures at the two rates. The equal 92-wire shear
yielded 247/2,000 and 1,636/2,000, substantially better than the
streamed BB reference (626/2,000 and 1,955/2,000) yet still unsuitable
for the high-noise target. The original R15 and original full-check
distance designs were diagnostically curtailed at p=0.005 after
300 and 400 shots per basis respectively, with 600/600 and 677/800
block failures. These bounded prefixes are retained separately; they
are not silently counted as complete 1,000-shot-per-basis panels.

Total experimental evidence: **378,000 adaptive trajectories**, **40,000
basis-specific BP+OSD memory trajectories**, and **1,400 additional
bounded diagnostic shots**. These exclude separate deterministic geometry,
detector and regression tests and the 6,000 exact repeated wide-reference
trajectories. A lower-noise internal benchmark is improved; the decisive
remaining challenge is high-noise logical reliability against IBM's native
circuit. Further research should target fault propagation and decoding on
the weight-8 geometry, or new lighter geometries, rather than relabeling
the same physical experiment.

## Reproduction / retained evidence

- `src/axiom_gtc/external_bicycle_qec.py` — public BB reference construction,
  general translated dual-axis compilation, opt-in adaptive runtime
  `parallel_geometry_spacetime_circuit()`.
- `scripts/audit_external_qec_r17.py` — independent exact distance
  (BB72 X/Z 6, AXIOM distance X/Z 8, AXIOM risk X/Z 6; BB144 X/Z lower
  bound 7 locally, published distance 12), complete basis and fault replays, including new sheared codes.
- `scripts/search_translation_shear_r17.py` and `scripts/search_second_shear_r17.py` — exact coset search and certified transformation replay.
- `scripts/audit_stabilizer_weight_r17.py` — complete native weight census
  with independently matching traversal histograms.
- `scripts/benchmark_external_qec_r17.py` — adaptive simulation; frozen
  prior model and seed, fresh seed-offset replay.
- `scripts/benchmark_external_qec_bposd_r17.py` — optional independent
  BP+OSD protocol; dependency pins in
  `scripts/requirements-external-qec-r17.txt`.
- `scripts/audit_external_detector_r17.py` — forward-replay detector audit.
- `scripts/summarize_external_qec_r17.py` — receipts/intervals.
- `docs/evidence/axiom-r17-external-qec/` — raw results, exact geometry,
  stabilizer histogram, shear-search receipts, tests and summary. Earlier source-hashed native
  benchmarks are **unchanged**; extending the original MultiCSSCode caused
  two expected source-hash validation failures in the first test pass.
  We reverted that change and introduced a separate scalar reference
  geometry rather than changing the old receipts. Final regression:
  **73 passed**, including R17 entry-point and BB reference tests.
  6,000 external-arm trials independently repeated after the scalar
  refactor reproduced exact counts and branch actions.

No deployment, competition submission or physical experiment changed.
