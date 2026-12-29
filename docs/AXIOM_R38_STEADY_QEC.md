# AXIOM R38 — steady-state syndrome extraction co-design

**Finding:** an independently replayed physical circuit redesign reduced the
R18 memory block failure rate at p=0.005 by 34.62%, while preserving the
finite three-round detector-fault-distance lower bound of five and using
four fewer physical wires. It does **not** beat the native IBM BB72
reference at that rate. The low-noise comparison is inconclusive.

## 1. Architecture

R18 cross2 measures 32 X and 32 Z translations each round on the
existing 64-data-qubit, 12-logical-qubit weight-8 CSS code. The underlying
code is preserved, including all 52 independent stabilizers. We change
the physical extraction architecture, not the code distance.

* Select redundant checks greedily to minimize squared data-check
  coverage imbalance, keeping every independent stabilizer. Candidate
  sizes 56, 60 and 64 are jointly evaluated over both memory bases. No
  oracle chooses based on an individual shot or the memory basis.
* Merge a readout-only round boundary tick with the next prep-only tick.
  Same-wire, same-basis read/reset becomes a physical Stim MR/MRX
  instruction with independent measurement-flip and preparation-flip
  channels. Different wires can overlap readout and prep. Nonmatching
  basis or nonboundary gates are rejected, not coalesced.
* Fold destructive final data measurement with the last ancilla-readout
  tick after all data interactions complete. Readout remains noisy;
  no ideal terminal syndrome is added. Recompute all active-wire idle
  locations from the physical lifetimes, rather than deleting noise
  events after sampling.

**Timing model:** read/reset can share one physical device tick; the
measurement/read-reset operation may be longer than a nominal CNOT tick
on a real device. This is a declared timing abstraction, not a measured
hardware result. The same fusion and folding are applied to the IBM
reference, whose disjoint prep/read banks can already overlap. The old
isolated references are retained exactly for reproducibility.

The reduced schedule has a separate exact Heisenberg pullback certificate
for every check and all stabilizer/logical channel operators. The
underlying code and k=12 are unchanged. Without idle noise, all nonzero
detector/observable marginals match the old independent Stim exporter
exactly under the actual noisy gate, prep and readout channels. The
isolated mode also matches with positive idle noise. Correlated idle
noise is explicitly refused in this new exporter; no noise is silently
discarded.

## 2. Preregistered development and holdout

Development was frozen in `docs/evidence/axiom-r38-codesign/preregistered.json`
before drawing samples (commit f6b2dad). The 2,400 shots use p=.005; each
candidate receives 400 shots in each basis. The winner is selected by
the sum of failures, independently of holdout truth.

| Candidate | Total wires | CNOTs/3 rounds | Failures /800 |
|---|---:|---:|---:|
| Full fused (64 checks) | 128 | 1,536 | 111 |
| Reduced fused (56 checks) | 120 | 1,344 | 95 |
| Reduced fused (60 checks) | 124 | 1,440 | **82** |

The 60-check candidate is selected and frozen. All trials use the
same optional pinned independent Stim/Tesseract software (see
`scripts/requirements-independent-qec.txt`). They use actual three-round
physical extraction, total CNOT depolarization, prep, readout and idle
probability p, and noisy final destructive data measurement. Ideal
initial logical preparation is assumed. The independent bounded
Tesseract decoder configuration is the exact R34 setting: one index
order, pqlimit=5000, det_beam=10, fixed seed 293031, base sparsity degree
three. All columns and logical bits are retained. The metric is a
basis-specific block failure (any incorrect logical bit), not strict
adaptive restoration, logical gate error, or code capacity.

| Architecture | Wires | Data | Logical | CNOT | Idle | Prep/readout each | Extraction ticks |
|---|---:|---:|---:|---:|---:|---:|---:|
| R18 isolated | 128 | 64 | 12 | 1,536 | 384 | 192 | 30 |
| IBM BB72 isolated | 144 | 72 | 12 | 1,296 | 648 | 216 | 27 |
| IBM BB72 equally fused | 144 | 72 | 12 | 1,296 | 432 | 216 | 25 |
| **R38 reduced fused** | **124** | **64** | **12** | **1,440** | **288** | **180** | **28** |

Numbers count three extraction rounds. Final destructive data readout
adds 64 or 72 noisy measurements; in fused mode it shares the last
tick rather than occurring after it. Relative to R18, R38 removes
96 CNOTs (6.25%), 96 idle locations (25%), 12 prep and 12 ancilla readouts
(each 6.25%), two extraction ticks and four allocated wires (3.125%).
R38 still uses more CNOTs and extraction ticks than the equally fused
IBM circuit despite using 13.89% fewer allocated wires.

Fresh holdout results: 24,000 physical shots total (separate independent
seeds; each arm measured in both axes). Two-sided Fisher tests compare
the selected arm with R18 and the equally fused IBM reference, with
Holm adjustment across four comparisons.

| p | R18 isolated | IBM isolated | IBM equally fused | R38 reduced fused |
|---:|---:|---:|---:|---:|
| .002 | 18/4,000 (0.45%) | 4/4,000 (0.10%) | 9/4,000 (0.225%) | 10/4,000 (0.25%) |
| .005 | 364/2,000 (18.2%) | 121/2,000 (6.05%) | 110/2,000 (5.5%) | **238/2,000 (11.9%)** |

At p=.005 the R38 reduction vs R18 is 34.62%, Holm-adjusted p=8.86e-8.
Wilson 95% interval: R38 10.553–13.393%; R18 16.570–19.951%.
The strongest equally fused IBM control remains significantly better:
5.5%, Wilson 4.583–6.587%, adjusted p=2.42e-12. At p=.002 the improvement
against R18 is **not statistically established** (adjusted p=.3683,
overlapping intervals) and the equally fused IBM comparison is also
inconclusive (adjusted p=1.0). The IBM isolated arm observed four
failures vs nine with fusion at .002; these independent small counts
are not evidence fusion necessarily degrades that circuit.

The R38 high-noise decoding time was 62.07s versus R18 70.51s and
IBM fused 25.49s on the shared CPU. These timings are observational,
not real-time hardware decoder latency guarantees. PyMatching strict
graphlike decomposition refused these hypergraphs; no dropped edges
or approximation were used to claim a comparison.

The geometry selection experiment compares only the **combined**
check-pruning and boundary-fusion change with the old R18 schedule.
It does not attribute the entire gain to either intervention alone.
Results provide finite memory evidence at two uniform modeled rates,
not a threshold, not a demonstration of physical fault-tolerant logical
gates, and not a universal advantage.

## 3. Physical fault-distance floor retained

An independent Stim explicit physical error explanation identifies all
nonzero projected signature classes and their actual physical fault
locations. The signature set is checked against the full detector error
model, then all unordered distinct pairs are examined for equal detector
syndromes with different logical labels. Absence of a collision implies
no up-to-four-fault undetectable logical event in this circuit; the
collection contains every nonzero single-fault signature, so the enlarged
set also covers the actual distinct-location fault cases. If a collision
appears, the auditor only records a witness when the paths are assigned
distinct physical locations. It never asserts a lower bound from an
incompatible witness.

| Arm | X axis | Z axis | Pairs per axis |
|---|---:|---:|---:|
| R18 isolated | >=5 | >=5 | 990,528 |
| IBM isolated | >=5 | >=5 | 662,976 |
| IBM equally fused | >=5 | >=5 | 662,976 |
| R38 reduced fused | **>=5** | **>=5** | **875,826** |

The result includes noisy final data readout. It is not a new
mathematical code distance nor a proof about arbitrary logical gates.
In particular, no witness of exact distance five was sought.

## 4. Geometry-aware decoder traversal: negative result

A separately preregistered exploratory test asks whether the topology
of detector fault incidences can improve the bounded decoder without
increasing its budget. It constructs literal detector permutations
from sparse-fault incident count/mass, greedy hypergraph minimum fill,
and reverse detection time. None uses labels in constructing the
permutation. The selected R38 60-check development samples were decoded
with identical Tesseract settings, one literal order each.

| Order | Failures /800 |
|---|---:|
| R34 index | **82** |
| Rare detector first | 85 |
| Min-fill | 87 |
| Reverse time | 89 |

The index route exactly reproduces original bounded Tesseract predictions
on the development samples, and exactly reproduces the selected 6,400
primary holdout prefix predictions across all four arms, both rates and
both axes. The alternatives are not promoted; a
reasonable structural heuristic is not automatically a reliable decoding
advantage in a bounded search. All negative findings are committed.

## 5. Reproduction

From the repository root with optional external dependencies installed
(`scripts/requirements-independent-qec.txt`):

```bash
export PYTHONPATH=src:scripts
python scripts/benchmark_r38_codesign.py --out docs/evidence/axiom-r38-codesign --phase development
python scripts/benchmark_r38_codesign.py --out docs/evidence/axiom-r38-codesign --phase holdout
python scripts/audit_r38_steady_distance.py --out docs/evidence/axiom-r38-codesign/fault-distance.json
python scripts/benchmark_r38_detector_order.py --out docs/evidence/axiom-r38-codesign --phase development
python scripts/benchmark_r38_detector_order.py --out docs/evidence/axiom-r38-codesign --phase holdout
python scripts/verify_r38_codesign_receipts.py --out docs/evidence/axiom-r38-codesign
python -m pytest -q tests/test_r38_steady_memory.py tests/test_r38_detector_order.py tests/test_independent_stim_memory.py tests/test_correlated_detector_r18.py
```

All 22 primary rows preserve compact sampled detector, logical truth and
predicted bit arrays, with SHA-256, exact circuit/DEM hashes, decoder and
tool versions. The independent receipt replay regenerates the same
26,400 physical samples from pinned Stim seeds and verifies exact
arrays/counts. Focused R38 and prior R17/R18 independent memory regressions
passed **26/26** tests. The only warning was a pytest plugin deprecation.
Raw samples are not used in candidate selection before
the designated development panel. The historical R18 and R34 sources,
receipts and defaults remain unchanged; this is a separate opt-in
research route. The next frontier is stronger high-noise decoding and
alternate low-weight check geometry; the current result is not grounds
to replace a physical IBM reference or to claim new quantum hardware.
