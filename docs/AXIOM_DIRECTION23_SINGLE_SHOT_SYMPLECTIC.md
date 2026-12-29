# Directions 2–3: finite confinement and exact circuit fault matrices

Research-only; baseline R40/R38 frozen, no default route changed. This implements two independent experimental diagnostics, not the complete algorithms or proofs in the papers.

## Primary sources and admissibility

- Zhao, Han, Liu, [arXiv:2612.22323v1](https://arxiv.org/html/2612.22323v1), 14 December 2026. Their general circuit-noise single-shot theorem requires a linear-confinement family (reduced weight is minimum Pauli support across the same measured syndrome), confinement radius and distance growing at least logarithmically, bounded-degree local extraction, and a connected-region closeness-weight shadow decoder with contraction/compatibility assumptions. It allows arbitrary local bounded CPTP deviations and an ideal terminal recovery. The bound scales as min(1, CTn(p/p*)^(c min(t,d))) within the theorem's assumptions. No finite code or Hamming-shadow surrogate here certifies an asymptotic threshold or the theorem's decoder.
- Ghosh, Boche, Tanggara, [arXiv:2610.03429v3](https://arxiv.org/html/2610.03429v3), revised 29 October 2026. Their operator-algebraic recovery and symplectic detection/logical maps motivate the independent literal Pauli response matrices H and L, kernel separation and circuit fault distance. Their general quantum-output recovery/SDP is not implemented here.

## Direction 3: independent literal Clifford circuit response

The reverse algebraic evaluator constructs packed detector/logical columns directly from physical Clifford, reset and readout operations, independently of Stim's detector error model. It includes actual alternatives of depolarizing and correlated categorical channels; mutually exclusive alternatives share original physical locations. It also emits individual X/Z coordinate columns for per-qubit noise, but does not expand multi-qubit correlated alternatives into fictitious independent locations. A join of all one- and two-signature combinations excludes any detector-invisible measured-logical response from ≤4 fault events when no collisions occur. If collisions do occur, witnesses require distinct compatible physical locations. This is basis-specific destructive memory, not a full quantum channel metric.

24 circuits: three arms × one/three rounds × two matched noise profiles × two basis axes. All nonzero signatures and grouped physical location sets match the independent Stim explainer in every case. A separate literal forward fault-injection replay sampled 184 alternatives (736 deterministic shots), complete agreement. Lower bounds or witnesses from the matrix census:

| Architecture | Wires (data + ancilla) | Independent profile, 1 & 3 rounds | Heterogeneous correlated profile, 1 & 3 rounds |
| --- | ---: | --- | --- |
| R40 layout 0 | 116 (64+52) | >=5 both axes | >=5 both axes |
| R38 fused | 124 (64+60) | >=5 both axes | compatible weight-4 witness both axes |
| IBM bicycle reference |144 (72+72)| >=5 both axes | compatible weight-4 witness both axes |

Uniform profile .005 for gate/prep/readout/idle. Heterogeneous profile: gate .004, prep .002, readout .008, idle .0015, correlated idle .0003. Correlation is a modeled local pair channel on each arm's native layout; no hardware calibration. One-round memory includes noisy terminal destructive readout, not sustained single-shot QEC. These are exact finite circuit fault floor results, not logical error probabilities or universal superiority. Witnesses in matrix receipts are algebraic checks, not all individually replayed as deterministic whole patterns.

## Direction 2: finite confinement and bounded observed-only Hamming surrogate

Exact minimum reduced-weight syndrome enumeration over all general input Pauli support ≤3; no sampling. kappa is maximum reduced weight / measured syndrome weight up to radius t. The full-check R18 control uses 128 total wires. Finite adversarial census covers zero or one data Pauli and zero or one syndrome bit flip, not all circuit-fault alternatives (those are explored separately in direction 3).

| Arm | kappa(1,2,3) | Cases | residual 0 | residual unresolved |
| --- | --- | ---: | ---: | ---: |
| R40 | .5, 2, 3 |10229|8707|608|
| R38 | 1/3,1,1 |11773|11621|128|
| IBM reference | 1/3,.5,1 |15841|15841|0|
| R18 full | .25,.5,.75 |12545|12545|0|

There were zero confirmed logical failures among resolved adversarial cases; unresolved is not success. R40 has a stronger finite detector fault floor under the modeled correlated channels, but poorer finite confinement because removing redundant checks discards syndrome information. This is a genuine tradeoff rather than automatic promotion.

The experimental Hamming-shadow recovery chooses from bounded per-axis weight≤3 data corrections and ≤2 measured-bit flips; it sees only the noisy reported syndrome. Physical Pauli correction gates receive the profile gate-noise rate; untouched data receive local idle noise (no extra correlated idle in this correction layer). Extraction uses actual physical schedule and draw_faults; these are isolated extraction schedules, not fused steady-state reset circuits. At the end of each cycle, true syndrome is used **only for evaluation** with a bounded ideal diagnostic; if no radius-3 split correction exists, the final logical outcome is unresolved, not classified as success or failure.

Fresh 3,600 trajectories (12 arms/profile/repeat rows ×300, four cycles). Cycle 4, one extraction per cycle:

| Arm | Uniform unresolved / confirmed logical | Correlated heterogeneous unresolved / confirmed logical |
| --- | --- | --- |
| R40 |292 / 2|252 / 11|
| R38 |289 / 2|274 / 7|
| IBM reference |262 / 4|182 / 11|

The deliberately simple three-round bitwise-majority control is also insufficient: 300/300 unresolved by cycle 4 in every row. It does not characterize optimal repeated noisy recovery. No sustainable threshold, decoder superiority or candidate promotion follows. The negative control motivates a proper closeness-weight shadow decoder with redundant checks rather than conflating detector-fault distance and confinement.

## Small exact coherent/non-Pauli control, both directions

A five-qubit perfect [[5,1,3]] code and encoded Bell reference: exact density-matrix local CPTP simulation, sequential controlled-Pauli gates, ancilla prep, classical noisy readout, observed-syndrome noisy recovery, then ideal terminal. No idle noise, one cycle only. The 256 Knill–Laflamme single-error pair residuals are ≤2.23e-16; two-site XXIII paired with single-error index 12 is an independently found nonscalar residual 1. Single-location coherent, damping and depolarizing controls correct to numerical precision.

| p | coherent-X infidelity | Pauli-twirled coherent infidelity | amplitude damping | twirled damping |
| --- | ---: | ---: | ---: | ---: |
| .005 | .03932537 | .02805706 | .02786036 | .02797829 |
| .02 | .24377995 | .13534361 | .11326644 | .11495524 |

Coherent X and its twirl use sqrt(p) rotation amplitude; the distinction is not matched diamond norm. The p=.02 coherent channel has about 1.80× the twirled infidelity: Pauli-only large-code results cannot stand in for arbitrary local CPTP noise. Bell Choi trace distance is not diamond distance. The large-code simulation remains Pauli-only and does not establish a hardware advantage.

## Reproduction

From repository root, with NumPy, Stim and existing R38/R40 numerical dependencies (see existing benchmarks):
```sh
export PYTHONPATH=src:scripts
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p /tmp/d23-replay
python scripts/benchmark_d23_symplectic.py --out /tmp/d23-replay
python scripts/verify_d23_forward.py --out /tmp/d23-replay
python scripts/benchmark_d23_single_shot.py --out /tmp/d23-replay --shots 300 --workers 3
python scripts/benchmark_d23_coherent.py --out /tmp/d23-replay
python scripts/archive_d23_evidence.py --out /tmp/d23-replay
python scripts/archive_d23_evidence.py --out docs/evidence/axiom-direction23 --verify-only
python -m pytest -q tests/test_d23_research.py
```

All binary matrices and trajectory arrays are in one 855,992-byte ZIP with SHA-256 manifest and a verifier checking member hashes, matrix ranks, physical signature-location counts, and trajectory summary counts. Receipt JSONs link exact circuits/matrices. Wall-clock values are environmental, not expected to reproduce bit-for-bit. Four focused tests passed. Hosted CI and hardware not tested. No external publication, no benchmark replacement.
