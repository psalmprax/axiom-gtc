# R37 external validation: affine tensor factors and coherent Pauli cuts

Scope: an exact structural simulator route for non-symmetric circuits with bounded arithmetic error. This is classical simulation, not hardware acceleration or a universal algorithmic speedup. Base `8653d273ed7ca78b865bb7e7e870530da29f13e6`, frozen first protocol `bba1a3b`. Original R36 tests, frozen evidence and production defaults are preserved.

## Mechanism and proof

Pull every Clifford into the final frame with the existing exact Pauli tableau compiler. For an input basis word b, the reachable word subspace is contained in b + span_F2{x_j}, where x_j is the X mask of each pulled-back rotation. Choose independent actual original X masks g_i, rather than only echelon residual vectors. Track their exact binary coordinates using elimination tags.

A physical Hermitian Pauli i^{popcount(x&z)} X^x Z^z maps to a coordinate Pauli with X-coordinate u satisfying x = XOR_i u_i g_i, Z-coordinate v_i = parity(g_i & z), and sign obtained independently from its matrix-entry phase on coordinate word 0. If an observable X-mask lies outside the affine span, its expectation is exactly zero. A factor candidate partitions coordinates using the support of each pulled-back X/Z action. Each rotation is either local, scalar global phase, or a cross-factor bridge. The independent certificate verifier reconstructs x from original basis vectors, checks every dot product, sign and exact angle, independent generator rank, disjoint complete partition, and every local/scalar/bridge classification. Mutated sign, generator, group and bridge-count certificates are rejected.

For a bridge rotation, retain both terms of the exact identity
```
exp(-i θ P/2) = cos(θ/2) I - i sin(θ/2) tensor_i P_i .
```
All 2^cuts coherent product histories are retained; expectation evaluation includes *all* diagonal and cross terms with their actual complex signs. No independent-history mixture, coefficient truncation, fitted approximation or planted group metadata. The existing rational trig interval and binary64 norm-error ledger are applied to each branch, and interval-valued overlaps/products wrap the final expectation. A bounded candidate is refused rather than silently discarding terms. Live state slots are an upper bound on stored complex coefficients (= branch count × sum of local dimensions), excluding scratch, metadata and runtime process RSS. Max work and branch caps are explicit.

The per-query supplementary route independently checks a backward operator cone: an omitted axis must commute with the readout and every retained later axis, so all reachable products are untouched. It also checks agreement with the pre-existing echelon cone and then applies the same affine-factor compiler, preserving only the requested expectation rather than claiming a full global state equivalence.

## Frozen 12-case validation

Source fixtures use 12 fresh seeds: eight hidden-coordinate structured cases with unequal group widths, independently random noncommuting angles, wide scrambled physical Pauli words, and random stabilizer output frames; four irregular native/Pauli connected circuits. None is a planted inverse-only identity. All 12 have unique ordered physical-site action signatures: no nontrivial site relabeling preserves the literal ordered instructions. This does not claim that arbitrary unobservable output-state symmetries are mathematically impossible. Candidate receives no latent grouping or permutation metadata.

Independent Qiskit 2.6.3 / Aer 0.18.4 statevector and MPS (threshold 0, no chosen bond truncation) use explicit native H/SDG/CNOT/RZ decomposition, level-1 transpilation and all 12 actual Pauli queries. Exact 20-second subprocess caps; failed/time-out routes retained. A separately labeled privileged MPS uses the hidden latent coordinate map, unavailable to the candidate. A separately labeled privileged per-factor dense Aer route uses the known planted groups on four hidden-factor cases. Monolithic certified affine and the prior Heisenberg are additional strong controls. Timings are cold, single-run CPU wall times on shared hardware; compilation, preparation/simulation and query time are in receipts, so ratios are observational, not deterministic throughput guarantees.

| Seed | Width | Candidate | Factor sizes / cuts | Declared slots | Candidate sec | Aer dense sec | Aer MPS sec | Privileged latent MPS sec |
|---:|---:|---|---|---:|---:|---:|---:|---:|
|37000|12|pass|3,5,4 / 0|56|0.0849|0.4969|9.5079|0.2723|
|37001|20|pass|3,5,4,6,2 / 0|124|0.1073|14.1263|timeout|0.0662|
|37002|32|pass|8 factors / 0|180|0.0436|not run|not run|0.0622|
|37003|64|pass|15 factors / 0|404|0.1393|not run|not run|target width refusal|
|37004|12|pass|3,5,4 / 1|112|0.0288|0.1107|2.1833|0.1426|
|37005|20|pass|5 factors / 2|496|0.0413|9.1158|timeout|0.0878|
|37006|24|pass|6 factors / 3|1088|0.0950|not run|timeout|0.1300|
|37007|48|pass|11 factors / 3|2368|0.2751|not run|not run|0.1563|
|37008|12|pass|one factor / 0|4096|0.0499|0.1917|0.1579|not applicable|
|37009|16|pass|3 bridges|32848|0.1678|0.1210|0.4127|not applicable|
|37010|20|refused|cap|—|—|0.4993|timeout|not applicable|
|37011|24|refused|cap|—|—|not run|timeout|not applicable|

All 8 structured cases pass and 2/4 irregular cases pass (10/12 total). For the six matched admitted direct-Aer dense cases, high-level route wins 5/6 (median ratio 4.85x, individual max 220.6x); the 16-site irregular candidate loses. The 20-site full-rank bridge case keeps 496 coefficients instead of theoretical 2^20. Maximum actual matched dense expectation error 3.95e-14. Against privileged MPS, two structured losses are retained; MPS's numerical discrepancies on overlapping dense cases are up to 1.25e-10, not asserted as exact. For admitted candidates compared to the best available reference, maximum discrepancy before native audit 4.70e-11; all intervals contain the external answer allowing 1e-10 independent reference numerical tolerance.

The 64-site direct Aer transpose target reports a 63-site limit; its independent privileged per-factor Aer dense replay is provided instead. Native input audit decomposes **every** Pauli word into elementary gates, recompiles from that stream with no Pauli labels supplied, and verifies exact equality of all pulled-back rotations and final tableau. All 12 match and the same 10 candidates admit. Native 64-site route: 0.5955 s total incl 0.5298 s compile, 404 state slots, independently factorized Aer dense 0.8787 s, max error 4.72e-15. All four native hidden-factor cases beat the privileged per-factor dense route on this cold measurement (1.48–4.59x), but this is not universal: privileged latent MPS can be faster as noted. Direct Aer physical circuit comparison uses exactly the same elementary decomposition; native timings were a separate audit run, so do not equate their ratios with matched cold samples.

## Non-planted connected graph supplementary panel

Eight fresh native connected path circuits (12–60 sites), each with three alternating irregular Clifford/continuous-rotation layers and 12 local Pauli queries. Unlike the hidden-factor panel, there is no latent coordinate transform or supplied disjoint structure. Query-specific certified cones admit all 96 expectations. Global factor route admits only 4/8; query-factor peak complex slots 64–136 across all eight. All received independent exact-threshold Aer MPS reference, plus dense for 12/16. Max discrepancy 4.69e-11 against external; all candidate intervals enclose reference with 1e-10 numerical tolerance.

| Comparator | Query-factor wins | Median comparator/query-factor ratio |
|---|---:|---:|
| Native Aer MPS | 6/8 | 1.67x |
| Existing monolithic affine per same certified query cone | 2/8 | 0.88x |
| Existing Heisenberg | 2/8 | 0.75x |
| Global factor route where admitted | 3/4 | 1.95x |

This is useful proof-guided conditional execution on truly connected random local circuits, but strong existing AXIOM per-query routes often win. The unified portfolio should choose using certified costs, not blindly promote the new route. No new QEC, 900-qubit decoder, hardware, LLM or universal advantage claim from this track.

## Reproduction

- [Protocol](../benchmarks/r37_external_protocol.md), [main receipt](../benchmarks/r37_external_receipt.json), [native audit](../benchmarks/r37_native_audit_receipt.json), [connected receipt](../benchmarks/r37_connected_receipt.json)
- `PYTHONPATH=src python scripts/benchmark_r37_external.py --out benchmarks/r37_external_receipt.json`
- `PYTHONPATH=src python scripts/benchmark_r37_native_audit.py --out benchmarks/r37_native_audit_receipt.json`
- `PYTHONPATH=src python scripts/benchmark_r37_connected.py --out benchmarks/r37_connected_receipt.json`
- Focused tests: 6 passed, optional pytest plugin deprecation warning. Independent direct small dense Pauli action plus prior monolithic reference, 120 sampled full signed Pauli expectations, altered certificates and explicit cap refusal. Dependencies: Qiskit/Aer available in test environment, NumPy 2.6.0 and SciPy 1.18.1; no new runtime dependency for factored simulator beyond existing NumPy.
