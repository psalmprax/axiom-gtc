# AXIOM R14 — heralded cat-based fault containment

**Status:** opt-in research on the same rank-exchange 64-data/12-logical CSS code. R13 remains the faster, lower-observed-failure circuit. These results establish a finite single-fault containment property of the specified extraction and recovery model, not a physical threshold or universal fault-tolerant architecture.

## 1. Architectural redesign

Instead of permitting a single syndrome ancilla to propagate a Pauli hook across an entire high-weight stabilizer and trying to repair the damage afterwards, distribute the measurement across a coherent cat register. Each cat wire touches at most ceil(check weight / cat register width) data wires. With a full-weight cat it touches exactly one data wire. Do not separately measure the partial data parity, which could destroy logical information; the cat coherently measures the complete original stabilizer.

- Encode the cat by a binary-tree CNOT network, or its dual for the opposite CSS axis.
- Exactly propagate single dangerous-axis preparation/encoding faults through that network. Enumerate even cat parity masks and select masks that separate every harmful nonuniform preparation pattern beyond a single cat site modulo the uniform all-cat Pauli. The even masks preserve the ideal cat state.
- Physically verify those parities using a reusable verifier ancilla per cat. Before the first cat/data interaction, observe the verifier. On a nonzero verifier history, **reject the cat**, uncompute and discard it without any cat/data interaction, then prepare a fresh batch. A second rejection explicitly aborts the extraction. The rejected path has no data CNOTs, and identity output-channel pullbacks are verified.
- A single verifier fault can introduce at most a local dangerous-axis cat error; it cannot propagate that Pauli to other cat sites through the verification gate direction. The opposite Pauli type can corrupt observations but not spread the dangerous data hook. Cat/data CNOTs are scheduled in disjoint layers. After their last interaction, uncompute the cat and measure the primary syndrome and auxiliary bits.
- Use only actual observed syndrome, verification, auxiliary and retry bits to select an observed-only physical correction. The containment-constrained decoder accepts a correction only when every modeled ordinary singleton class sharing that history has residual coset in radius one, and every correlated idle-pair mechanism in radius two. This criterion is independently verified for every modeled alternative; if constraint groups are infeasible for a design, the research evaluator reports them rather than claiming containment. No terminal syndrome oracle is supplied.

The opt-in entry point is `axiom_gtc.heralded_cat_qec.rank_exchange_heralded_recovery(segments=9,width=20)`; other verified recipes include `(9,40)`, `(9,80)`, and `(17,20)`. The compiler refuses a singleton containment certificate if any history lacks an admissible correction. The actual physical recovery entry point exposes `execute()` and `apply_to_sector()`. Full synthesis can be computationally expensive.

### Verification cover optimization

An independent exhaustive even-mask cost audit gives minimum verification cost (verification CNOT count + two ticks for preparation/readout per mask) for the fixed binary-tree preparation fault patterns: k=4: 4; k=8/9/12: 8; k=13: 10; k=16/17: 14. This is a finite combinatorial optimum, not a global circuit-depth optimum. The frozen audited circuit uses the greedy masks, which match the exact cost except for k=13 (12 instead of 10); the two-tick reduction is identified but not substituted into the existing receipts.

A directly replayed physical X-check preparation fault (XX on actual ancilla CNOT wires 68,76 at tick 4) creates a two-data-bit error coset in the unverified cat. The verified circuit observes flag history 8, rejects before coupling, and leaves data masks (0,0). This is actual prevention of propagation, not a decoder succeeding after damage.

## 2. Exhaustive single-fault physical propagation

All ordinary location alternatives: CNOT 15 nonidentity Pauli events, idle 3, prep harmful basis flip, readout flip. Prep-axis commuting Pauli is stabilizer-equivalent to no fault; Y differs from the harmful flip by such a Pauli, verified on the small control. Correlated post-idle XX/YY/ZZ affect two data sites and are counted separately.

For each batch the actual forward input response is checked on all 128 physical Pauli basis directions, then exact reverse propagation enumerates all ordinary and correlated single-fault alternatives. Later ideal batch measurements are composed by their checked input response. Every verifier rejection in this census is directly physically replayed through the branch that executes no data CNOT, with clean retry. All accepted mechanisms and their observed-only recovery classes are included; not just a sampled set of favorable events.

| Architecture | Ancillas (total wires) | Nominal ticks | CNOTs | Ordinary single-fault alternatives | Raw outside radius 1 | Raw outside radius 2 | After constrained recovery, outside radius 1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| R13 base | 20 (84) | 47 | 703 | 17,570 | 4,584 | 3,752 | 2,526 |
| Unverified full cat | 20 (84) | 574 | 2,005 | 148,742 | 5,546 | 2,868 | 2,749 |
| Verified 4-segment | 20 (84) | 189 | 1,119 | 55,015 | 5,840 | 4,168 | 1,720 |
| Verified 8-segment | 20 (84) | 486 | 1,639 | 130,559 | 5,962 | 22 | 20 |
| Verified 9-segment | 20 (84) | 534 | 1,743 | 146,011 | 5,078 | **0** | **0** |
| Verified 9-segment | 40 (104) | 276 | 1,743 | 97,447 | 5,098 | **0** | **0** |
| Verified 9-segment | 80 (144) | 161 | 1,743 | 78,067 | 5,142 | **0** | **0** |
| Verified full-weight cat (up to 17 segments) | 20 (84) | 1,112 | 2,293 | **278,418** | **0** | **0** | **0** |

For the full-weight verified circuit:
- All 645,408 modeled singleton alternatives were censused: 278,418 ordinary and 366,990 correlated-idle two-site alternatives.
- All **278,418 ordinary** alternatives leave a radius-one-or-smaller data coset **before and after** actual observed-only recovery. All correlated alternatives remain within radius two before and after the chosen recovery. No infeasible history constraint group.
- 12,234 real verification-rejection alternatives directly replayed. Each rejects the preparation before any data interaction, leaves zero data error under its sole fault, and admits a clean retry. In general noisy retry can fail; the actual protocol explicitly aborts after a second rejection.

For the compact nine-segment version (20 ancillas), all **146,011 ordinary singletons** remain within radius two before decoding and **radius one after constrained recovery**, with all 173,118 correlated two-site alternatives within radius two after recovery. No infeasible history constraint group. It has approximately half the ticks of the full cat but is still more than 11 times slower in modeled extraction ticks than R13's base. The wider 40/80-ancilla versions also pass the same observed-only containment criterion; those are parallel-width tradeoffs, not free speed improvements.

The single-fault statement assumes a clean encoded input, one modeled extraction event, and no separate recovery fault. If no extraction fault occurs, the controller applies no recovery gates. It does not claim simultaneous pre-existing residual errors plus new faults, higher-weight events, or physical threshold scaling. Strict failures (nonzero syndrome/coset) can remain inside the allowed correction radius. In particular full raw containment is NOT exact recovery: 294,663 out of all 645,408 alternatives have nonzero residual quotient under the strict metric, although they obey their specified containment radii.

## 3. Full noisy base-round guard — negative result

Actual dynamic rejection/retry and conditional observed-only recovery; independent categorical stochastic channels at every executed location, nonzero recovery-gate noise, and the same underlying code. Exact linear signatures are used within accepted batches and direct physical forward replay confirms sample trajectories; rejected branches physically execute the discard and actual retry. The matched R13 arm is its base-extraction circuit with the same containment-prioritized singleton-table procedure, **not** R13's complete adaptive multi-cycle system. Cat4 and Cat9 stochastic controls use radius-two-constrained recovery; full cat and R13 use radius-one constraints. Consequently the reported noisy comparisons are conservative research-policy comparisons, not identical decoder choices or physical hardware.

| Circuit | Uniform low strict failures / 2,400 | Mixed noise strict failures / 2,400 | Mixed outside radius 1 / 2,400 |
|---|---:|---:|---:|
| R13 base | 1 | 12 | 5 |
| Verified cat4 | 5 | 88 | 45 |
| Verified cat9 | 7 | 283 | 141 |
| Verified full-weight cat | 29 | 625 | 384 |

The longer extraction creates many more idle/correlated-error opportunities and multi-event cases. **The new fault-contained circuits lose the full stochastic comparison.** Do not promote them as faster or lower-error than R13. The full-weight cat proof isolates the architectural fault-containment property; the next challenge is to retain it while reducing latency and improving higher-order joint decoding. The 40/80-ancilla variants have exact singleton certificates but no matched full stochastic benchmark here.

## 4. Verification

The full regression panel passed 63 tests and 10 subtests; a subsequent additional compiled physical recovery entry-point test also passed (5/5 focused tests including the four prior new tests). The small-code tests cover preparation parity-mask coverage, actual rejection and failed retry, exact singleton radius checks on large physical checks, and harmful/benign/Y preparation equivalence modulo stabilizers. The independent physical witness and parity-cover search are recorded.

Reproduce from repository root:

```sh
export PYTHONPATH=src:scripts
for ARM in r13 4-verified 8-verified 9-verified 17-verified 17-unverified 9-verified-w40 9-verified-w80; do
  python scripts/benchmark_heralded_cat_r14.py docs/evidence/axiom-r14-heralded-cat "$ARM"
done
for ARM in r13 4 9 17; do
  python scripts/benchmark_heralded_noise_r14.py docs/evidence/axiom-r14-heralded-cat "$ARM"
done
python scripts/audit_cat_verification_cover_r14.py docs/evidence/axiom-r14-heralded-cat/cover.json
PYTHONPATH=src python -m pytest -q tests/test_heralded_cat_qec_r14.py
```

Receipts: [full verified](evidence/axiom-r14-heralded-cat/17-verified.json), [compact verified](evidence/axiom-r14-heralded-cat/9-verified.json), [unverified control](evidence/axiom-r14-heralded-cat/17-unverified.json), [R13 base](evidence/axiom-r14-heralded-cat/r13.json), [verification cover and physical rejection witness](evidence/axiom-r14-heralded-cat/cover.json), [full cat noisy guard](evidence/axiom-r14-heralded-cat/17-noise.json).

**Next:** combine the verified segmented primitive with the fast spacetime controller selectively (rather than measuring every check with a large cat), optimize physical ancilla reuse and verification scheduling and certify observed-only containment on larger spacetime fault sets. A real benefit must beat the R13 matched full noisy system, not just improve a finite idealized singleton proof. No physical hardware result or competition submission change.
