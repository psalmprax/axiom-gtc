# AXIOM R39 — evidence-frozen architecture continuation

## R38 is the frozen benchmark
[Machine-readable R38 benchmark](../benchmarks/r39/R38_BENCHMARK.json) pins both published PR heads, trees, 197 exact artifact hashes, decoder binary digest and prior metrics. The frozen source objects and working paths were independently verified after integration. These R39 routes are research candidates; no old evidence, default route, stage branch, or official competition submission has been replaced.

## 1. Global reversible architecture (AXIOM-LOOP)
[Detailed R39 wire-frame report](https://github.com/psalmprax/axiom-loop/blob/work/ranker-durable-resume-review-20261228/docs/AXIOM_R39_WIRE_FRAME.md) derives exact global and guard-scoped wire permutation identities, independently replays the entire real decoder, and restores terminal/guard-entry wire coordinates. Preferred candidate:

| Real decoder resource | R38 | R39 |
|---|---:|---:|
| Instructions | 169,813,730 | **168,219,242** |
| SWAP opcodes | 1,688,197 | **93,709** |
| Static Toffoli-like gates | 317,271 | 317,271 |
| HMR opcodes | 90,213 | 90,213 |
| Reaction depth | 19,628 | 19,628 |
| Qubits / peak scratch | 900 / 60 | 900 / 60 |

1,594,488 fewer instructions and 94.45% fewer SWAPs; full inverse-frame replay, seven tests. No official simulator or competition reevaluation. The fixed-ledger minimum disturbed lifetimes to fit 889 dropped 1,418→63 (62 with optimistic registered-idle borrowing). Actual peak remains 60, and occupancy integral worsened. Pure zero-certified packing cannot fit even 899 at 4,763 critical segments. The exact weighted cap59 cover identifies nine lifetimes with 4,797 touches versus 78,325 in the minimum-cardinality cover (93.88% lower touch exposure); this is a target map, not a narrower circuit. Bounded affine pilot fails at a measured dependency, preserved. Raw SHA-256 85580d99b0d71753e4a07f346e532c00eee9e886ff7943755fc2df0b12872af7; gzip SHA-256 6499f4eb358aea826664b6e16616d67d71451af3553967b16b609354d8d8bf35, 101,305,292 bytes. Compression is larger than R38 (87,631,597 bytes), so no compressed storage gain.

## 2. Shared observable geometry
[Shared coherent Pauli flow](AXIOM_R39_SHARED_FLOW.md) shares exact query partition classes, affine terminal constraints, sparse XOR quotients and bounded coherent slicing. On 42 combined cases, 502/540 queries certified vs R38 484/540, 36/42 complete vs 29/42; zero previously admitted queries lost. All 19 jointly complete frozen cases are faster (median 3.863x); frozen full panel total 14.926→7.563s including refusals. Three frozen 64-wire examples 6.17x, 6.99x, 4.90x; new 96/128-wire local examples all 48 queries each independently verified. 968 external-reference comparisons agree to max 4.64e-10; direct R38 agreement max 5.56e-16. Against available fastest fresh external references, 8/10 new admitted wins median 2.861x; holdout external only 1/3 win, two MPS timeouts retained. Shared graph arithmetic count fell ~2.6% but logical peak often exceeds sequential R38 (median 2.12x frozen, 6.28x new, 1.82x holdout). Time and admission improve, not universal memory or arbitrary full-state simulation.

## 3. Joint phase-law compilation
[Phase geometry](AXIOM_R39_PHASE_GEOMETRY.md) combines zero-signature affine flats and reversible dictionary charts with exact/heuristic closed parity tours. On the 48 reused external no-gadget R38 tensors, the per-case no CX/depth-regression policy changes:

| Resource | Frozen R38 strict | R39 strict | Improvement |
|---|---:|---:|---:|
| T | 3,184 | **3,108** | 2.39% |
| CNOT | 24,902 | **22,352** | 10.24% |
| Sum of case logical depths | 26,343 | **22,329** | 15.24% |

96 selected actual circuits independently reconstructed and replayed to exact phase, SHA and resource caps. Lowest T without strict limits is 3,083 vs published AlphaTensor 3,057 (5 wins, 32 ties, 11 losses). No global superiority or routing claim. Fresh synthetic structured diagonal laws reduce CX by 23.14%, depth by 30.79% at identical T count; uniform random laws reduce CX by 2.41%, depth by 2.66%. Eight fresh exact rational/rational-pi continuous rotation laws also improve without numerical quantization. Structured continuous CX −21.34%, depth −27.32%; random −2.85%, −3.25%. These are diagonal laws, not arbitrary noncommuting circuits.

## 4. QEC co-design and independent physical fault challenge
[QEC code and decoder research](AXIOM_R39_QEC_CODESIGN.md) evaluates 1,000 balanced Pauli projections of the published 72-data IBM code. Of 260 candidates with both code distances ≥5, none achieves ≥6 on both axes. Best 64-data/12-logical candidate requires 376 CX/round vs 480 R38, but **all tested physical schedules fail the existing detector-fault-distance requirement** (3/4-location logical witnesses) and no geometry promoted. 24 initial attempts (10 distinct), 11 additional valid hook-aware schedules; one bounded UNKNOWN, feedback solver UNKNOWN.

R39 adds explicit heterogeneous and nearest-neighbor correlated-idle modeled channels, and approximate opposite-axis conditional BP with exact target-syndrome completion. Same 8,000 held-out physical shots, zero invalid fallbacks:

| Matched split→conditional decoder | Failure counts | Paired significance |
|---|---:|---:|
| Pooled both codes, both profiles | 434→377 | exploratory p=.003772 |
| R38 AXIOM code only | 311→284 | p=.1181 (not established) |
| IBM code only | 123→93 | p=.003189 |

Decode time 112.35→68.59s pooled (1.64x); AXIOM 79.52→46.36s (1.72x). Per-stratum AXIOM uniform 10.4%→10.0% and heterogeneous/correlated 5.15%→4.2%, neither significant after correction. IBM uniform 4.35%→3.25% significant after Holm (p=.03259), IBM remains better. Frozen R38 historical 11.9% is a different shot sample; do not infer a 1.9-point causal improvement. 9,600 physical samples regenerated exactly; no device hardware claim. The conditional decoder is an experimental inference policy, not exact joint posterior.

## 5. Proof-guided STEM and learned model
[Proof-feedback STEM](AXIOM_R39_PROOF_GUIDED_STEM.md) uses exact counterexamples to eliminate invalid proposals before full proof, a monotone verified incumbent to preserve accepted gains, and integer polynomial coefficient/degree-grid agreement to extend beyond 3-bit DAGs. Independent replay: 672 searches, 625 incumbent improvements, 1,504 failed-proof witnesses, 1,366,976 exact witness evaluations, 355 finite-pool minimum certificates. All 672 same-ranking acceptance/savings nonregression assertions passed. At budget3 Q seed0 finite saved ops 65→117 and polynomial 24→48, seed1 104→116 and 27→48. At budget10 all six model arms attain 16/16 finite and 16/16 integer polynomial cases. Extra witness work is counted, not a speed claim. 442 false modulo-8 aliases explicitly rejected. 36 actual model/calibration binaries and exact replay; high-step feedback training regression, guarded Q0 zero admitted updates; product-model guarded uniform seed0 96.88% strong control. No quantum-specific superiority or arbitrary mathematics proof. The new proof search is useful even where the learned model is weak.

## 6. Typed entry and validation
`axiom_gtc.r39_architecture.compile_task(kind,payload=...)` adds `joint-phase`, `continuous-chart`, `shared-observables`, `correlated-memory`, `conditional-recovery`, `polynomial-verify`, and `monotone-proof-search`. Verifier callbacks must be exact for the finite pool guarantee. Previous kinds route explicitly to R38 unchanged. Combined focused integration 42 passed, plus seven decoder tests; R38 freeze check all 197 paths. Independent component receipts preserved, including all negative results. No hosted CI or official simulator credit.

The most promising next actual decoder-width experiment is the nine identified low-touch lifetime targets for 899, before trying all 63 at 889. R39 does not yet solve width, universal superiority, independent physical-QEC superiority, or quantum-specific LLM advantage.
