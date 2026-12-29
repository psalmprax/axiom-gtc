# AXIOM R38 — proof-guided geometry, circuit and discovery architecture

R38 deliberately challenges the three R37 acceptance gates rather than changing the frozen scoring rubric. All results are opt-in experimental routes. The R37 default behavior, official competition submission and historical evidence are unchanged. These are classical simulations and exact mathematical computations, not physical quantum advantage.

## 1. Coherent observable geometry

[Native rolling Pauli flow](AXIOM_R38_PAULI_FLOW.md) maps a noncommuting circuit into signed coherent binary histories, retains complex phase and factors through affine terminal constraints and local rolling parity separators. All 128 admitted of 144 queried observables were reproduced by independent reference methods. 336 available matched reference comparisons agree to max 2.373e-10 (MPS; own interval widths max 4.35e-14). Twelve mixed cases: 7/12 fully admitted, vs R37 4/12; five remain incomplete. Fresh tree holdouts: 12/12 complete; prior R37 first holdout 2/6. Across admitted cases compared with the fastest completed independent external method: mixed 6/7 wins, median 1.80x; first fresh tree panel 5/6 wins, median 1.20x; extra tree panel 5/6 wins, median 1.99x. C loses to R37 in 3/4 jointly complete old cases. Three distinct 64-qubit tree circuits reproduced without truncation by independent tree tensor contraction; R38 takes 1.889, 1.054, 1.096 s vs references 2.057, 1.180, 1.236 s (different runs). R38 max separator 2,048/2,048/4,096 entries; reference largest intermediate 65,536/65,536/16,384 complex entries. These are logical objects, not measured RSS or arbitrary full-state simulation.

## 2. Compile full phase laws, not only individual gates

[Collective phase geometry](AXIOM_R38_PHASE_GEOMETRY.md) searches exact representation equivalences (4D affine flats, projected nullspace and intrinsic support complement) and restores the entire modulo-8 phase law. 48 previous external no-gadget tensors: total T 3,226 -> 3,095 after extended portfolio, versus published AlphaTensor 3,057 (3 wins, 33 ties, 12 losses). The T-minimum selection increases CNOT by 780 and sum of case logical depths by 812. Under a per-case no-increase requirement for CNOT and depth, T 3,226 -> 3,184, CNOT 25,308 -> 24,902 and summed depth 26,713 -> 26,343. The collective projected-code route alone tied the old rerun; the additional geometry and continuation delivered gains. No routing or hardware supremacy claim.

## 3. Physical memory circuit and QEC co-design

[Steady-state QEC](AXIOM_R38_STEADY_QEC.md) reduces redundant checks and fuses physical measurement/reset boundaries. 64 data / 12 logical / 124 total wires vs R18 128 total. Three-round extraction CX 1,536 -> 1,440; modeled idle locations 384 -> 288; extraction ticks 30 -> 28. Independent explicit fault-pair enumeration certifies the retained lower bound >=5 for both axes under the stated three-round fault model (875,826 signature pairs per axis, no conflicts).

| Physical noise probability | R18 | R38 | IBM isolated | IBM equally fused |
|---|---:|---:|---:|---:|
| .002 | 18/4000 (0.45%) | 10/4000 (0.25%) | 4/4000 (0.10%) | 9/4000 (0.225%) |
| .005 | 364/2000 (18.2%) | 238/2000 (11.9%) | 121/2000 (6.05%) | 110/2000 (5.5%) |

At .005, 34.62% lower modeled block failure vs R18 (Holm-adjusted p=8.86e-8), but IBM equally fused remains stronger. At .002 differences vs R18 / fused IBM are inconclusive. Independent receipt regeneration includes all 26,400 physical samples (24,000 holdout + 2,400 development). Uniform modeled noise, ideal initial logical preparation and no correlated idle channel or actual reset latency/hardware check. Rejected geometry-dependent decoder order alternatives are preserved.

## 4. Proof-feedback STEM discovery

[Dependency geometry](AXIOM_R38_STEM_DEPENDENCY_GEOMETRY.md) reuses the full joint distribution of shared operands, not an independence approximation. Cached geometry accelerates the entire learned search over 3,750 transformations: 36/36 wins, median **14.49x**, independent equality of all 135,000 candidate distributions within 9.99e-16. Wider 4-variable grammar: 90,000 candidates independently tested on all 4,096 three-bit input tuples by two evaluators; 202 valid, 89,798 rejected, 16 attainable lower-cost rewrites. Six trained ranker binaries committed. Proof utility ranker improves aggregate saved operations on smaller families (+26.1%, +13.8% in quantum seeds) but does NOT reliably transfer to the larger held-out family; matched product/classical can outperform the quantum features. No general LLM or quantum-specific reasoning superiority.

## 5. Actual 900-qubit decoder architecture in AXIOM-LOOP

R38 preferred conservative virtual-predicate transformation eliminates 535 actual instructions and 355 HMR operations vs R37: 169,814,265 -> 169,813,730 instructions, 33,872 -> 33,508 scratch lifetimes. Static 317,271 Toffoli-like gates and measured reaction depth 19,628 unchanged. Width remains **900**, peak scratch 60, and 1,418 lifetime changes still required in the fixed-schedule 889-width model. Full candidate with more aggressive transforms saves 9,554 instructions and 7,132 HMR operations but raises reaction depth 32, so not selected. Exact signed-branch replay (20,480 basis/outcome comparisons) and independent native scanning passed; no new official simulator run or competition result. Preferred raw SHA256 5a0615fb8470599093a337c754985288d4c47eb6cb2435d5212ba66ff57c3479; gzip SHA256 78a655db64c18ba4cca5ca82248c05decf15b200069b0d1bab96203bccd76e4e, 87,631,597 bytes, separately saved because raw artifact exceeds ordinary GitHub limits. See AXIOM-LOOP R38 report and manifest for reproduction.

## 6. Typed research interface and validation

Use `axiom_gtc.r38_architecture.compile_task(kind, payload=...)` for explicit phase-law, pauli-flow, steady-memory, stem-marginals and stem-verify routes. The last two deliberately distinguish learned probability output from exact finite-domain proof. Existing kinds route to R37 unchanged. New combined focused test run: 34 passed (see benchmarks/r38_integrated_tests.txt); separate exact decoder tests 4 passed. Independent receipts and negative cases committed. Hosted CI not credited.

R38 demonstrates concrete improvements to geometry, modeled memory-circuit reliability, cost-aware synthesis and search throughput. It fails the universal superiority, 889 width, and quantum-specific STEM advantage targets. Preserve the tighter physical and external benchmark requirements.
