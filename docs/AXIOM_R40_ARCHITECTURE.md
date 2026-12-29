# AXIOM R40 — resource-constrained verification and recovery

R39 remains [the frozen benchmark](../benchmarks/r40/R39_BENCHMARK.json). After integration, all 218 R39 and 197 historical R38 source and working paths were rechecked; no frozen files, default routes, stage branch, or official competition result are changed. These are bounded research results, not physical quantum supremacy.

## 1. Actual decoder width
[AXIOM-LOOP R40 rematerialization](https://github.com/psalmprax/axiom-loop/blob/work/ranker-durable-resume-review-20261228/docs/AXIOM_R40_REMATERIALIZATION.md) tested exact symbolic and global affine rematerialization of nine ranked lifetimes, plus relation-first discovery of alternative scratch/registered windows.

The 16-gap exact emitted candidate replays all 168,219,242 R39 retained source events and 694 added X/CX operations; both endpoint equations independently checked. Fresh native scan:
| | R39 preferred | R40 experimental |
|---|---:|---:|
| Instructions | 168,219,242 | 168,219,936 |
| Reaction depth | 19,628 | 19,632 |
| Static Toffoli-like gates | 317,271 | 317,271 |
| Qubits / peak scratch | 900 / 60 | 900 / 60 |
| Recognized physical scratch lifetimes | 3,918 | 3,923 |

R40 is not preferred for the actual decoder and no new large binary is promoted. The stronger full-source affine audit finds 50,501 exact zero+untouched intervals; union with prior gives 94,970 merged zero windows, yet pointwise peak still 900: 2,263,949 no-free-slot critical coordinates (961 fewer than R39). Two exact singleton-zero registered coordinates are immediately consumed by original operations. This is a verified obstruction to 899 in the certified clean-slot model, not impossibility of all architectural redesign. Relation-first 456 alternate gaps: 28 affine paired proposals, 19 symbolic; four of six witness cuts covered; 358 distributive probes at two missing cuts gave isolated but no paired relation. 5,943 future write-only prefix hypotheses screened but not verified. R39 preferred decoder preserved and no official simulator rerun. Three focused decoder tests pass.

## 2. Strict memory-contract coherent simulation
[Streamed geometry](AXIOM_R40_STREAM_FLOW.md) evaluates phase recipes directly without original factor tables, allocates only streamed bucket output, preflights liveness plus reserved outputs/registers, and uses bounded in-place affine updates and exact all-slice coherent sums. Native source and Linux binary committed; portable scalar path independently checked.

| Frozen 42 cases | R38 | R39 | R40 | R40 max resident |
|---|---:|---:|---:|---:|
| Tight 8,192 entries | 472/540 | 472/540 | **483/540** | 8,028 |
| Moderate 65,536 | 481/540 | 495/540 | 481/540 | 62,111 |
| Loose 524,288 | 484/540 | 502/540 | **504/540** | 106,527 |

At loose cap the maximum logical resident count is 67.45% below R39's 327,242. 36 jointly full cases, 28 time wins median 1.268× and 21 peak wins median ratio 1.505×. At tight cap 28 jointly full cases, 22 time wins median 1.30×, 17 peak wins median ratio 1.355×. Moderate case admissions decrease because R40 strictly includes output/register reserve unlike R39's state-only count; this is explicitly a resource-ledger difference. Logical entries are not physical bytes: median RSS improvement loose 1.026× (modest), not 67%.

Budget ladder 324/324 readouts certified, including all 48 on a structured 128-wire local circuit using 1,888 resident entries under 2,048 cap. All 151 returned same-cap cases respect actual cap. 3,783 external comparisons max discrepancy 4.640e-10; 4,137 same-cap baseline comparisons max 8.993e-15. Stricter budgets sometimes cost more time or refuse dense readouts. No arbitrary full-state 128-qubit simulation claim.

## 3. Resource-aware quantum compiler
[Dynamic residence and commuting schedules](AXIOM_R40_PHASE_SCHEDULING.md) preserve exact diagonal phase, schedule only legal noncommuting-order dependencies and disjoint physical wires, and reconcile register frame. All 48 R39 strict external phase circuits independently reconstructed and replayed.

| R39 strict vs R40 policy | R39 | R40 |
|---|---:|---:|
| T | 3,108 | 3,108 |
| CNOT | 22,352 | 22,185 |
| Sum logical depth | 22,329 | **17,341** |

22.34% less logical depth (47/48 wins), 0.747% less CNOT (15/48 wins), no resource regression per case. All 12 fresh synthetic laws reduce depth, including continuous rational/rational-pi coefficients without approximation. Four analytical fixed-multiset depth optima; on 12 small exact CP-SAT cases 4 solver OPTIMAL, 3 analytic without solve, 5 UNKNOWN (retain feasible heuristic); not unrestricted quantum circuit optimality. Higher-order flat spans show a real four-move escape but fail to beat the old aggregate T-count rerun, so no additional T advantage promoted.

## 4. Physical QEC and recovery
[Fault-constrained geometry](AXIOM_R40_QEC_FAULT_CODESIGN.md): exact rank-complete extraction 64 data / 12 logical / 52 independent checks, **116 total wires** vs R38 124; three rounds 1,248 CX vs 1,440 (−13.33%), 156 prep/readout each, 480 idles vs 288, 426 correlated idle-pair locations vs 336, same 28 extraction ticks. Six of 24 fixed-seed layout permutations meet the original detector-fault lower bound ≥5 both axes under uniform and explicit correlated-pair signatures; selected layout fixed before shots. Independent two-limb pair-sort verifies zero collisions in ~1.18m correlated signature pairs per axis. Independently inject actual four-location correlated witnesses for frozen R38 and IBM placements, deterministic zero detector/nonzero logical results. Finite modeled fault floor improves for this placement; not proof of hardware routing or of no better IBM placement.

R40 exact target-syndrome likelihood path exchange reuses approximate conditional probabilities and actual split-decoder paths. Locked 12,000-shot holdout:

| Architecture | Uniform split→R40 | Heterogeneous/correlated split→R40 |
|---|---:|---:|
| R40 116 wires | 260→195 / 2000 | 101→74 / 2000 |
| Frozen AXIOM R38 124 wires | **202→123 / 2000** | **123→58 / 2000** |
| Equally fused IBM 144 wires | 66→33 / 2000 | 26→18 / 2000 |

Same-shot AXIOM 124-wire pooled 325→181 failures (−44.31%); uniform Holm-adjusted p=7.46e−22; correlated p=4.88e−19. Also significantly lower than R39 conditional (200→123 uniform, 89→58 heterogeneous). Overall split 778→501 (−35.60%), R39 conditional 828. All 13,800 dev+holdout samples independently regenerated exactly. Five all-mode holdout rows retained; explicit time-budget amendment preserves the remaining seven locked-arm seed/profile/shot rows, primary comparisons and prediction hashes, omits unselected tempered mode and reduces redundant replay subset. This is a real decoder improvement against R39 on matched AXIOM samples; IBM remains stronger. The 116-wire layout remains a resource/fault-floor alternative, **not** a lower-error default (uniform 9.75% vs 6.15% at 124; heterogeneous 3.7% vs 2.9% inconclusive). Physical hardware untested.

## 5. Proof-producing rational/calculus discovery
[Direct proof-gradient and rational calculus](AXIOM_R40_PROOF_GRADIENT_RATIONAL.md) adds exact reverse VJP through shared latent DAGs, univariate rational expressions and derivative calculus with original domain exclusion semantics (including algebraic singularities). Exact coefficients/GCD/squarefree exclusion verify independently with SymPy; cached exact Taylor jets independently agree on all 19,033 signatures. Fresh 24 expressions, 11,734 cheaper proposals, 56 exact equivalents and 306 cancellation/domain aliases in the candidate pool. Independent receipt replay across 672 typed searches: 299 accepted incumbent proofs, 2,217 rejected witnesses, 167,650 exact sieve evaluations, 134 finite-pool minimum certificates, 903 algebraic witnesses. Cached exact witness evaluation **2.83× aggregate speedup**, all42 matched wins, median2.59×. Direct learned proof-gradient training mixed; seed1 quantum improves slightly, seed0 deteriorates; product control reaches 100% on 1,536 held-out words in the bounded three-bit task, refuting quantum-specific advantage there.

[Trust-region follow-up](AXIOM_R40_TRUST_REGION_FOLLOWUP.md) includes complete matched 24-scalar calibration arms and explicit partial full-weight attempts; all six completed calibration arms nondecrease heldout word accuracy / nonincrease NLL relative to their frozen starts on the new panel, including two total rollbacks. This is measured stabilization, not generalization guarantee. All 27 completed actual model/calibration binaries replay exactly, no historical code modified. No broad LLM or physical quantum advantage.

## 6. Unified typed entry and validation
`axiom_gtc.r40_architecture.compile_task(kind,payload=...)` adds `r40-phase`, `streamed-observables`, `rational-verify`, `typed-proof-search`, `fault-path-recovery`. Prior explicit kinds route unchanged. New focused integrated run 40 passing tests; separate three actual decoder tests, plus component test/replay receipts. R39+R38 415 prior paths verified exactly. Hosted CI and official competition simulator not credited.

R40 provides a physically fault-audited lower-wire alternative, significant same-code recovery gains, strict streamed-memory admission and much lower logical phase depth, and broader exact math proof architecture. It does NOT meet actual 899/889 decoder width or universal superiority. Continue width research with coherent information representation / recomputation beyond certified clean-slot packing rather than claiming success.
