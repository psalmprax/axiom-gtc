# R39: joint binary affine geometry and reversible phase dictionary

R38 is the frozen benchmark: see `benchmarks/r39/R38_BENCHMARK.json`. All 197 listed source and working paths across AXIOM-GTC/LOOP verify; older evidence and the competition submission are unchanged. This work concerns diagonal phase-law synthesis in the supported logical library, not arbitrary full unitaries or hardware routing.

## Architecture
* **Joint zero-signature flips.** For odd-parity set S and 4-flat zero cubic signatures F,G (zero omitted), gain(F xor G)=gain(F)+gain(G)+2|F∩G|-4|S∩F∩G|. An overlap on absent coordinates can enable an improvement unavailable to either move independently. Enumerate a bounded geometric library of 2D quotient faces and exhaustively score all singleton/pair moves within that library. Independently verify the cubic signature and restore the whole mod-8 phase law.
* **Reversible dictionary.** A CNOT changes chart row t to row t xor row c. The coefficient c of every parity then toggles iff its coefficient t is set. Choose a strictly support-decreasing GF(2) change; synthesize phase law in the chart and uncompute. Checkpoints every eight changes (up to 64) are evaluated using actual emitted CNOT and local-rotation depth. Closed parity tours use exact Held–Karp for <=8 nontrivial parities, otherwise deterministic nearest/insertion plus bounded 2-opt. Try deterministic pivot grouping alternatives and both group orders. Chart support is only a proposal heuristic; only independently verified resource outcomes are selected.
* **Continuous extension.** Preserve exact rational/rational-pi PhaseAngle coefficients, rather than restricting to Clifford+T or rounding to a gate grid. Symbolic full affine phase signatures agree exactly, up to irrelevant global phase. Generic rotations counted as rotations, never inferred T.
* **Combined compiler.** `axiom_gtc.r39_phase_compiler.compile_joint_phase` and `compile_continuous_chart` expose explicit hard resource caps and default no resource increase relative to the input R38 walk. Unsatisfied budgets refuse. Wider than 160 odd masks refuses geometric flat census while retaining other admitted routes. These routes are bounded, not global-optimal synthesis claims.

## External 48 no-gadget continued panel
Frozen R38 T-min witnesses 3095 T, strict witnesses 3184 T. The independent starting full costs were reproduced in every row. Joint-flat standalone reduces 3095->3085 aggregate T; old pair rerun 3095->3092, R38 individual flat rerun stays 3095. Joint route strictly beats both matched continuations on 3 cases; across R38 T-min starts it discovers 5 genuine paired escapes (combined gain greater than either single move). Strict-start panel contains 12 such paired escapes. Extra search/work explicitly reported; the joint route is not universally better.

The significant advance is *jointly optimizing actual resources*:
| Frozen/experimental policy | T count | CNOT | Sum of logical case depths |
|---|---:|---:|---:|
| R38 strict | 3184 | 24902 | 26343 |
| R39 chart alone, same strict phase law | 3184 | 22026 | 22091 |
| **R39 combined, per-case no CX/depth increase** | **3108** | **22352** | **22329** |
| R38 T-min | 3095 | 26088 | 27525 |
| R39 chart alone, same T-min phase law | 3095 | 22962 | 23027 |
| R39 unconstrained combined | 3083 | 23212 | 23303 |
| Published AlphaTensor (offline no-gadget) | 3057 | not compared | not compared |

Strict combined T −2.39%, CNOT −10.24%, logical-depth sum −15.24%; 15 rows reduce T, 44 rows reduce CNOT and 44 reduce depth, no per-case CX/depth regression. The chart-only procedure reduces CNOT in 44/48 strict rows, independently measured at fixed T count. Chart-free optimized tours achieve 23210 CNOT (strict) versus dictionary 22026, so the reversible chart is materially useful beyond local tours.

Unconstrained T reaches 3083 vs external 3057, gap 0.85% with 5 wins, 32 ties, 11 losses (R38 3/33/12). This is continuation on reused external tensors, not unseen superiority; resource counts against AlphaTensor are unavailable. T-min and strict policies are different feasible objectives.

## Independent fresh synthetic panels
Fresh exact pi/4 phase laws:
| cases | R38 CNOT | R39 CNOT | R38 depth sum | R39 depth sum |
|---|---:|---:|---:|---:|
| 8 hidden-coordinate structured | 5852 | 4498 (−23.14%) | 6266 | 4337 (−30.79%) |
| 8 independent random | 9394 | 9168 (−2.41%) | 9844 | 9582 (−2.66%) |

All 16 exact, all reduce both CNOT and depth, T unchanged. Eight further fresh rational/rational-pi continuous phase laws (4 structured and 4 random) all preserve the exact symbolic phase law and rotation count. Structured CX 3018->2374 (−21.34%), depth 3228->2346 (−27.32%); random CX 4772->4636 (−2.85%), depth 4980->4818 (−3.25%). No claims about arbitrary noncommuting circuits or noise.

## Verification
Eight focused tests include 50 exhaustive fixed-library pair comparisons, 30 independent surface checks, 20 optimal seven-point tour comparisons vs all permutations, 1,024 small independent phase-basis checks across chart cases and exact resource refusal. Every selected actual circuit checked against source full phase signature. All receipts, fixed protocols and reconstruction runners under benchmarks/r39 and scripts/benchmark_r39_*. Compressed JSON receipts are lossless; raw JSON reproduces via the runner, and can be compressed with Python gzip. No hosted CI or physical experiment claimed.
