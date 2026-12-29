# R40: dynamic affine residence, exact commuting schedules, and higher-order parity spans

Frozen R39 [benchmark](../benchmarks/r40/R39_BENCHMARK.json). Research candidates only; no default or official competition change.

## Architecture
* **Dynamic affine residence** keeps a changing reversible basis throughout a diagonal phase law instead of closing each pivot tour. After row t ^= row c, every pending parity coefficient c toggles iff t is set. Emit phases as soon as the desired row resides, including intermediate rows. Five deterministic ranking modes, identity and prior accepted chart start; exact final linear reconciliation. Every selected circuit preserves the complete symbolic diagonal phase (not just cubic T signature).
* **Commutation-aware scheduling** builds only the true semantic order constraints, distinct from physical-wire conflicts. CNOT(a,b) commutes with CNOT(c,d) iff a != d and c != b. A Z rotation on a control commutes with that CNOT, not on its target. Gates placed in one logical layer must still use disjoint wires. Four deterministic list schedules forward and backward; exact permutation legality checked by every conflicting pair in original implementation and by a separate linear max-position check in revised implementation. Commuting involution cancellation / phase fusion is separately verified; the final symbolic phase law must match. Baseline retained under hard T/CNOT/depth caps.
* **Higher-order affine span** builds a library of exact zero cubic signatures (4-flats). In a fixed rank-limited span, exhaustively enumerate all XOR combinations by Gray code to optimize 2|S∩v|−|v|. Candidate clusters are heuristic, finite-search optimum only *inside* the selected span. Four-flat sum on mod_adder_1024_block9 improves T by four vs two for the best available pair in that library. Independently restore full mod-eight phase law before actual gate lowering.
* **Exact small-circuit depth**: unit-duration operations, noncommuting precedence, all-different per-wire time slots, deterministic one-worker CP-SAT with 1-second limit. Independently check feasible order, wire exclusivity and full phase law. Analytical lower bound is max(longest precedence chain, gate count on the busiest wire). No global circuit optimality claim.

## Frozen 48 external R39 strict witnesses
Each starting circuit reconstructed exactly (digest and cost checked); no new parity source matrices, no historical changes.

| Resource | Frozen R39 strict | Dynamic only | Final bidirectional scheduling |
|---|---:|---:|---:|
| T | 3108 | 3108 | **3108** |
| CNOT | 22352 | 22217 | **22185** |
| Sum logical case depths | 22329 | 20823 | **17341** |

Final depth −22.34%, CNOT −0.747%; 47/48 improve depth, 15/48 improve CX; no per-case resource regression. Exact replay reconstructs all 48 selected circuits, source signature, SHA and resource counts; analytical fixed-multiset lower bound attained in four, aggregate lower bound 11,442 (not a general depth optimum). Forward-only combined span/dynamic/scheduling reaches 3108 T, 22185 CX, 17344 depth; bidirection gains three additional depth units. Independent revised verifier reruns remaining 15 combined cases, all selected costs and SHA match original all-pair audit.

Higher-order span alone 3097 aggregate T vs R39 joint-flat rerun 3097 and old pair rerun 3093; no strict T improvement survives full resource constraints. Unconstrained continuation from R39 strict inputs reaches 3085 T, worse than frozen R39's distinct 3083 T-min policy. Do not claim new universal T advantage or compare this as an AlphaTensor win.

### Fresh phase laws
The 12 preregistered synthetic laws all reduce logical depth:
| Law | CNOT before→after | Depth sum before→after |
|---|---:|---:|
| 3 hidden-coordinate pi/4 laws | 1036→1035 | 1027→726 |
| 3 unstructured pi/4 laws | 1640→1635 | 1810→1661 |
| 3 hidden-coordinate rational/rational-pi | 1022→1020 | 1048→938 |
| 3 unstructured rational/rational-pi | 1616→1614 | 1763→1645 |

Exact symbolic coefficients, no phase-grid approximation. Continuous rotation count retained; no inferred T count.

### Bounded exact scheduling
12 of 48 frozen circuits meet the <=160-operation criterion; 36 size exclusions retained. On those 12, T 298 and CX 692 unchanged, depth 704→623. Four solver OPTIMAL statuses, three analytically optimal with solver not needed, five UNKNOWN retain verified heuristic schedule. Three independent analytical optima, no claim of independent proof of the solver-only optimality. All full source phase signatures match. These are additional scheduling diagnostics, not the policy used to inflate primary results.

All runners and receipts under scripts/benchmark_r40_* and benchmarks/r40. Independent replay script verifies primary selection, exact phase and SHA. See focused tests and combined integration log. Logical-layer savings are not physical execution times or hardware depth.
