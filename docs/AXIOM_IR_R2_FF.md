# AXIOM-IR R2 exact finite-field resynthesis

## Scope and baseline

R1.2's 426-gate GF(4096) and 2,005-gate GF(2^24) payloads remain frozen and unchanged. These are isolated arbitrary-target multiply-XOR interfaces, three n-bit banks and zero extra ancilla. The study does not claim a whole-decoder count/width, actual DQI substitution, device runtime, algorithmic lower bound or physical circuit score.

## Implemented additional exact synthesis

- **Block-pattern elimination:** equal nonzero signatures on a column block cancel in one CX. First reduce the exact matrix to upper triangular form, then transpose and reduce that lower triangular matrix to identity; reverse/transpose the recorded operations into the circuit. Every proposed matrix is compared exactly; singular/malformed inputs are rejected.
- **Coordinate permutations:** jointly relabeling rows and columns creates a new synthesis ordering, mapped back on the actual gate labels with no physical swap or extra wire. Apply row/column dualities of transpose and inverse; reserve only support wires already present. Left/right nonlinear packing uses the existing exact commuting predicate.
- **Finite shortest templates:** enumerate the complete Cayley graphs of GL(k,2), k=1..4, (1, 6, 168, 20,160 matrices). Shortest-path BFS accepts at most four active wires. A dynamic partition of up to twelve consecutive CX gates in independent bank regions chooses exact small templates; the whole regional linear map is checked again. Optimality is limited to this local template model.
- **Final adaptive selection:** one additional bounded round at seed 110 (eight per block/duality; then the same local templates). This is adaptive selection, not another held-out robustness estimate.

## Matched benchmark and selected counts

| Source-bound kernel | R1.2 | Block best | Local template refinement | Final observed gate-minimum | CX | CCX | Width | Extra scratch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GF(4096) | 426 | 420 | 413 | **412** | 370 | 42 | 36 | 0 |
| GF(2^24) | 2005 | 1911 | 1896 | **1859** | 1760 | 99 | 72 | 0 |
| Independent sum | 2431 | 2331 | 2309 | **2271** | 2130 | 141 | separate | 0 |

160 fewer gates (6.58% relative to R1.2's 2,431), entirely CX reduction. No reduction in rank/Toffoli or logical width. The earlier 2,676 archived isolated portfolio is retained under R1.2.

The block-family exploratory seed 101 selected the left packing direction. The paired fresh seeds 102..105 compare identity-coordinate vs permuted-coordinate search with identical 12-trial per block/duality budget and same source/left packing. Permuted-coordinate search wins 4/4 for each kernel. GF12 fresh counts 422,420,423,424 vs 426 every identity control. GF24 fresh counts 1925,1925,1926,1918 vs 1971,1970,1973,1973. GF24's exploratory 1911 remained best; this is a search-selected circuit, not a held-out result. None-packed permuted controls are also recorded, with different regional candidate counts (not equal-compute). Small template and adaptive stages use explicit separate scope. Failed/unchanged candidate policies and search counts retained in JSON receipts.

## Gate cost vs depth

A simple fixed-stream dependency depth serializes all operations sharing a qubit; it assumes unlimited parallel operations on disjoint wires, with no routing, no hardware timing, no gate-duration differentiation. For GF12 426, 420, 413, 412 gates the depths are 118,114,113,120. **413 is an explicitly retained lower-depth alternative** at only one extra gate (113 instead of 120). GF24 2005,1911,1896,1859 gates have depths 513,635,475,445; the first block winner temporarily increased depth and is not promoted as a speed win. The final GF24 depth is 13.26% lower than R1.2's logical fixed-stream depth. The depth-alternative pair is 2272 gates, compared with gate-cost winner 2271. No physical execution performance claim.

## Reproduction and verification

Run from the repo root, using the existing Python environment:

    PYTHONPATH=src python scripts/benchmark_axiom_ir_block_network.py --output docs/evidence/axiom-ir-r2
    PYTHONPATH=src python scripts/benchmark_axiom_ir_exact_small.py gf12
    PYTHONPATH=src python scripts/benchmark_axiom_ir_exact_small.py gf24
    PYTHONPATH=src python scripts/benchmark_axiom_ir_r2_refine.py
    PYTHONPATH=src python -m unittest discover -s tests -p 'test_axiom_ir*.py'

The final manifest binds exact source/payload hashes, logical resource counts and depth alternatives. R2 tests replay exact regional maps, selected schedules and complete arbitrary-target Boolean ANF with zero phase; malformed, singular, wrong-wire and omitted-gate controls reject. APEDP's independent verifier also checks complete basis pairs and arbitrary-target ANF; its separate certificates are retained in the APEDP repository. R1.2 remains independently reproducible.
