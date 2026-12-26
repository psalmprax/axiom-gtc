# Native proof-action ranker: sparse Pauli contraction and lazy scheduling

Research only, opt-in. Parent 287631ff3533d28f194851c1b997951724a49bab. No retraining, changed checkpoint, default promotion, physical noise model, or quantum advantage claim.

## Mathematical transformation

The existing frozen 8-qubit real circuit has initial product RY inputs plus the two trained RY layers and alternating nearest-neighbor CNOT layers. The ranker reads 23 observables (8 Z, 7 ZZ, 8 X) through a learned scalar head. Conjugate the weighted observable backwards through the final CNOT layer, expand RY conjugation of X/Z on each qubit, then conjugate through the first CNOT layer, preserving Pauli phases. On the initial RY product state, every term containing Y has zero expectation. Each remaining term is a product of sin or cos of the eight input angles. Both existing learned hybrid checkpoints contract to **68 nonzero monomials**. The C engine evaluates the frozen 59→32→8 body and the compiled weighted observable, without allocating a dense 256-amplitude state or PyTorch tensors per action batch. Matched classical C route uses its 8→4 GELU layer. FP32 body and fused double observable accumulation can differ slightly from Torch rounding; this is not bit-exact and is not a physical QEC execution route.

Independent tests compare all 23 observables, six random theta vectors and 32 inputs each (4,416 individual expectation comparisons), against the existing native state-vector simulator (absolute tolerance 5e-14). On 1,024 random feature rows per learned checkpoint, score errors max 1.2e-6 to 2.03e-6. All 64 negative controls per checkpoint remain unproved. Lazy ordering scores a same-priority group only when search reaches it; singleton and immediate exact/False actions need no model. Memoized features are bounded (32,768 entries); scoring cache is per panel.

## Local measurements

Equal 128-node cap on 120 formulas, verified proof terms. Previously frozen strict third panel, five interleaved cold runs for matched optimized comparisons. Times are indicative single CPU measurements, not end-to-end LLM or hardware benchmarks.

| Strict panel | Proofs | Nodes | Median seconds |
|---|---:|---:|---:|
| Fixed structural | 113 | 2503 | 0.0204 |
| Original hybrid seed 1 | 118 | 1452 | 0.5210 |
| Original hybrid seed 2 | 118 | 1429 | 0.4912 |
| Native lazy hybrid seed 1 | 118 | 1452 | 0.0752 |
| Native lazy hybrid seed 2 | 118 | 1429 | 0.0739 |
| Native lazy classical seed 1 | 117 | 1494 | 0.0657 |
| Native lazy classical seed 2 | 117 | 1437 | 0.0511 |

Original timings use three cold runs in the first receipt; optimized lazy times use five interleaved runs in the second. Approx. 6.6–6.9× faster than original hybrid. Same strict proof counts and nodes. Fixed structure remains faster but proves fewer. The optimized hybrid is slower than the matched classical here.

A fourth panel uses seed 261270, 120 distinct formula shapes, alpha-disjoint from training/validation and all prior formula panels, no retraining.

| Fourth panel | Proofs | Nodes | Median seconds |
|---|---:|---:|---:|
| Fixed structural | 116 | 2467 | 0.0253 |
| Native lazy hybrid seed 1 | 118 | 1351 | 0.0468 |
| Native lazy hybrid seed 2 | 118 | 1351 | 0.0524 |
| Native lazy classical seed 1 | 118 | 1344 | 0.0512 |
| Native lazy classical seed 2 | 118 | 1359 | 0.0575 |

Both hybrid seeds are about 9% faster here than corresponding native lazy classical seeds at tied proof count. Hybrid seed 2 changed two expanded nodes versus Torch (1349→1351); no claim of bit-level or trace identity. This is a workload-specific timing advantage, not broadly demonstrated superiority.

## Fixed structural front end

Fifth alpha-disjoint panel, seed 261272, same learned checkpoints, 128 total nodes including failed first-stage work. Fixed 12-node cheap structural attempt then learned fallback. 85/120 solved by cheap path. Both hybrid direct 116/120, cascade 116/120. Hybrid time 0.06394→0.04788 s and 0.05477→0.05007 s, but nodes rise 1695→2038 and 1584→1932. Matched classical seed 1 116/120, seed 2 118/120; cascades retain counts, run 0.04545/0.04792 s. Fixed direct 110/120; fixed redundant cascade 104/120 (budget penalty). The learned fallback improves coverage versus fixed structural on this panel, but no universal hybrid-vs-classical win. The cascade is exploratory, not default.

## Reproduction and verification

- `native/proof_rank/build.sh --check` rebuilds binary byte-identically on GCC 14.2 Linux x86_64.
- Run the three `benchmarks/stem_native_ranker*.py` experiment entry points with `--out` and `--lean-out`; set `PYTHONPATH=src`, CPU Torch installed, and one OpenBLAS/OMP thread.
- Generated proof sources are stored as deterministic gzip archives (`gzip -n`); uncompress before running `stem_native_ranker_lean.py --lean <Lean executable> --files <.lean paths> --out <receipt>`. Lean 4.19.0 independently checks in 250-declaration chunks, with bad-proof and sorry controls. Total 6,047 axiom-free declarations: 1,410 + 3,277 + 1,360 (alternate proofs and panels are not unique theorem discoveries). Large monolithic audit previously overflowed the Lean stack; chunked verification completed.
- The frozen theorem grammar and learned training are still synthetic and bounded. Next gate: public independently selected intuitionistic theorem corpus, larger proof calculus, and matched compute-budget evaluation. No general mathematical intelligence, new physical law, physical QEC or quantum computational superiority established.
