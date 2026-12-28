# AXIOM-IR R4: a fixed-transcript affine obstruction in the 900-wire decoder

Independent exploration of the exact R3 decoder, SHA-256 `b0d6efe9c019cb80ab3f8efd3cade0ae501accecb15d67bd71b49908f8004637`. Its lifetime ledger is bound to SHA-256 `e076ac1a68d7bf4abe7db371d513e00965902734609ae6fdad14f65f2e3f4388`. No new full decoder is emitted, no narrower circuit is admitted, and the 889-wire target remains outstanding.

## Largest long-idle bundle

The actual KMB has a common 24,688,494-instruction untouched interval `[123063890,147752384)` for 12 allocated scratch wires: 881, 877, 867, 898, 866, 852, 863, 873, 899, 884, 857, 886. The touch scanner merges all operand arities before finding gaps. During 24,687,167 of those positions the original scratch occupancy is 60. If these twelve values could be safely decomputed and recomputed at the interval boundaries, 24,688,438 of the 39,737,240 source positions above 49 scratch would be removed (62.1292%). Still, 15,048,802 excess positions and peak 60 remain outside this interval. This is hypothetical occupancy, not a valid new schedule.

The first post-gap target use is a series of twelve classically guarded CZs (opcode 160), followed later by many CX, SWAP and CCX uses. Terminal HMRs of the bank are at 149631608–149631619. Therefore simply moving terminal HMR to the start of the gap is not a valid untouched-wire commutation.

## Finite exact counterexample to affine recomputation

A bit-parallel native replay evaluates 1,024 varying registered basis assignments with the 60 scratch bits and all classical bits initially zero. All assignments share **one fixed**, deterministically chosen HMR outcome per event. This uses the KMB branch-value model, with HMR treated as a reset and an independent uniform X-basis measurement outcome; phase gates do not change basis values. The simulation includes conditional classical updates, guard stack, X, CX, CCX, SWAP, CSWAP, and HMR. Each cut is at guard depth zero. The first 60,135 HMR events before the second cut have common outcomes across all basis assignments. The PRNG seed is `0x5EED28A904` and the SplitMix64 sequence also supplies the basis inputs. The tested implementation uses GCC's `std::bitset<1024>` on little-endian x86-64.

| Cut | Rank of all non-target rows + constant | Rank including all 12 target rows | Increase |
|---|---:|---:|---:|
| 123063890 | 877 | 889 | 12 |
| 147752384 | 843 | 855 | 12 |

Every target row adds rank. The rows are exact Boolean values, not probabilistic rank estimates. Any affine relation valid for every arbitrary basis assignment on that fixed transcript would have held on every one of these 1,024 assignments. The full rank increment disproves such a relation, including any nontrivial linear mixing of the twelve values and any coefficients adapted to that fixed classical transcript. This establishes a restricted obstruction for the **arbitrary-basis branch model**, not an impossibility over a restricted verifier input ensemble, not a bound for nonlinear representations, and not a quantum-information-theoretic lower bound. No claim is made about other input distributions or a fully different decoder architecture.

The complete matrix of 1,800 wire-value rows is stored in `docs/evidence/axiom-ir-r4-gap/fixed_transcript_rows.tsv.gz` (SHA-256 `81811a885efc16d0b6cfa109892a5dd43dc20c9910cb32bafa5312ef51384563`), and replaying its rank uses a separate Python integer elimination implementation with reverse pivot order. This independently checks the finite mathematical witness; it does not independently rerun the source circuit or prove the phase semantics of any modified circuit.

## Bounded nonlinear reconstruction screen

Across the target birth interval 121861129–123063889, the source writes these twelve scratch wires with 42 CCX (all within the first 328 instructions), 8,965 CX and 28 internal SWAP. The target bank remains partly dependent on these historical operand values; 7,323 later incoming CX originate from 192 registered wires. The proposed reconstruction model tracks the contribution of the 42 original products through internal bank CX/SWAP and treats external additions as a residual. All 42 products still occur in the bookkeeping at both cuts. On the fixed-transcript witnesses, at each cut **0/84 historical operands** can be affinely reconstructed from the remaining quantum values, **0/42 products** are themselves affine in that surviving state, and **0/12 residuals** are affine. This refutes the simple exact decomposition of each original operand and residual into affine forms while preserving the other quantum values. Some combined nonlinear cancellation or an alternative nonlinear computation may still reconstruct the bank; the experiment does not exhaust those possibilities.

## Reproduction

Run from the GTC root, with the original user-provided exact R3 raw KMB and matching lifetime ledger. They are not distributed in this repository. The command performs a hash check before executing a trusted pinned local input. Use a fresh output directory (do not overwrite the source).

```bash
r=scripts/axiom_ir_r4
source=/path/to/r3-candidate.kmb
ledger=/path/to/candidate.tsv
out=/path/to/new/output
mkdir -p "$out"
[[ $(sha256sum "$source" | cut -d' ' -f1) == b0d6efe9c019cb80ab3f8efd3cade0ae501accecb15d67bd71b49908f8004637 ]] || exit 1
[[ $(sha256sum "$ledger" | cut -d' ' -f1) == e076ac1a68d7bf4abe7db371d513e00965902734609ae6fdad14f65f2e3f4388 ]] || exit 1
python "$r/audit_gap.py" "$source" "$ledger" > "$out/gap.json"
g++ -O3 -march=native -std=c++17 "$r/fixed_transcript_witness.cpp" -o "$out/gap-witness"
"$out/gap-witness" "$source" "$out/fixed_transcript_rows.tsv" > "$out/gap-witness.log" 2>&1
gzip -n "$out/fixed_transcript_rows.tsv"
python "$r/verify_rank_witness.py" "$out/fixed_transcript_rows.tsv.gz"
g++ -O3 -march=native -std=c++17 "$r/product_recovery.cpp" -o "$out/gap-products"
"$out/gap-products" "$source" > "$out/gap-products.log" 2>&1
```

Without the private decoder and ledger, the archived witness still supports independent mathematical verification:

```bash
python scripts/axiom_ir_r4/verify_rank_witness.py docs/evidence/axiom-ir-r4-gap/fixed_transcript_rows.tsv.gz
```

The next viable direction is a nonlinear source-defined representation or a schedule transforming the producers and consumers of this 12-bit bundle together, not a local linear projection or an early reset. The original verified stage decoder is retained.
