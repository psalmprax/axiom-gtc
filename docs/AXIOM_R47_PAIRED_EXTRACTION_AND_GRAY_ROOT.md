# Paired extraction phase credits and additive Gray root scan

## Paired generic extraction

For a compute–diagonal-mark–uncompute composition, a sign arising from X-measure/reset of an old multiplication input can be repaid after the inverse restores that input. This is valid for each measurement branch and diagonal marker, not a standalone phase-correct forward gate. The new `r47_extraction_debt.py` records measurement bit IDs and their restored wire mappings; the marker is deliberately restricted to diagonal operations on data with existing classical bits. The reverse recreates old values and pays all debts.

A second improvement in `r47_division_credit.py` makes forward division's norm reciprocal value-only, records the nested measured phases, and pays them at exactly corresponding intermediate values in the reverse's repeated reciprocal evaluation. Reverse evaluation retains its own full phase settlement. The forward division's erased norm inverse is repaid at the recreated reciprocal; erased pre-scaled multiplicand phases are paid from the restored original and a bilinear conjugated-product phase. The normalizer/selector is nonzero under the same generic chart promise. All previous operator paths remain opt-in/frozen.

| Full paired extraction (64 fresh generic 35-root cases and a nontrivial diagonal marker) | R46 exact per scale | Paired multiplication debt | Paired multiplication + division credits |
| --- | ---: | ---: | ---: |
| Width | 889 | 889 | 889 |
| CCX | 187,362 | 173,592 | **166,872** |
| CX | 10,971,080 | 10,606,872 | 10,439,082 |
| HMR | 16,560 | 13,500 | 11,820 |
| SWAP |29,334|26,546|24,796|
| Phase/restoration errors | 0/0 | 0/0 | 0/0 |

20,490 fewer CCX (10.94%) than R46 extraction, at identical width. Independent follow-up exported the paired result through original Kickmix KMB: 12,241,979 native instructions, 166,872 CCX, 889 qubits, depth 1,364, all 64 cases exact. See combined report and bridge receipt. Small-degree tests and negative marker controls pass. Do not mix this forward half with an arbitrary non-diagonal process. The eventual synthesis/root/denormalization *whole middle* must be independently shown diagonal and compatible with the restored data and immutable phase ledger before claiming a complete decoder.

## Additive Gray scan

Lucas's theorem factors polynomial translation in characteristic two into binary-index shears: for each degree-index bit k, each i with that bit set contributes a^(2^k) times coefficient i to coefficient i-2^k. For a known monic leading coefficient, the same term is a constant XOR; no extra polynomial register. The reflected Gray traversal uses a binary independent field basis selected by greedy minimum weighted shear cost and the field logarithm to keep original runtime mask address conventions. Once all nonzero field points are visited, a final translation restores the starting coefficient chart.

Actual full-size signed replay on 64 fresh planted 35-root normalized evaluators and independent runtime masks:
- R45 multiplicative: CX 21,318,570; SWAP 1,466,010; CCX 45,045; width 851.
- Gray route: CX 15,720,740; SWAP 0; CCX 45,045; width 851; exact sign and restoration.

The Gray route was subsequently surpassed by the independently developed recursive subspace route, which is tested separately. No default changes. The greedy claim covers the translation-cost matroid selection for fixed reflected Gray weights, not all possible additive walks. See exact receipts `benchmarks/r47/gray-root.json` and `benchmarks/r47/paired-extraction-debt.json`.
