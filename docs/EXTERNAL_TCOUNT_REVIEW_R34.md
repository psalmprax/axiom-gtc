# R34 independent compiler and model review

Stage baseline: `96a967fca9260acd9c3d23f564f00543c1d1b709` (R33). This review does not modify the historical frozen benchmark, promote a new default, or establish universal superiority.

## External T-count panel

All 48 published arithmetic signature-tensor blocks, no gadgets, were matched to the published unoptimized synthesis matrices. All archived AlphaTensor decompositions and inputs were checked for exact target tensor equality. Sources: [AlphaTensor-Quantum](https://github.com/google-deepmind/alphatensor_quantum) (3def81a), Circuit-to-Tensor (4d6f1f9; exact source repository and commit in runner pins), [TODD](https://arxiv.org/abs/1712.01557) and TOpt (60a65df). Refer to the protocol and raw receipts for full pins and target SHA-256 values. PyZX and TOpt are independent bounded external comparators; AlphaTensor counts are published offline outputs.

| Route | Output / status |
|---|---|
| Original inputs | 3971 T |
| Prior AXIOM R29/R30 portfolio | 3943 T; R30 exact admission 3/48, 45 refusals |
| New exact bitset pair elimination, best of raw and intrinsic coordinates | 3226 T (18.76% below original, 18.18% below prior portfolio) |
| Published AlphaTensor no-gadget | 3057 T |
| New versus published AlphaTensor | 1 win, 26 ties, 21 losses; 5.53% higher total T |
| Non-pilot subset (45) | 1 win, 24 ties, 20 losses |

The actual winning block was `hamming_15_high_block6` (75 versus published 77). The bitset route improves 44 of 48 R29 candidates and ties four. Grounded in the established TODD pair move, its GF(2) constraints preserve the third-order signature. Both original-coordinate and intrinsic-coordinate outputs receive an independent lifted phase correction certificate; if neither bounded search finishes, retain the original input. Raw route: 39 verified, 9 timed out; projected route: 47 verified, 1 timed out. Against original TOpt on 11 completed comparisons, six wins/five ties; against direct PyZX on 10, seven wins/three ties; against projected PyZX on 10, one win/nine ties. The remaining external routes timed out, so no complete-panel external runtime or win claim. Concurrent execution affected runtime. Initial adapter errors are archived separately, not counted as algorithm failures.

Reproduction: follow `benchmarks/external_tcount_review/PROTOCOL.md`; fixed receipts are under `results/`. A comparison of diagonal phase synthesis is not a full-unitary, fault-tolerant or hardware comparison.

## Independent QEC repeat

See [fresh 126,000-shot panel](INDEPENDENT_QEC_LOW_NOISE_REPEAT.md). IBM-native had fewer failures at p=.002 and .005 under the independently configured Tesseract decoder. At p=.001 the difference was inconclusive; the earlier low-noise cross2 advantage was not reproduced. Wires and other constraints differ and are documented. Do not promote an unsupported universal QEC superiority claim.

## Independent language modeling

See [larger-corpus comparison](../benchmarks/external_language_review/README.md). Simple previous-three-character counts outperform standalone hybrid or GELU models on Alice and on a 500,000-character Pride and Prejudice corpus. On Pride, after matched warm transfer training, quantum perplexities were 6.45601/6.50540 versus conventional GELU 6.45155/6.41377 and additive counting 4.31709 (equal-new-data controls 4.51468/4.49085). Historical longer-context memory still outperforms simple counting on Alice; entanglement-specific advantage remains unproven. The R33 index compresses a redundant table, not the underlying raw symbol stream by the advertised percentage.

## Repaired provenance and validation

Immutable historical source checks and new replay receipts preserve archived evidence. Original broad run: 806 passes, 372 skips, 3090 subtests passed, six optional-Torch collection errors, one missing Torch checkpoint and one host-only warp test timeout. Targeted remediation and tests addressed those failures; no full final suite result is claimed. See [provenance](HISTORICAL_BENCHMARK_PROVENANCE.md). Hosted CI has not established a passing run. Do not alter governance or inflate the bounded R33 rating.
