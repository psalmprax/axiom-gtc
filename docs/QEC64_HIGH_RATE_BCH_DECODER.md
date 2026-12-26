# Certified syndrome-only BCH decoding for the high-rate virtual CSS sector

Opt-in extension to AXIOM-GTC `8769f2b37d43eea49a7d2056af04ef9237ba98c1`. The existing 64-allocated/12-logical high-rate code has 63 cyclic active coordinates and one fixed spectator. Its X-word consecutive GF(64) roots are 1..12 (radius six), Z-word roots 1..6 (radius three). The field uses the selected primitive polynomial x⁶+x+1. The existing sparse cap, frozen benchmarks and both native executables remain unchanged.

## Certified construction and actual sector update

`BCHAxis` derives each of the six binary components of every consecutive-root evaluation from XOR combinations of the actual measured check rows (Gaussian row elimination, tracked coefficient masks). It independently replays every derived row; unsupported geometry raises `ValueError` rather than inferring unmeasured syndrome bits. The decoder takes **only** the measured packed syndrome and uses these verified linear maps; it never receives the actual physical error mask. Binary field syndromes are packed in byte lookup tables, then Berlekamp–Massey determines the minimal recurrence, Chien search finds inverse field roots, and the algorithm forms a binary representative of weight within its radius. Every uncached proposed representative is checked against the **entire** original measured syndrome, including extra checks and spectator. Malformed syndrome inputs raise; no bounded representative returns `None`. Arbitrary consecutive root starts 0..62, including wrap-around, and radii 1..7 are supported only if all required root rows actually lie in the check span.

In the original fixed-Z-spectator geometry, spectator X is recovered from its independently certified measured check; spectator Z is harmless. `BCHMultiCSSDecoder.correct(sector)` updates the actual `MultiCSSSector`; for a zero-logical residual frame, it avoids allocating/permuting 4,096 complex logical amplitudes, preserving the exact signed Pauli product phase. For nonzero residual logical masks it uses the existing canonicalizer, so undetectable logical operators are not silently erased. Abstention leaves state and framing unchanged. There are no changes to `MultiCSSSector.correct` defaults or frozen code for the preexisting table decoder.

### Optional hybrid lookup

`hybrid_radius=0` (default pure BCH), `1`, or `2` builds a bounded table of low-weight active patterns (including the independent measured spectator component as appropriate). Every cached full syndrome is independently replayed at setup. The immutable table is a fast path; all other syndromes fall back to the full BCH radius, not the table radius. A successful lookup is certified to match the measured checks; it does not prove that the underlying physical error lies within the recovery radius.

```python
from axiom_gtc.highrate_css64 import highrate_css64
from axiom_gtc.multi_css_sector import MultiCSSSector
from axiom_gtc.bch_css_decoder import BCHMultiCSSDecoder
code = highrate_css64()
decoder = BCHMultiCSSDecoder(code, hybrid_radius=2)
state = MultiCSSSector(code).pauli(0b101101, 0b110)
syndrome = state.syndrome()
assert decoder.representative(syndrome) is not None
assert decoder.correct(state) == syndrome
```

## Measured fixed-spectator high-rate results

[Receipt](../benchmarks/qec64-highrate-bch-decoder-receipt.json), 2026-12-26, one CPU runtime. The exact existing radius-3 table baseline and optimized variants receive identical measured syndrome pairs. Complete-correction trials include fresh logical state setup and identical copied full logical outputs in both arms. Table setup/retained allocation is measured separately from warm queries; `tracemalloc` reports incremental Python allocations during decoder construction, excluding already imported field/code definitions and not whole-process RSS. Packed certificate and GF multiplication table payloads are 872 and 4,096 bytes respectively before lookup/Python overhead.

| Decoder | Setup time | Incremental retained bytes | Warm 512 mixed ≤3 queries | 512 ≤2 queries | Complete 512 mixed logical corrections |
|---|---:|---:|---:|---:|---:|
| Existing radius-3 table | 278.880 ms | 16,508,536 | **1.871 ms** | 1.028 ms | 26.302 ms |
| Pure BCH 6/3 | **3.210 ms** | **75,992** | 23.868 ms | 15.717 ms | 55.096 ms |
| Hybrid radius-1 + BCH 6/3 | 6.548 ms | 93,760 | 19.690 ms | 11.244 ms | 33.066 ms |
| Hybrid radius-2 + BCH 6/3 | 41.796 ms | 688,708 | 10.754 ms | **0.814 ms** | **24.642 ms** |

Large table lookup remains faster for a mixed weight-0--3 syndrome-only workload; hybrid2 is about 1.26× faster on the all-≤2 query panel, about 1.07× faster for full mixed logical state output on this run, with ~24× lower retained Python setup allocation. Timings are three repeated deterministic panels, variable CPU time, not general speedup claims. Pure BCH retains ~217× less measured construction allocation than the old table and has much stronger X correction radius but slower warm query time. Hybrid2 holds 4,034 X + 2,017 Z entries vs 43,745 + 41,728 in the old table.

- Exhaustive **87,490** physical weight-0--3 masks (43,745 per axis) recovered exact active representatives from independent direct-check parity; spectator X retained and harmless spectator Z removed as expected.
- 300 independently seeded X cases of active weights 4, 5 and 6 (100 each) with seeded Z ≤3 and independent spectator components: BCH and both hybrids recover all exact representatives; old radius3 table admits 0. Full logical state phase matches. This is measured plus BCH distance argument, not exhaustive enumeration of all weight-six patterns.
- 160 seeded above-radius cases in the final fixed-geometry run abstain; independent logical witness controls preserve nonzero logical action. Other above-radius syndromes can alias valid low-weight syndromes: abstention is not an error-weight oracle, and no universal beyond-radius guarantee is made.

## Actual selected spectator-X graph extension

The graph transformation fixes an X-type stabilizer `X_spectator X_T` instead of fixed Z spectator. For X errors the measured field roots encode effective active error `a XOR T` if spectator X is present; root rows are lifted with the required spectator coefficient and their full measured span is re-certified. For Z errors the active error is unchanged and the graph-X measured check determines the lifted spectator Z correction. The actual interim T={0} candidate and T={0,1} control both pass 420 effective-bound phase-bearing cases. The final candidate is **T={0,1,10,12}**, mask 5123. This uses the genuine selected APEDP receipt bytes copied into [`qec64-parity-optimized.json`](../benchmarks/data/qec64-parity-optimized.json), SHA-256 `243bcb5729b6cb6d31659fe567f25d84abb2c3d6c45c9b2f812e31140114d5c0`; final reported independent-data interval [3.546177903197236e−11, 3.615785070491516e−11]. Source X logical word enumerator counts at weights 10,11,12 are 0,9,58. These external code-distance/noise results are pinned source evidence, not recomputed by this decoder timing benchmark.

The pure effective BCH path does **not** by itself realize physical minimum-weight correction after the graph extension: for a physical spectator X with five disjoint active errors and T weight four, the effective active error can exceed radius six. Enable the separate physical-X route:

```python
decoder = BCHMultiCSSDecoder(code, spectator_x_mask=5123,
                            hybrid_radius=2, physical_min_weight=True)
# Public per-axis interfaces for integration with a different Z decoder:
x_rep = decoder.decode_x(measured_X_syndrome)
z_rep = decoder.decode_z(measured_Z_syndrome)
```

This route tries both spectator hypotheses by subtracting the spectator-X syndrome for the second branch, calls the certified active BCH decoder, lifts the representative, verifies the full original syndrome, discards physical weights >6 and chooses minimum `(physical weight, integer mask)`. Since any physical weight≤6 has at most six active errors in its correct hypothesis, BCH uniqueness covers both alternatives as needed. The source dX=11 guarantees logical correction for physical weight≤5, not all weight6. Low-weight representatives may differ by an exact graph stabilizer, so the correctness criterion is matching syndrome plus zero residual logical operator, not necessarily the original physical mask.

On 700 selected physical X weight0..6 cases (100/weight), including forced spectator/disjoint-active controls and paired Z≤3 errors, the selected candidate physical route has zero abstentions and zero residual logical actions in the random panel. The effective-only route abstains on 50/100 at each weights4,5,6. All full phase-bearing outputs agree with independent existing-sector recovery using the selected representative. A **negative logical control is essential**: weight5 error 20401356804 and weight6 error 9944247181835763712 have syndrome 2909136036 with a weight11 logical difference. The decoder chooses weight5 and leaves logical mask 178 for the weight6 error. The earlier T={0,1} explicit equal-weight pair 4276312 / 9223373137599528960, syndrome 8014637298, similarly selects the smaller integer and leaves logical mask229 for the other. The full source bound must be interpreted with documented logical ambiguity at higher weight, not a 100% recovery claim.

The final graph 700 X query panel took median 23.796 ms for effective-only and 61.969 ms for physical-minimum route, reflecting two hypotheses rather than a speed improvement. For actual low-weight models the hybrid cache reduces dominant syndrome lookup cost, but no universal advantage is claimed. This module's Z radius remains three; the APEDP full reported joint probability bound additionally requires a separately validated truncated-MAP Z route, and is **not** claimed realized by this decoder alone.

## Reproduction

```sh
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python benchmarks/bch_css_decoder_benchmark.py --out /tmp/highrate-bch-replay.json
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests -p test_bch_css_decoder.py -v
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests -p test_multi_css_sector.py -v
python benchmarks/replay_qec64_code_sector_frozen.py
```

New tests cover independent polynomial GF(64) root evaluations, arbitrary consecutive roots including wrap, unsupported span and full syndrome rejection, the actual signed 12-logical state, hybrid cache, graph physical selection, both concrete logical ambiguity controls, invalid input and source-hash receipts. Seven new and four existing multi-CSS tests pass; V1 frozen identity verifies. This is ideal binary data-error decoding in a known CSS code, not noisy stabilizer measurement, physical gate extraction, hardware fault tolerance or a replacement for quantum computers.
