# AXIOM-IR R1 finite-field adapter — experimental

## Scope and pinned source

This work packages existing exact arithmetic into an explicit FF/REV interface. It does not emit a new full DQI decoder, change a competition submission, or assert a physical speedup. Base GTC revision `00f180a6209f994ba755d65a08a18c0c01eefc56`. Actual GF(2^24) basis-product table and wire banks are copied from AXIOM-LOOP revision `9f7f98fc99eff686abbf71b0835f06a82af95498`, path `docs/evidence/omega-r6-actual-tensor.json`; the field basis charts were recovered using SCIENTIA-X `omega_field_isotopy.discover`. The GF(4096) case uses GTC's existing modulus 4179 and polynomial coordinates, a reference case rather than a recovered GF(4096) physical DQI block. Neither is extrapolated to arbitrary widths.

## Typed lowering

`axiom.ff.mul-xor/v1` binds a degree, irreducible polynomial and three invertible coordinate charts to a source tensor, rank-one terms, gate sequence and explicit cost. It lowers `(a,b,t) -> (a,b,t XOR ab)` for **arbitrary** input and target banks; scratch=0 means zero extra qubits above the three explicit banks. Field identities and every basis-product entry are checked with a separate carryless convolution and polynomial long division. The included ANF replay independently checks each gate and exact action on arbitrary input/target variables (not random computational basis samples only). Bad modulus, singular basis, corrupted tensor and incorrect terms are rejected.

`axiom.ff.mul-phase/v1` specializes to an identified scalar phase-only consumer: `|a,b> -> (-1)^parity(mask & ab)|a,b>`. This requires an external proof that the product is never observed as a register. It cannot replace a general multiply-XOR oracle or silently remove an arbitrary target. The target-free phase is tested symbolically; each nonzero projection yields a rank-full bilinear phase gate network at these field interfaces. Compared with clean product compute, scalar Z, and product uncompute, this local specialization avoids the temporary 24 (or 12) target wires and nonlinear multiplication gates. It is not a new whole-decoder workspace reduction and does not assume the real decoder has the needed phase-only consumer.

## Bounded frame selection

| Interface | Baseline CX | Selected CX | CCX | Interface width | Extra scratch |
|---|---:|---:|---:|---:|---:|
| Recovered actual GF(2^24) multiplier | 2185 | 2098 | 99 | 72 | 0 |
| Polynomial GF(4096) reference multiplier | 498 | 464 | 42 | 36 | 0 |

Actual GF(2^24) CX dropped 3.98% versus deterministic original seed 0. The previously recorded R10 first GF24 module had 2179 CX and 99 CCX; the selected candidate has 81 fewer CX, but full source splice and applicable source-interface matching remain independent acceptance obligations. Frame search 256 candidates for GF24 and 64 for GF12, existing GTC original/reverse policies; rank unchanged. No new mathematical rank record or hardware acceleration. Phase-only mode: GF24 350 CX + 24 CZ, width 48; GF12 46 CX + 12 CZ, width 24. Without external consumer proof it remains an alternate interface, not a decoder substitution.

The independently produced SCIENTIA-X GF4096 projective proposal was imported through the same typed API, its 144 basis products and arbitrary-target ANF checked again, and GTC recompilation reproduced all gates exactly. It improves 464→449 CX at unchanged 42 CCX and width 36 (9.84% less CX than original GTC seed 0). This is a genuine cross-repository transfer, not proof of a physical or whole-decoder improvement. The exact candidate and source receipt hash are in `reference12-scientia-mul.json`.

## Workspace pressure (IR-04)

The previous APEDP/LOOP R4 projection receipt supplies histogram-level evidence for five actual DQI windows. The benchmark independently aggregates reported counts above 49 from histograms; it does not replay the unavailable 170-million-instruction source. Every projected window still peaks at 60, and even one surviving 60-live point invalidates a 49-scratch fixed-lifetime allocation. The whole-source width remains 900 (840 data + 60 scratch), not 889. This is negative evidence against treating local witness cuts or arithmetic workspace=0 as globally sufficient. Joint source/lifetime proof, complete nonlinear rewrite/placement and full decoder replay remain necessary. None of the recorded projection results is represented as a new reduction from this adapter.

## Reproduction

```
PYTHONPATH=src python -m unittest discover -s tests -p test_axiom_ir_ff.py -v
PYTHONPATH=src python scripts/benchmark_axiom_ir_ff.py --loop-root ../axiom-loop
```

Exact receipts live under `docs/evidence/axiom-ir-r1/` and fixture under `tests/fixtures/axiom_ir/`. Timings, hosted CI, official verifier, full source replay and independent external admission are separate obligations.

## P0 source consumer audit (post-transfer)

A re-analysis of **all 156** published R7 natural projection matches across 283 actual field blocks identified 150 matching row spaces with zero physical scratch coordinates, two with one, two with four, and two with twelve. Exactly one prior-source block, `112466808–112471440`, has complementary normalized half banks both entirely scratch: `[840..851]` and `[852..860,876,877,880]`. It is the only natural-half candidate observed capable of omitting at least eleven physical scratch coordinates *if* a valid downstream consumer proof exists. These are two alternate choices in one block, not two independent savings. The actual GF24 fixture target `[0..23]` is entirely fixed data, so its target-free specialization alone cannot reduce the decoder's scratch width.

The R7 source hash `a09c...` precedes R11 splice `454e...` and clean-prune `89c8...`; the R4 pressure windows refer to the latter. The audit binds and verifies receipt hashes, but exact old/new offset mapping and downstream source gate traces are absent. It therefore refuses to align old offsets to current witness windows, or claim that the old-source candidate relieves a current peak. R7's 5,892 boundary probes (0 proved zero), 283 blocks (0 complete clean blocks), and 192 value-only sample shots (0 sample-zero) provide negative evidence against assuming clean target. R2's 12 dirty probes also yielded zero certified measurement equalities. This does not exclude other nonlinear or dirty-reversible transformations. The next admissible step requires the source-bound complete gate trace of the prioritized block, target's first-touch and retained input validity, original phase/measurement outcomes, a proved clean-state (if dropping a wire), and then independent global allocation. No DQI substitution is admitted by this audit.

Replay: `python scripts/audit_axiom_ir_consumer.py ../axiom-loop`; machine receipt `docs/evidence/axiom-ir-r1/consumer-audit.json`.

## External finite-field research transfer

Read-only source snapshots: [MaricelPS/verifiable-quantum-compilation](https://github.com/MaricelPS/verifiable-quantum-compilation) at `23cbf3b0ce340474866a2cd66faa0ca5ec6c8639` (MIT, copyright María Pérez Schmit 2026), and [andigu/uncompute](https://github.com/andigu/uncompute) at `64b5a13aa249f1360846657392e6c66817b26d0f` (Apache-2.0). External scripts/notebooks were never executed; no external source code or constants files were copied into the package. We constructed our own GF(4^6) CRT adapter using existing GTC field operators and the mathematical construction described in MaricelPS `dqi/gf4_mul.py`. Source read-only benchmark hashes are recorded in the evidence.

Five projective degree-one points and three irreducible degree-two residues determine an unreduced degree-ten product over GF4. Each degree-one product requires 3 binary ANDs, each degree-two remainder product requires 9. Thus 5×3 + 3×9 = 42 terms. Output values were reconstructed by solving a vector-valued binary linear system over **all 144** bit-basis products, independently checked against the exact polynomial source tensor. No reliance on random reconstruction samples. The new basis chart systematic search covered 128 root/generator pairs and 160 additional quadratic charts (288 constructions, including overlaps); 32 frame trials per construction. Candidate root 71, generator 4, quadratic indices (2,3,4), greedy seed 5 produces **437 CX +42 CCX**, width36 and zero additional scratch, versus the previous exact 449+42 SCIENTIA-X polynomial basis candidate (2.67% fewer CX, 2.44% fewer total gates). Independent APEDP certificate and independent local arbitrary target ANF agree. This improves the *frozen local primitive*, not an official DQI score or entire decoder width.

Robustness control: the incumbent and new fixed tensors were independently compiled using the same four policies with 56 fresh seeds (224 trials each). The CRT candidate wins109/ties3/loses112; median counts 570 vs 564, fresh best503 vs495 (CRT vs projective). The selected 479-gate circuit is valid, but the new chart family does **not** show robust superiority over the existing projective chart and the initial discovery budgets were different. Preserve both in the portfolio.

Uncompute's frozen KT12 constants use polynomial modulus 4331; GTC reference uses 4179. Direct transfer fails exact tensor validation. All 12 field isomorphisms from 4331 to 4179 were enumerated and each transformed tensor verified. Best of 384 frame candidates was 491 CX +42 CCX (533 total), worse than both GTC incumbent and CRT. The external decoder's 442,397 Toffoli/1,837 peak qubit accounting and Maricel's independently reported 966,684 Toffoli/1,811 qubit DQI v4 are **distinct circuit/instance/acceptance artifacts**, not substitutes for ours or official score claims. No external GF(2^24) multiplication kernel was identified in the inspected DQI modules.

The initial Maricel quadratic tower multiply54/inverse78 are not stronger than GTC's existing multiply42/inverse66. Uncompute's `inv_word` reports 66 forward +36 cleanup after early intermediate erasure; GTC's earlier scaffold preserves intermediates and independently verifies 66+0 cleanup, width42, 30 outcomes. A same-base existing in-place GF8 variant verifies 66+3, width39, 27 outcomes. The still-live scaffold changes temporal resource tradeoffs, so the scalar gate totals are not equivalent live-range comparisons. Both GTC inverse variants were freshly replayed against APEDP's independent verifier for all 4,096 inputs and all HMR outcomes. No new inverse-width record; no external code copied.

Reproduce source experiment: `PYTHONPATH=src python scripts/benchmark_axiom_ir_external_fields.py <maricel-checkout> <uncompute-checkout>`. Only reads constants and emits/checks local circuits. Source-bound best primitive: `reference12-crt-mul.json`; held-out controls and inverse proof receipts in the same directory.

## Cost-aware linear topology resynthesis (post-CRT)

The local 479-gate frozen CRT candidate and 491-gate frozen SCIENTIA-X projective candidate both have 42 CCX and three 12-wire banks. In the 479 circuit, the final CX-only region alone originally held 159 CX gates. A new compiler pass does not alter field terms, relocate CCX gates, introduce ancillae, or assume zero inputs. It decomposes contiguous CX-only regions into disjoint banks, reconstructs the exact GF(2) matrix, and considers four equivalent forms (matrix, transpose, inverse, inverse-transpose). For each, it compares strict pivot/order strategies and both Gauss–Jordan and triangular elimination. It accepts a shortening only after independent matrix equality. Finally, identical controlled-X gates can cancel across intervening controlled-Xs proven to commute. No unsupported gates or cross-bank CXs are silently accepted. This is logical all-to-all gate count topology, not a routed hardware coupling or depth benchmark.

Matched search: 16 fresh deterministic seeds on each of the two frozen circuits, 16 column orders per eligible bank/region, four dual forms, three pivot rules, two elimination styles. The two sources have 129 bank regions each. Each candidate is monotone versus source. Exact selected results:

| Fixed arithmetic chart | Original gates | Selected CX | CCX | Selected gates | Median across 16 seeds | Width | Extra scratch |
|---|---:|---:|---:|---:|---:|---:|---:|
| CRT | 479 | 403 | 42 | 445 | 449 | 36 | 0 |
| SCIENTIA projective | 491 | 391 | 42 | **433** | 436.5 | 36 | 0 |

Projective wins **16/16** matched seeds. The earlier smaller frozen CRT is not the best after this optimization. Relative to the prior overall 479 incumbent the new portfolio-selected 433 has 46 fewer gates (9.60%) and 46 fewer CX (10.53%). Its same-chart improvement is 58 fewer gates (11.81%). Linear resynthesis supplies 54 CX savings on the projective candidate and commuting cancellation supplies the remaining four; CRT has corresponding 32+2. No CCX/rank reduction, no added scratch, no entire decoder substitution. APEDP independently verified exact 144 basis pairs, arbitrary target and zero phase for both chosen networks, canonical payload hashes `41a35f61bb90e2b0d28994de1bfcd9f978a67c80b59698b732784c8e3a86c649` (433) and `da17f33a63b817d0618ad59e238c6f445abe17dd9469220648907d8b6e549b96` (445). Preserve 479/491 baseline receipts and both optimized candidates. Random local matrix tests and negative cancellation controls pass; the original benchmark is not replaced retroactively.

Reproduce: `PYTHONPATH=src python scripts/benchmark_axiom_ir_linear_network.py --output /tmp/axiom-ir-linear`; independently replay both selected certificates via the focused test suite. Receipt `linear-resynthesis-benchmark.json` lists all 16 paired samples; both exact candidates in `reference12-{crt,scientia}-linear-mul.json`.

## GF(2^24) actual source-interface transfer and nonlinear-boundary packing

The archived actual 2^24 recovered DQI bilinear interface, 2,098 CX +99 CCX =2,197 gates, is frozen as the comparison. The same matrix resynthesis pass transfers to its independent 24-wire banks. In addition, `pack_nonlinear` moves a CX across a CCX only when neither target is a control of the other gate, and it commutes with every intervening CX it passes. A stable partition of each linear region supplies this structural proof; leftward migration is the inverse-order version of the same proof since all gates are involutions. No noncommuting operation is moved. Neither source gate count nor CCX positions in nonlinear order change on migration alone. Actual total CX savings come only from subsequent independently matrix-certified linear resynthesis and exact commuting cancellation. Boundary-crossing counts are *not* removed gates.

Fresh equal-budget panel: eight deterministic seeds 64–71, eight column orders per eligible bank/region, source frozen. In the original order, immediate identical-gate commuting cancellation finds zero. Rightward packing moves zero CX across CCX; leftward packing executes 12,166 safe CX/CCX crossings, changing the arrangement but no gate count. Subsequent matrix resynthesis on the left-packed arrangement wins 8/8 matched fresh seeds against the ordinary arrangement. The minimum, median and worst total gates are 2,066/2,072/2,088 vs 2,122/2,127.5/2,133. Both exact candidates maintain 99 CCX, 72 interface wires and zero extra ancilla. No physical routing or wall-clock inference claim.

A separate adaptive second-round experiment freezes the first-round 2,066-gate winner, and runs four additional matched seeds 72–75 for no migration, right migration and left migration, eight orders per region. Rightward migration now permits 9,975 crossing events and wins all four matched seeds (the prior left schedule already exposed a different linear arrangement). The selected best is **1,906 CX +99 CCX =2,005 total gates**, 192 fewer than the archived 2,197 (8.74%), and 61 fewer than the frozen 2,066 first-round source (2.95%). This second adaptive pass uses additional search budget and is reported as a separate experiment, not as the first panel's holdout result. The selected gate list still has all three arbitrary 24-wire banks and no scratch; the GF12 433-gate benchmark remains unchanged.

| Frozen or selected candidate | CX | CCX | total | width | extra scratch |
|---|---:|---:|---:|---:|---:|
| archived actual GF24 | 2098 | 99 | 2197 | 72 | 0 |
| first ordinary resynthesis | 2023 | 99 | 2122 | 72 | 0 |
| first packed resynthesis | 1967 | 99 | 2066 | 72 | 0 |
| second adaptive pack/resynthesis | **1906** | 99 | **2005** | 72 | 0 |

Independent APEDP verified the full arbitrary-target gate ANF, all 576 source basis products and zero phase for each new payload. Canonical hashes: ordinary `7aec51baa5170a07ba2d49440a1aa660191ebe2d8efa9487826ccb32706cce84`; first packed `5be17eb851ca71b1a1524666d4e6e8bc3c40094ce42b88067b7ab341c29728db`; second `89ee4a13ca46fef4dfb20511a742a453803eabbb4919f7cdf39d0e47d20b5e2f`. This is a genuine gate-count improvement on a recovered actual primitive. It neither emits the full decoder nor alters the global workspace certificate or official competition score. The source's target bank `[0..23]` is fixed data, not scratch, as reported in the earlier P0 audit.

Reproduce first round: `PYTHONPATH=src python scripts/benchmark_axiom_ir_gf24_linear.py --output /tmp/axiom-ir-gf24`; second round: add `--second` (uses the frozen first-round winner in committed evidence). `actual24-{linear,packed-linear,second-linear}-{benchmark,mul}.json` bind all exact candidates and full deterministic seed results. Regression tests verify raw migrations in both directions, rejected unsupported gates/control overlap, all selected gate actions and exact recompilation. Preserve archived 2,197, first-round 2,122/2,066 and GF12 433 receipts.

## GF12 cross-boundary transfer and final isolated pair freeze

The frozen 433-gate GF4096 projective circuit (391 CX +42 CCX) was subjected to a separate matched eight-seed panel (76–83, eight linear orders per bank/region), comparing no packing, right packing and left packing. Immediate commuting cancellation alone removes zero gates; right packing moves zero CX, left packing permits 1,217 exact controlled-X crossings. Leftward packing plus resynthesis wins 7/8 seeds (one seed favors no packing), best 428 gates. A subsequent separate matched four-seed pass on the frozen 428 winner (84–87, equal eight orders per region) tests none/right/left again; rightward 1,189 crossing events and leftward 79 do **not** improve on the repeated no-packing control. The best **426 =384 CX +42 CCX** comes from no further migration (seed86). We preserve this negative second-round result rather than infer that packing itself is always beneficial. Both selected payloads independently pass all 144 basis products, arbitrary-target ANF and zero phase checks (APEDP canonical hashes `bb23c094cf324bf815a809111848a2b08bd505367383738ecc8275db82a0b907` and `6c455bbfd12cd95ed4a86da1cd3c0076ba616fc82f35d1cb4ae540c2ccfe467e`). Width36 and zero additional scratch remain unchanged. The prior 433 receipt remains frozen as historical comparison.

Final selected isolated pair (one invocation of each, arithmetic sum of logical gate counts only):

| Exact kernel | selected CX | CCX | total gates | individual interface width |
|---|---:|---:|---:|---:|
| GF4096 polynomial reference | 384 | 42 | 426 | 36 |
| actual recovered GF(2^24) | 1906 | 99 | 2005 | 72 |
| Sum of isolated gate costs | **2290** | **141** | **2431** | not a combined allocation |

That is 7 gates fewer than the immediate earlier 433+2005=2438 pair (0.287%), and 245 fewer than the archived 479+2197=2676 pair (9.16%). The sum is **not** a count for the decoder's actual multiplicity, a concurrent width, a Toffoli improvement, or an official score. The source interface basis identities are different; no unproved field basis conversions or decoder substitutions are implied. Freeze the exact per-kernel payloads and source-bound manifest `frozen-isolated-portfolio.json` for future comparisons.

Reproduce: `PYTHONPATH=src python scripts/benchmark_axiom_ir_gf12_packing.py --output /tmp/axiom-ir-gf12`; add `--second` to replay the frozen 428-stage panel. See both paired benchmark files and exact payloads `reference12-packed-linear-mul.json` and `reference12-second-packed-mul.json`.
