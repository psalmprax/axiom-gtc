# R45 — projective interpolation and measured nonlinear arithmetic

**R39 remains preferred for the complete official decoder. R45 is a new bounded arithmetic architecture, not a completed replacement for R44.** Its two expensive core stages are now actually lowered and signed-branch replayed: generic projective extraction and its inverse (188,397 CCX) and a normalized-evaluator root phase stage (45,045 CCX). They do not yet compose into a complete gate-level decoder because polynomial synthesis and derivative normalization are not yet lowered, and the zero-pivot charts are only tested at word level. Widths 889 and 851 respectively, not a verified integrated peak.

## 1. Change of algorithm, not another small circuit patch

The previous R44 architecture extracts Laurent quotients by repeated suffix inversion. Switch to a linear CRT node representation: for fixed distinct irreducible quadratics q_i=z²+z+kappa_i over GF4096, U=product q_i, set G=polynomial part of Uf, then evaluate G at 35 extension-field nodes alpha_i. This gives a bijective 840-bit binary linear chart. The projective Thiele recurrence at a target node uses two 24-bit values (n,d), iterating (n,d) -> ((d+head_j(alpha_i)n)/q_j(alpha_i), n); the q_j(alpha_i) are nonzero constants. A single carry scales the next target node; at the end keep d/n as head and n as the next carry. Swap charts on zero pivots are implemented in the word-level model; the actual measured emitter refuses zero pivots by its declared full-weight generic promise. Full-weight planted panel had no refusals. All 96 lower/mixed weight diagnostic word-level cases (weights 0,1,2,5,10,20,30,31,32,33,34,35) recovered exact errors.

This interpolation architecture is inspired by the public Syed Asad Ali / Matt Liston DQI projective/confluent construction, not a claim of inventing Thiele interpolation or reproducing their decoder submission. Inspected openly released Apache-2.0 [generator archive](https://www.kaggle.com/datasets/mliston/vqcc-milestone-generators-32-30740), SHA-256 9fe082e0d22e3b95b802b0c0ba548c6798ebd869cff503446af2fb82ea11148e, mathematical reference generators/dqi/repo/src/dqi_math/model.py. No external code is copied into this module; the new implementation derives its own field tensor, measured arithmetic and simulator. In particular it does not claim their narrower full KMB.

A degree-24 field tower over GF16 gives 11 evaluation points x rank9, 99 scalar products per extension product, verified all 576 binary basis products. Actual forward and reverse chart are compiled via invertible binary elimination.

## 2. New measured branch identities

Quadratic norm identity: N(inv(x))=inv(N(x)), including zero under inv0. The basic measured inverse computes norm, inverts the subfield norm, scales components with HMR and settles all deferred output phases using the original recoverable value. HMR old scale operand followed by phase repayment is exact on its nonzero multiplier domain.

Improved multiplication correction: write an old-value debt for d/n as trace of a single subfield projection W times inverse norm. The classical HMR mask determines the trace-dual projection. Each extension rank term computes one AND into a clean helper; conditional Clifford fanout accumulates W; HMR removes helper and repays its phase. HMR W and repay directly by the bilinear mask contraction. No second 24-bit product bank. Recursively settle inverse-norm measurement debt via a phase-only norm recursion, base GF8 quadratic inverse ANF. All replacement measurements are X-basis measurement/reset with exact corrective diagonal phase; no computational-basis measurement of syndrome data.

| Actual full-size generic extraction (including inverse restoration) | basic measured | fast measured |
|---|---:|---:|
| Allocated width | 888 | 889 |
| Forward CCX | 107,838 | 94,191 |
| Reverse CCX | 108,090 | 94,206 |
| Total CCX | 215,928 | **188,397** |
| Synthetic full-weight input cases | 64 | 64 |
| Intermediate head/carry mismatches | 0 | 0 |
| Phase/restoration errors | 0 | 0 |

All gates are explicitly generated as X/CX/CCX/SWAP/HMR and classically controlled Clifford operations with measured outcomes; PCX/PCZ/PCZB/PZ encode classical parity/bilinear-mask functions and can be expanded into ordinary classical control without extra nonlinear quantum gates. Independent word-level rational recovery of all full-weight cases and exact signed bit-slice simulation of the emitted stage, including fresh independent HMR outcomes in reverse. This is not a KMB export.

## 3. Runtime-mask root stage

For a known monic locator D and already normalized evaluator R (R(x_j)=e_j), evaluate both incrementally with linear reversible frames. Root flag is AND of 12 negated locator-value bits using 11 CCX; phase on R bits is conditioned by the actual per-lane runtime mask; HMR-uncompute every AND and pay its CZ phase. All 4096 locator-value patterns checked. The actual full 4095-location GF4096 scan ran on 64 independently constructed 35-root locators and exact Lagrange normalized evaluators with varying classical masks per lane: **45,045 CCX**, 851 allocated wires, 21,318,570 CX, 45,045 HMR, zero phase/restoration errors. It requires the already normalized evaluator; this is not the whole problem.

The distinct arithmetic route therefore has a measured **core subtotal 233,442 CCX** (188,397 extraction including inverse + 45,045 root phase). R39's complete 317,271 static T-like reference leaves **83,829** costed gates for both directions of rational synthesis, normalized Forney evaluator conversion, integrated padding and all remaining control/cleanup. It is not a complete cost: no evidence that the missing stages fit yet. Different width/addressed gate accounting means official score cannot be inferred. R44's millions of CCX are not the baseline of a directly equivalent partial circuit. The verified stage result identifies a much stronger direction for closing the remaining gap, not an admission result.

## 4. Correctness gates and next required work

- Rank-certified K multiplier, all emitted stage values and measurement phases, all-valid small tests. 16 focused R42–R45 local tests pass.
- R39 frozen raw SHA 85580d99b0d71753e4a07f346e532c00eee9e886ff7943755fc2df0b12872af7 reproduced. Independent AXIOM-LOOP source scan removed only 64 provably guarded-zero CCX, yielding 317,207 static vs317,271. Retained-event replay passes; a matched synthetic KMB diagnostic had the same error counts and phase bitvector in both, nonzero baseline errors, so no official acceptance or practical active-T advantage claimed.
- Implement reversible synthesis (two-word head plus polynomial q_i times N + head_i times D). Then compute normalized evaluator via characteristic-two derivative relation D=a²+x b²; if p a+q b=1, inverse D' mod D is x p²+q². This provides a concrete dimension-halved Bezout route, not a fully lowered result. Need preserve required data and pay all measurement phases, enable zero-pivot charts, emit compatible complete KMB with runtime masks, test official distribution and compare actual T-like cost. No new preferred full decoder.
