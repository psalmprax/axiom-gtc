# R44 — exact dual representations and rolling tensor compilation

**R44 is a better research implementation of R43's fixed-mask 887-wire phase oracle, not the official decoder.** Preserve R43 as the architectural reference and R39 as the official preferred performance benchmark. Full-size native replay of the same R43 streams was repeated; every macro expands to exact reversible gates. No official KMB or physical hardware speedup.

## String theory relevance and limits

The mathematical idea worth transferring is dual description: a calculation that is expensive in one representation may be simpler in another. Holographic quantum error-correcting codes are a concrete independent connection between string-theory-inspired bulk/boundary geometry and QEC (Pastawski, Yoshida, Harlow and Preskill, [Holographic quantum error-correcting codes](https://arxiv.org/abs/1503.06237)). That paper constructs toy tensor-network codes, not a practical decoder speed guarantee. R44 tests exact finite-field algebraic dualities and tensor frame factoring independently; it neither assumes physical strings nor claims any physical proof of string theory.

## 1. Rolling rank tensor, exact cancellation and shared-input macro batching

For a fixed field multiplication decomposition (42 rank terms in GF4096), rank terms commute because inputs are unchanged and target changes by XOR. Retain the same parity pivot while it belongs to successive masks; update only the symmetric difference. For each operand a dynamic program minimizes pivot-frame transitions over a fixed order. Deterministic path search plus four recorded output-coordinate transvections yields an exact 42-CCX, 488-CX template (vs 42 CCX and 1,322 CX). The input/output frames restore; with every nonlinear gate disabled the linear frame becomes identity. Verified 144 basis pairs and 4,096 random value/dirty-target triples, including reverse and disabled-frame controls.

Native optimizer cancels identical involutions within a bounded 12-record window only if no intervening write intersects the other gate's read set. SWAP reads and writes its operands; diagonal phase reads both controls; controlled-product helper treated conservatively as read/write. Then group consecutive product records with identical left operand and pairwise disjoint right/target words (and same quantum flag/helper if controlled). Execute a left-only parity update once per group. No nonlinear arithmetic shortcuts.

| Full fixed-mask 887-wire research oracle | R43 | R44 rolling | R44 rolling + cancellation/batching |
|---|---:|---:|---:|
| Expanded CCX | 13,925,642 | 13,925,642 | **13,490,502** |
| Expanded CX | 230,487,406 | 107,072,086 | **87,154,328** |
| Expanded X | 2,246,152 | 2,246,152 | 2,113,504 |
| Expanded SWAP | 1,691,368 | 1,691,368 | 1,691,276 |
| Expanded CZ | 49,140 | 49,140 | 49,140 |
| Expanded primitives | 248,399,708 | 124,984,388 | **104,498,750** |
| Max addressed wire | 886 | 886 | 886 |

57.93% fewer expanded primitives, 62.19% fewer CX, 3.125% fewer CCX compared with R43. Native optimizer removed 1,203,428 forward/scan records (forward is executed twice) and formed 19,328 batched product groups. The same 128 full-size synthetic cases, including all 35 leading gaps, passed **all independently constructed intermediate polynomial checks and zero final phase/restoration errors**, per variant. This is measured native primitive execution count, not a hardware timing claim. Still far above the complete R39 decoder's official 317,271 static T-like gates, with different interface and measurement accounting.

## 2. Local roots vs global residue: an exact dual phase channel

Let the fixed binary error masks be represented by trace-dual field elements beta(x). Set F(x)=beta(x)/x over all nonzero field elements, with exact coefficients recovered via a mixed-radix finite-field DFT (4095=3²·5·7·13). For a monic locator Q with simple roots x_j, P/Q has residue e_j*x_j. Lagrange interpolation gives

  sum_j e_j beta(x_j) = coefficient_(t-1)((P*F) mod Q).

The trace of that coefficient is the desired phase. Multiply P,Q by (x+1)^(35-t), rather than x^(35-t), preserving this top-coefficient identity even when x=1 is an original root. The padded constant Q(0) stays nonzero. Evolve P by reversible multiplication by x mod Q, apply linear phase to the top coefficient for each known F_k, reverse the evolution completely. No root scanning/inverse per field position. Exact scalar/phase arithmetic, no physics assumptions.

Actual matched full-size emitted comparison at fixed degree-120 F (outside the trivial syndrome-character bypass), same 64 adversarial synthetic inputs and selected rolling tensor:

| Metric | Local root scan | Global residue |
|---|---:|---:|
| Width | 887 | 887 |
| Full expanded CCX | 13,925,642 | 13,482,814 |
| Full expanded CX | 107,071,790 | 80,858,778 |
| Full expanded primitives | 124,984,556 | 96,431,961 |
| Independent polynomial checks | 64 | 64 |
| Phase/restoration errors | 0 | 0 |

This matched comparison uses rolling expansion in both arms, without the later native cancellation/batching optimization. The global route is a useful **conditional portfolio**, not a universal advantage. For degree 80/120 the route's unbatched CCX including padding is 302,382/423,342; degree 256 is 834,606, and random/unstructured degree 4094 costs 12,440,718 CCX in this phase route alone. Keep local root scan for arbitrary masks; use the cheaper direct syndrome character if degree <=69. All 1,079 small valid weighted syndromes passed the coherent global phase circuit.

## 3. Frobenius/evaluation reciprocal: preserve negative result

For unit formal U and 2^k>=length, U^(2^k)=1 in the truncated characteristic-two ring. The product (1+2)(1+4)(1+16)... is 2^(2^m)-1. Compose odd-power maps U -> U*U^(2^r), r=1,2,4,..., to get its inverse. Each coefficient depends on earlier old coefficients. Recursively order descending target intervals, partition cross terms into source rectangles disjoint from target, use exact finite-field Lagrange evaluation/interpolation and optionally an invertible output chart. Select direct or evaluation route per rectangle. Controlled scaled normalization restores all scratch and c.

The abstract algorithm matched independent reciprocal recurrence across GF8/GF64/GF4096 and lengths through 70; actual small direct and charted gates agree on active/inactive and reverse controls. The prospective rolling cost for an entire forward transcript reduces CCX 2,721,774 -> 1,910,958 (29.79%) but increases CX 31,583,140 -> 119,056,568, even using output charts. No suffix length met both lower CCX and no total primitive increase. **Do not promote**. The rolling projected cost is an accounting study, not a full emitted dual reciprocal stream. Keep this line for improvement, not as evidence of superiority.

## 4. Verification and disposition

20 focused R41–R44 tests pass. R43 immutable stream hashes validated before reuse. R39 218 pinned source paths, historical R38 197 paths and compressed/decompressed R39 binary verified. R44 optimized native replay on 128 synthetic GF4096 syndromes plus 64 independent full-size structured-mask residue comparisons; zero restoration/phase errors, all intermediate polynomial coordinates verified. These tests are not official distribution acceptance or a dense arbitrary 887-qubit state simulation. Next: reduce repeated suffix inverse cost without regression, and use measurement-aware arithmetic only when exact branch phases and equivalent official interface are demonstrated.
