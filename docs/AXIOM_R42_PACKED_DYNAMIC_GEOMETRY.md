# R42 — reversible packed polynomial geometry and coherent dynamic control

**Disposition: research construction; R39 remains the official preferred benchmark.** R42 derives a full-parameter 887-wire phase-oracle layout for the modeled GF(4096) 70-word syndrome problem, including dynamic quotient degrees and all correctable weights. The full-size netlist was not materialized, and the static resource estimate is far too expensive. No official KMB candidate, score, hardware result, or competition update is claimed. Classical phase masks here are fixed compilation inputs, not an independently implemented official runtime interface.

## 1. One-bank monic rational transform

Write the Laurent fraction after one step as f=c²/(A+f_next), deg A=d, leading coefficient c nonzero. If f_next=P/Q with Q monic of degree k and deg P<k, the equivalent monic update is P_new=c Q, Q_new=(A/c)Q+P/c. The old 2k stored words plus the 2d quotient words suffice for both new polynomials: the degree-(k+d) leading Q coefficient is implicit. The d-1 original zero words become numerator padding. Normalize P and lower A coefficients, then add convolution into the Q targets in ascending order to preserve each A source until its last use. Rescale Q by c, permute into two contiguous banks. The involutive field operations are individually reversible. At reverse time, deg P_new=k identifies d from the known total degree; no quotient-choice history is retained. Outside the complete valid transcript domain the host API rejects incomplete blocks.

At a nonzero simple root x, error e=P(x)/(x Q'(x)), so the root scan needs no projective Wronskian accumulation. Compute Q(x) and xQ'(x) in coefficient slots through invertible linear frames; invert the derivative; contract the phase mask with a nondegenerate field-product dual matrix rather than materialize the product. Incremental traversal rescales each coefficient by a field-generator power and reuses XOR add stacks; the complete nonzero field cycle restores the bank.

| Restricted full-weight fixed degree-one oracle, layout/count (not full emission) | R41 | R42 original packed | R42 compact packed |
|---|---:|---:|---:|
| Wires | 894 | 882 | 872 |
| Exact counted CCX | 605,255,846 | 3,845,730 | 3,858,330 |
| Scope | restricted d=1 | restricted d=1 | restricted d=1 |

Original packed scan incremental CX count 30,379,932 vs direct 57,526,330 (SWAP count increases); full original packed incremental 125,579,372 CX and 1,715,832 SWAP. This is a gate-count reduction, not measured runtime or hardware advantage. Compact scratch changes the inverse schedule and adds 12,600 CCX across compute/uncompute. The new clean inverse uses output norm equality N(inv(x))=inv(N(x)) to erase its quantum norm; all 4,096 GF4096 basis inputs and exact reverse were checked. Its extra space is 12 output +12 transient rather than the old dirty inverse scaffold; the compact transcript/poly workspace is 24 bits, giving a 864-wire transform. Root phase's older faster inverse still peaks at 872.

## 2. General dynamic degree without external branch information

Let B_r indicate a valid quotient boundary at word 2r. B_0=1 and
B_r = XOR over i<r of B_i AND [words 2i through i+r-2 are zero] AND [word i+r-1 is nonzero].
The XOR is exact: the deterministic prefix chain can have only one predecessor for a boundary. Each predicate uses unchanged earlier words and the preserved leading coefficient. Compute boundary flags, toggle selector, and erase boundary flags before doing arithmetic. Recompute afterward to clear selector. General packed conversion uses a total-degree register and one local-degree register; the latter uncomputes from numerator degree after its block. Dirty conjunction ladders are paired so borrowed input bits restore for arbitrary borrowed values. Prefix workspace is reused when not live.

R42 fast dynamic masks only the inverse scalar during each controlled reciprocal, not the entire arithmetic frame. For controlled product terms, preserve the unconditioned linear frame and control only the rank-one nonlinear gate. Controlled scale uses copy/swap/clear with the active delta, x -> x + s*x*(b+1): identity if s=0, multiplication by b if s=1. Finally, multiply the rational pair by x^(35-t) using only controlled coefficient permutations. Since roots are nonzero, this preserves root residues and permits one full-degree scan for every weight, not 35 separately controlled scans.

Full 840-bit syndrome register layout: 36 prefix flags (overlap inactive local-degree/workspace), 32 arithmetic/phase workspace bits, 6 local-degree bits overlapping prefix flags, 6 total-degree bits, 3 control bits, all within 47 auxiliary addresses. Maximum conjunction controls 427; paired dirty ladders need 425 borrowed bits, while the declared 887-wire layout leaves 459 eligible non-control/non-target wires. No additional branch-history store. The full-size layout is a constructive symbolic address bound, not an emitted or official replayed netlist.

| General dynamic oracle, exact static CCX count of gate family | basic dynamic | fast dynamic |
|---|---:|---:|
| Width | 887 | 887 |
| Transcript selector | 97,928,880 | 92,710,832 |
| Transcript arithmetic | 186,918,480 | 5,443,548 |
| Total degree | 2,853,012 | 2,853,012 |
| Packed selector | 87,066,968 | 87,066,968 |
| Packed arithmetic | 2,704,422,096 | 240,785,088 |
| Padding | 0 | 55,360 |
| Scan | 729,606,438 | 810,810 |
| Total CCX | 3,808,795,874 | 429,725,618 |

This is an 88.72% reduction from basic dynamic, yet vastly more costly than R39. In particular enumerating variable shapes and recomputing selectors consumes most of the count. The official R39 317,271 static T-like gates use different measurement-aware accounting and represent a complete decoder, not the same fixed-mask phase interface. Neither claim superiority nor substitute the R42 count for official metrics.

## 3. Validation

Actual **one coherent circuit per size** (no host-supplied weight or quotient sequence), on all valid weighted GF8 syndromes, both basic and fast dynamic:
- 4 words: 1,079 cases, 25 allocated wires; fast 2,192 CCX.
- 6 words: 13,084 cases, 31 allocated wires; fast 7,218 CCX.
- 8 words: 97,119 cases, 39 allocated wires; fast 19,328 CCX.
- Total 111,282 correctable syndromes per variant; zero signed-phase errors and complete input/scratch restoration. Counts independently match emitted gates. These are exhaustive valid-domain computational basis checks of a signed permutation; they extend linearly to superpositions on that domain.
- 64 independently planted full-size packed recovery tests, 64 additional full-size word-level dynamic schedule checks, 21 forced long-gap rational fixtures of weights through 35 and quotient gap through 35. Exact restoration, recovered location/magnitude and independent packed polynomial checks. Full-size gate execution not performed.
- 14 focused R41/R42 tests pass. R39 218 pinned source paths, historical R38 197 paths and compressed/decompressed R39 binary bytes verified unchanged.

## 4. Exact syndrome-character bypass

For S_k=sum_j e_j*x_j^(k+1), the phase of a mask corresponding under the trace-dual pairing to a polynomial F(x)=sum_k u_k*x^(k+1) is exactly Tr(sum_k u_k*S_k). Interpolate 70 anchors, verify the residual at all 4,095 positions, retain the cheaper exact decomposition. For a structured mask, 4,092 nonzero terms become zero residual: 413 Z gates, zero CCX, 840 syndrome wires. Structured plus 16 or 100 sparse perturbations retain just 16 or 100 residual root evaluations. Sparse mask control retained; random mask 4,093 ->4,022 residual positions (1.73% reduction), no universal bypass. 60 planted full-field phase checks plus exhaustive small mask phase checks. This is a conditional compiler transform for known masks, not a way to bypass arbitrary runtime masks or the official decoder.

## 5. Next admission obstacle

The 887 address bound removes the previous *layout-only* 889 limit for this modeled phase-oracle architecture. Practical admission remains open: replace all-shape enumeration with control-indexed register routing and shared polynomial convolution; reduce selector replay; investigate measurement-aware arithmetic with independent branch-phase checks. Then emit a genuine full-size compatible candidate, measure official costs, validate on the official distribution and compare against R39 before promotion. Preserve the existing binary and all negative results.

Reproduce with benchmark_r42_packed_bank.py, benchmark_r42_dynamic_bank.py, benchmark_r42_adversarial.py, benchmark_r42_syndrome_character.py and the focused R41/R42 tests.
