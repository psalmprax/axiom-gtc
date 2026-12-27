# R10: exact phase constants and golden-ratio optical controls

This study extends R9's Gaussian-integer/fourth-root monomial symmetry discovery to a larger exact cyclotomic ring. It tests a mathematically concrete role for pi, odd/even phase characters, the golden ratio and Fibonacci powers in ideal passive photonic simulation. It does not assert these constants generate novel physical effects or that they inherently accelerate quantum computing. No external papers were consulted.

## 1. Exact phase roots and algebraic constants

Use the formal primitive twentieth root z = exp(i pi/10). Construct its cyclotomic polynomial by exact integer division (R8 implementation, unchanged). Every amplitude is represented canonically in Z[z]/Phi_20 with eight integer coefficients. Root powers, addition, multiplication and conjugation use exact integer arithmetic: there is no floating approximation of pi and no tolerance-based cancellation.

The experimentally relevant exact identities are

```
z^20 = 1,   z^10 = -1,   (z^5)^2 = -1
phi = 1 + z^4 + z^16
phi^2 = phi + 1
sqrt(5) = 2 phi - 1
(2 phi - 1)^2 = 5
phi^n = F_n phi + F_(n-1), n >= 1
```

The positive real embedding is phi=(1+sqrt(5))/2 since z^4=exp(2 pi i/5). The Fibonacci identity follows inductively from phi²=phi+1 and the Fibonacci recurrence, and was independently checked with exact arithmetic for every n=1..100. This is a known algebraic identity, not a discovery of a new constant or law.

For actual gate use, mix two modes by unnormalized matrix

```
G = [[phi, 1], [1, -phi]].
G† G = (phi + 2) I.
```

This defines a passive unitary after common normalization. A rational comparator uses 2 in place of phi, with squared norm 5. The golden-ratio unitary is therefore mathematically valid and used in the connected benchmark, but its special value is not assumed to produce a speedup.

## 2. Connected optical network and discovery

The mode layout has a five-dimensional index and a binary-coordinate factor of size 2^d, for 10,20,40 total modes. The first layer mixes each group of five by an unnormalized Fourier5 block scaled by sqrt(5), with entries sqrt(5) z^(4 i j) and exact squared column norm 25. Subsequent disjoint two-mode Hadamard layers cover each binary coordinate, then a golden-ratio (or rational) mixer connects one binary coordinate. Each layer has full coverage and one exact scale. The full composed transfer is a single connected bipartite graph in every benchmark case. The common algebraic scale is retained, not numerically approximated.

Discover input candidates by taking bounded closure of cyclic permutations of the *actual* gate lists, not by using mode names or hard-coded group labels. Keep only candidates preserving the full input occupation and independently verify the exact R9 intertwining identity A P = M A. Here M is an output permutation with phases z^e, e=0,...,19. Exact row lookup tests all permitted roots; a bijective match is required.

The R9-style comparison uses the same circuit, same cyclotomic arithmetic, same candidate closure and same lookup algorithm but only the fourth-root exponent set {0,5,10,15}. It is a controlled comparison of phase expressivity, not a claim that the original Gaussian-only R9 engine natively accepts five-mode gates.

For a preserved output occupation q, a nontrivial character sum e[j] q[j] mod 20 implies its coherent amplitude is exactly zero. Fifth-root characters provide odd order-five suppression which the fourth-root restriction cannot certify. A separate two-photon even-parity control uses a binary matching without the golden mixer; order-two phase −1 is discovered, and all 55 output occupations agree with independent permutation enumeration.

The golden mixer commutes with the useful phase character in these layouts because it only mixes within a fixed five-dimensional coordinate. A rational mixer does the same. Therefore the decisive mechanism is preserved order-five translation symmetry, not golden-ratio numerology.

## 3. Exact normalization and reference

The gate scales are exact ring elements. For a common product scale D across layers and N photons, the creation-polynomial coefficient C(q) obeys

```
probability(q) = |C(q)|^2 * product_i q[i]! /
                  (D^N * product_j n[j]!).
```

The golden scale D may be algebraic. Exact full probability conservation can be certified without dividing by it: sum the numerator over q and require equality to D^N times the input-factorial product. For the ten-mode/five-photon exhaustive case, all 2,002 occupations matched filtered and raw exact subset DP, and this normalized mass identity was checked exactly. Every 19th output also matched an independent factorial-time labelled-permutation reference. The latter uses exact root-ring arithmetic but does not use discovered symmetries.

## 4. Frozen measured evidence

Each panel contains 384 fixed random output occupation queries, not physically distributed samples. Same-mode periodic/shuffled/perturbed comparisons use the same query seed. Three runs per arm, clearing the bounded multiplication cache before timing. Transfer is computed once for all arms; conservative setup ratios charge symmetry discovery separately. All 2,688 raw, full-phase-filtered and fourth-root-filtered outputs agree, with 672 independent labelled-permutation checks and 320 exact phase-orbit checks.

| Modes | Circuit/input control | Exact zeros of 384 | Raw query ratio | Ratio incl. discovery | Ratio vs fourth-root incl. discovery |
|---|---|---:|---:|---:|---:|
| 10 | golden periodic | 305 | 3.01× | 2.77× | 2.84× |
| 20 | golden periodic | 311 | 3.59× | 3.01× | 2.30× |
| 20 | rational periodic | 311 | 3.33× | 2.79× | 2.48× |
| 20 | shuffled input | 0 | 0.97× | 0.94× | 0.82× |
| 20 | one gate perturbed | 0 | 1.02× | 0.93× | 0.89× |
| 20 | relabeled periodic | 304 | 3.27× | 2.35× | 2.44× |
| 40 | golden periodic | 311 | 3.39× | 1.77× | 2.76× |

All fourth-root controls certify zero amplitudes through their filter on these odd-order inputs. The relabeled control has the same circuit under an arbitrary permutation, but its fixed query labels are not permuted along with those of the original comparison, hence different counts are expected.

The rational control confirms exactly the same 311 suppressed outputs as the golden mixer. A same-resource negative control replaces one Fourier5 block by the dense real matrix Q=5 I−2 J, with J the all-ones matrix. Since J²=5J, Q†Q=25I, exactly the same squared norm and dimensions as the scaled Fourier block. After this change all four nonidentity input-invariant candidates fail intertwining and the actual sampled zero amplitudes disappear. Shuffling input also removes the candidate symmetry. Both negative controls produce no setup-inclusive speedup. This directly falsifies an explanation based only on mode numbers, gate arity, phi, pi or Fibonacci values.

The gain is limited to exact phase-compatible structure on these circuits, not arbitrary 5-mode hardware, general quantum-state simulation, or universal performance. More expensive ring arithmetic and discovery can offset savings; no physical timing, storage, fault-tolerance, or quantum advantage is claimed.

## Reproduce

```bash
python -m unittest -v
python benchmark.py receipt.json
```

Five tests pass. Standard-library Python only, exact arbitrary precision integers. The receipt includes source hashes, actual exact normalization scales, admitted/rejected candidate counts and measured times. The independent R8 cyclotomic source is retained byte-for-byte; no external source fetch or remote writes.
