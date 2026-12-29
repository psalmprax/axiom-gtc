# AXIOM R46 direction 6 — prime-dimensional many-hypercube QEC

**Status:** opt-in research, not a promoted replacement for the established qubit codes. Primary source: Nishi and Goto, [High-Rate Concatenated Quantum Error-Correcting Codes for Qudits](https://arxiv.org/abs/2610.11225), arXiv:2610.11225v1, especially Sec. II and Appendix A. Their reported thresholds compare concatenation levels 2 and 3 under X-only data errors. This work does not reproduce those threshold crossings; it gives an independently implemented level-2 decoder, an exact low-weight analysis, and a narrow transversal-gate noise experiment absent from that comparison.

## 1. Code and exact distance

Take the paper's `[[6,4,2]]_q` base CSS code over prime field GF(q). We use integer matrices reduced modulo q and outer-block-major ordering. Let

```
hz = [1  1  1  1  1  1]
hx = [1 -1  1 -1  1 -1]
Lz = [[1,1,0,0,0,0], [0,1,1,0,0,0], [0,0,0,1,1,0], [0,0,0,0,1,1]]
Lx = [[0,1,-1,0,0,0], [-1,1,0,0,0,0], [0,0,0,0,1,-1], [0,0,0,-1,1,0]]
```

The independently constructed L2 matrices are

- `HZ = [I6 ⊗ hz ; hz ⊗ Lz]` and `HX = [I6 ⊗ hx ; hx ⊗ Lx]`;
- `LZ = Lz ⊗ Lz` and `LX = Lx ⊗ Lx`.

The implementation verifies CSS commutation, rank 10 for each stabilizer matrix, logical/stabilizer commutation and `LZ LX^T = I16`. Thus 36 physical carriers encode 16 logical carriers. Each explicit logical witness has weight four. Exact weight-zero/one/two data-error enumeration compares every equal-syndrome low-weight pair, proving no nontrivial logical of weight ≤3; weight-four witnesses prove equality. Both axes have distance four for all six tested primes (2,3,5,7,11,13).

The Z-axis decoder is related to the X-axis decoder by the signed coordinate transform `diag(hx ⊗ hx)`: the transformed check row spaces and logical quotient are independently checked in GF(q). This supports equal error statistics under symmetric independent X or Z magnitude priors; it is not an assertion that X and Z errors are physically independent on real qudits.

## 2. Exact weight-two ambiguity theorem for the L2 family

For an X error of amplitude a at outer block j and inner position i, the syndrome column is `(a e_j, a v_i)`, where `e_j` is a unit column in GF(q)^6 and the six four-dimensional columns `v_i` of Lz are `(e1, e1+e2, e2, e3, e3+e4, e4)`. The augmented 5×6 matrix with columns `(1,v_i)` has a first-five-column determinant +1 over the integers and one full-support null vector `hx`. Consequently any at most five columns are independent over any prime field. Two representations using at most two inner columns and equal total coefficients must therefore have identical coefficient vectors. This observation gives an exact collision classification.

For two distinct physical sites:

| Relative coordinates | Ambiguous amplitude condition | Number of unordered site pairs | Number of tied distinct logical classes |
|---|---|---:|---:|
| Same outer block, different inner positions | b = −a | 90 | 6 |
| Distinct outer blocks, same inner position | b = −a | 90 | 6 |
| Distinct outer blocks and different inner positions | b = a | 450 | 2 |

All other assignments are unambiguous. For same-outer errors, the sum is visible in the first-six syndrome coordinates unless cancellation occurs, in which case every outer block is possible. For distinct-outer errors, both nonzero amplitudes and block locations are visible in the first six coordinates. If both inner locations coincide and coefficients cancel, every inner position gives the same syndrome. If inner locations differ, swapping them is the only alternate weighted representation and requires equal amplitudes. The augmented-matrix independence excludes any different collision.

These are distinct logical classes, not merely stabilizer degeneracy. A nonzero X stabilizer has support at least six: with zero outer component it is a nonzero inner check of weight six or more, and with nonzero outer component all six physical inner blocks are nonzero since the local logical-X span intersects the inner stabilizer span trivially. The analogous argument applies to Z. Thus two distinct weight-two errors cannot differ by a stabilizer. The same syndrome-column analysis also excludes weight-one versus weight-two logical ambiguity and a nonzero undetected error of weight ≤3 (split a candidate into weight ≤1 and ≤2 parts).

With all nonzero amplitudes equiprobable, every unordered support pair has q−1 ambiguous assignments out of (q−1)^2 assignments. For uniform tie breaking over minimum-distance logical classes, the exact probability of logical block failure conditional on exactly two erroneous carriers is

`[180*(q−1)*(5/6) + 450*(q−1)*(1/2)] / [630*(q−1)^2] = 25/[42*(q−1)]`.

This explains a genuine dimension-dependent effect at fixed physical support weight. It is an exact finite-code result, not a threshold or an overall logical failure law. The analytical certificate independently checks its unit minor, null vector, all normalized amplitude ratios for all 630 support pairs, and full low-weight enumeration at every tested prime. At q=2 the two sign conditions coincide, but support categories remain disjoint. The result is 59.5238% conditional failure in the qubit case and 4.9603% at q=13, a 12-fold reduction at fixed weight two. For weights ≥3 the theorem does not determine failure.

The exact low-weight contribution supplies a rigorous lower bound on full iid X-model failure, `C(36,2) p² (1-p)^34 *25/[42*(q−1)]`, and adding the binomial mass for weight ≥3 supplies a conservative upper bound. These are bounds under the specified decoder tie rule, not arbitrary optimal decoding guarantees.

## 3. Decoder and comparisons

The new L2 decoder stores minimum-distance logical classes for all syndromes generated by errors of weight ≤2. A syndrome hit is exact at this radius. Otherwise it implements the independently transcribed level-2 candidate search from the paper's Appendix A.2: each inner block contributes all nearest locally valid strings, five of six inner rows are selected, the remaining row is fixed by the outer checks, and its nearest physical representative on a q-point gauge line is determined exactly. No search cutoff is used for L2. Distinct output logical labels are deduplicated and ties are uniform. The method outside the radius-two catalogue is a level-wise heuristic, not certified global maximum-likelihood decoding. This experiment's tie deduplication is explicit and may differ from implementation details in the paper.

The bounded catalogue is verified against separately executing the direct LLMD routine for nonzero syndromes, random gauge shifts, both axes, and deliberately injected logical witnesses. The decoder refuses composite q and caps exhaustive execution at prime q ≤13. The catalogue and theorem are not a full fault-tolerance proof for arbitrary operations.

All simulated trials use seed-frozen observations; same physical p comparisons have shared support uniforms across q, while the entropy-matched arms deliberately modify physical p. We report block failure (any incorrect logical symbol), not per-logical-qubit failure. Wilson 95% intervals are pointwise sampling bounds, not a familywise superiority test. `tie_averaged_failure_probability` averages the exact random-tie probabilities conditional on each sampled physical error, and the reported failure counts separately sample those ties using fixed uniform seeds.

Normalized entropy uses `H_q(p) = [- (1-p) log2(1-p) - p log2(p/(q−1))]/log2(q)`. Equal normalized entropy means equal information loss *per unit of available local symbol information*, not equal information loss per carrier. Therefore the benchmark also includes equal absolute binary entropy per carrier. All three are model-level comparisons: none matches real control complexity, carrier dimension, leakage or physical error rates.

## 4. Transversal SUM experiment

For generalized Pauli exponents `(xc,zc,xt,zt)`, modular SUM maps them to `(xc,zc−zt,xt+xc,zt)` modulo q. The implementation independently checks computational-basis action and phase for generators, verifies the full logical and stabilizer generator images for the transversal application, and exhausts all one-site nonzero X/Z recovery cases. Any single post-SUM two-qudit Pauli fault touches at most one carrier per block. The independent single-axis exact catalogue therefore corrects every alternative, even when both axes and both blocks are affected. At q=13 this certifies 36*(13^4−1) = 1,028,160 possible single-location faults by Cartesian factorization of independently verified one-site cases, not by simulating that many full trajectories.

The noisy-gate pilot uses one ideal transversal SUM with independent post-gate two-carrier Pauli faults, uniformly sampled excluding identity. It checks all four residual axes (two blocks × X/Z) with ideal recovery and independent decoder tie choices. It excludes all state preparation, syndrome extraction/readout, idle, recovery, leakage, amplitude damping and coherent control faults. Consequently it is a **transversal-gate stress experiment**, not an end-to-end circuit-level QEC threshold or hardware result.

## 5. Measured independent panel

10,000 independent trajectories per condition, 36 condition rows / 360,000 trajectories in total; q=2,3,5,13 tested stochastically, q=2,3,5,7,11,13 tested algebraically. There are 381,792 exhaustively enumerated data-error patterns of weight ≤2 summed over all tested q and both axes. All 2,520 one-site axis cases in the transversal-SUM certificate pass; the factorized certificate covers 1,667,484 single-location post-SUM fault alternatives summed over the six dimensions.

### Code capacity, same physical error probability (block failures per 10,000)

| q | Exact conditional weight-two error | p=.02 | p=.05 | p=.08 |
|---:|---:|---:|---:|---:|
| 2 | 59.5238% | 1,072 | 4,274 | 6,824 |
| 3 | 29.7619% | 632 | 3,160 | 5,626 |
| 5 | 14.8810% | 383 | 2,219 | 4,508 |
| 7 | 9.9206% | — | — | — |
| 11 | 5.9524% | — | — | — |
| 13 | 4.9603% | 160 | 1,230 | 3,112 |

At p=.02, q13 shows 6.70× lower *observed* block failure than q2 (95% pointwise Wilson intervals [0.01372,0.01865] versus [0.10129,0.11342]). This is a fixed-carrier-probability model result, not a threshold. As p rises, higher-weight events erode the fixed-weight advantage.

### Equal dimension-normalized channel entropy: a negative finding

| q | p matching qubit p=.02 | Block failures/10,000 | p matching qubit p=.05 | Block failures/10,000 |
|---:|---:|---:|---:|---:|
| 2 | .020000 | 1,111 | .050000 | 4,278 |
| 3 | .029964 | 1,371 | .073839 | 5,209 |
| 5 | .040932 | 1,511 | .099227 | 5,960 |
| 13 | .057476 | 1,642 | .135772 | 6,695 |

At equal normalized entropy the larger-dimension candidate performs **worse**, despite its exact conditional two-site benefit. The q13 code experiences more simultaneous carrier errors at these matched entropy points. Our implementation and tested points do not reproduce the paper's stated level-2 entropy-curve collapse; this negative finding is retained. It is not a refutation of their level-3 behavior, which is not tested, or proof that these differences arise only from error-weight effects.

### Equal *absolute* entropy bits per physical carrier

| q | p matching qubit p=.02 | Block failures/10,000 | p matching qubit p=.05 | Block failures/10,000 |
|---:|---:|---:|---:|---:|
| 2 | .020000 | 1,120 | .050000 | 4,233 |
| 3 | .017028 | 515 | .040737 | 2,270 |
| 5 | .014886 | 222 | .034635 | 1,097 |
| 13 | .012468 | 60 | .028202 | 349 |

This is a different noise control: higher-dimensional carriers hold more available information while absolute noise entropy is matched. It is not equivalent to matching physical resources or dimension-normalized entropy.

### One transversal SUM: noisy gates, ideal separate-axis recovery

| q | Gate p=.005 | Gate p=.02 |
|---:|---:|---:|
| 2 | 79 | 957 |
| 3 | 66 | 840 |
| 5 | 43 | 646 |
| 13 | 19 | 400 |

Counts are failures per 10,000 complete two-block gate trials (any nontrivial final logical axis in either block). Graphical, circuit-extraction, and hardware claims do not follow from these restricted tests. The full JSON includes seeds, intervals, tie-averaged probabilities, exact bounded failure intervals, observed weight, timing and fallback counts. The source receipt was generated after the algebraic matrix and decoder implementation; subsequent changes constrain out-of-scope q, add exact entropy endpoint handling and strengthen independent tests. None changes the simulated interior p values or admitted dimensions.

## 6. Information and resource comparison to AXIOM reference

| Code | Physical carriers | Logical carriers | Data-only encoding rate | log2 physical Hilbert dimension | log2 logical Hilbert dimension | Carrier-distance |
|---|---:|---:|---:|---:|---:|---:|
| AXIOM R16 `[[64,12,8]]` binary distance-selected | 64 qubits | 12 qubits | 18.75% | 64 | 12 | 8 |
| L2 MHC q2 | 36 qubits | 16 qubits | 44.44% | 36 | 16 | 4 |
| L2 MHC q3 | 36 qutrits | 16 qutrits | 44.44% | 57.06 | 25.36 | 4 |
| L2 MHC q5 | 36 5-level carriers | 16 5-level carriers | 44.44% | 83.59 | 37.15 | 4 |
| L2 MHC q13 | 36 13-level carriers | 16 13-level carriers | 44.44% | 133.22 | 59.21 | 4 |

The R16 source-pinned code is a different n,k,d design; its observed circuit-noise failures cannot be fairly compared to this code's ideal data-noise block failures. A 13-level carrier is not a qubit; a simple local binary encoding would require four physical qubits per carrier (144 for the 36 data carriers), or 134 qubits as an abstract Hilbert-space dimension lower bound with arbitrary global encoding. Neither includes syndrome ancillas/gates or proves physical emulation cost. Distance-four means one arbitrary carrier error corrected, not distance eight or four arbitrary binary bit errors. No memory, speed, energy, or physical quantum advantage claim is implied by encoding rates.

## 7. Reproduction and admission boundary

```sh
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1
python -m unittest discover -s tests -p test_prime_qudit_qec_r46.py -v
python benchmarks/prime_qudit_qec_r46.py /tmp/r46-prime-qudit.json --shots 10000
```

[Measured receipt](evidence/axiom-r46-prime-qudit-qec/receipt.json), [analytic certificate](evidence/axiom-r46-prime-qudit-qec/analytic-certificate.json), and [test log](evidence/axiom-r46-prime-qudit-qec/tests.txt). No previous QEC source, frozen benchmark or competition submission was altered. Further work needs level-3 crossing reproduction, joint X/Z likelihoods, actual extraction and recovery, leakage and coherent fault models, and equal delivered logical information at matched physical noise/resource cost. This experimental route is valuable as an information-aware dimension research branch; the existing distance-eight binary design remains unchanged.
