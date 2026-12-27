# R8: prime factors, exact Fourier amplitudes and occupation symmetries

This prototype derives a concrete relation from elementary modular arithmetic, root-of-unity algebra and bosonic occupation conservation. It was devised without a paper search. It is an ideal passive Fourier interferometer study, not a claim about prime numbers controlling arbitrary quantum behavior, a physical discovery, or the Riemann hypothesis.

## 1. Multidimensional Fourier geometry

For N=ab with coprime a,b, the Chinese remainder map identifies a mode j with (j mod a,j mod b). Write u=b^{-1} mod a and v=a^{-1} mod b. Direct multiplication in the CRT basis yields

```
jk mod N = (b*u*j_a*k_a + a*v*j_b*k_b) mod N
exp(2πi jk/N) = exp(2πi u*j_a*k_a/a) * exp(2πi v*j_b*k_b/b)
```

Consequently the normalized single-photon N-mode Fourier transfer is a tensor product of a- and b-mode Fourier matrices after the exact coordinate permutation (and invertible frequency relabeling). Direct dense single-photon application has N² scalar terms versus N(a+b) for two separable dense transforms. This is operation-count algebra, not a measured multi-photon speedup. The CRT identity was exhaustively verified for every pair of modes in N=6,15,35,36, totaling 2,782 exact modular phase checks. Non-coprime factors fail this specific CRT decomposition and are rejected.

This is a factorization of the transfer matrix, **not** a factorization of arbitrary bosonic permanents; indistinguishable photons may couple the factor dimensions in their occupations.

## 2. Photon suppression from the index subgroup

If input occupation n[j] is invariant under translation by t, let t be its minimal positive period; t divides N and the translation subgroup order is d=N/t. For the unnormalized permanent P of the repeated input/output Fourier submatrix, translating each input label by t permutes the input multiset. The same translation multiplies every permanent term by exp(2πi t sum_k k q[k]/N). Hence

```
P = exp(2πi * sum_k k q[k] / d) * P
P != 0 implies sum_k k q[k] = 0 mod d.
```

When d decomposes into coprime prime powers, the congruence is equivalent to independent constraints in each prime-power coordinate. This gives an exact, constant-model prefilter: if any residue constraint fails, the amplitude is zero, with no numerical threshold. For example, a 12-mode input occupying every second mode has subgroup order 6=2×3; both residues are separately required. A test exhaustively checks their equivalence on all 12,376 six-photon occupation outputs.

For composite N, proper nontrivial translation orbits can support fewer than N photons. For prime N, any nonzero translation generates the entire index group, so only uniform input occupations have nontrivial invariance. This is a geometric group-action relation, not evidence that primes alone produce speedup or that composite-index systems always outperform prime ones. The matched shuffled control removes the symmetry without changing modes, photon count or occupancy histogram.

## 3. Exact amplitudes

Represent the unnormalized permanent numerator as a polynomial of integer root-of-unity coefficients. The cyclotomic polynomial Phi_N is constructed by successive exact monic division of x^N−1 by Phi_d for all proper divisors d. Subset DP accumulates exponent counts modulo N, then reduces canonically modulo Phi_N. An independent reference enumerates all permutations of labelled input photons into output slots, and reduces its accumulated exponent polynomial separately. Input/output factorials and normalization give

```
amplitude(q) = P(q) / sqrt(N^k * product_j n[j]! * product_i q[i]!)
```

The square modulus is evaluated by exact cyclotomic conjugation and rational arithmetic in the small exhaustive checks. The sum of output probabilities is exactly one, encoded as the constant polynomial 1.

## 4. Frozen evidence

| Modes / photons | Input | All output occupations | Guaranteed zeros | Actual zero amplitudes |
|---|---|---:|---:|---:|
| 6 / 3 | period 2 | 56 | 36 | 36 |
| 10 / 2 | period 5 | 55 | 25 | 25 |
| 15 / 3 | period 5 | 680 | 450 | 450 |
| 6 / 3 | asymmetric shuffled | 56 | 0 | 12 |
| 7 / 3 | prime, asymmetric | 84 | 0 | 0 |

All 931 occupations agree between raw subset DP, filtered DP and independent labelled permutation enumeration; all five full probability sums equal exactly one. The asymmetric six-mode case includes 12 accidental/other interference zeros not certified by the translation filter, demonstrating that this necessary condition is not a universal zero-amplitude classifier.

The fixed larger benchmark queries 384 output occupations chosen by uniform random photon placements (not a sample from the physical distribution), using identical seeds for each matched same-N comparison. Three timed runs per arm, measuring median; raw DP and filtered DP agree for every query and 64 independently enumerated permutation references per case. The filter only changes whether exact computation is skipped.

| Modes / photons | Input | Proven zeros of 384 | Measured speed ratio |
|---|---|---:|---:|
| 30 / 5 | orbit order 5 | 319 | 5.56× |
| 30 / 5 | shuffled, order 1 | 0 | 0.96× |
| 35 / 7 | orbit order 7 | 335 | 5.56× |
| 35 / 7 | shuffled, order 1 | 0 | 1.00× |
| 37 / 7 | prime, order 1 | 0 | 1.00× |

The matched composite controls falsify the idea that prime factorization alone causes acceleration: the advantage requires preserved translation symmetry. All filtered zeros were confirmed by exact arithmetic; no broad quantum advantage, arbitrary Fourier permanent speedup, or novel scientific law is established. Timing is local and can vary; the first run gave 4.64× and 7.49× for the two periodic cases, while the frozen rerun gave the table above. No memory, hardware throughput or sampling advantage is claimed.

## Reproduce

```bash
python -m unittest -v
python benchmark.py > receipt.json
```

Standard-library Python only; seven tests. Subset DP deliberately caps at 16 photons, independent permutation reference at eight. Higher photon counts can remain exponential even in separable Fourier geometry, and the filter cannot reject all interference zeros.
