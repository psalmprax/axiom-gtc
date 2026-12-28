# R35: proof-guided geometry, finite higher levels, and infinite-support Gaussian states

Experimental extension of R34 independent-review PR, preserving R33's original metrics, checkpoints and production routing. This is a structure-based selection policy, not trained benchmark selection. No claim of physical quantum acceleration, arbitrary state compression, or universal LLM superiority.

## 1. Representation, exact structural certificates, and limits

A permutation-symmetric group of `n` identical `d`-level sites has `D = binom(n+d-1,d-1)` normalized occupation states. An identical local unitary on every site of the group preserves this subspace. Occupation-dependent phases also preserve it. A gate on a proper subset requires exact partition refinement. For occupations `a=b+c`, the normalized split coefficient is

    sqrt(M(b) M(c) / M(a)),
    M(a)=n! / product_j a_j!.

Its squared coefficient is equivalently `product_j binom(a_j,b_j)/binom(n,n_L)`. The multivariate Vandermonde identity proves that these coefficients sum to one per parent occupation. A split certificate binds the exact integer numerators and geometry to a digest, and a distinct factorial-ratio verifier checks the digest and identity. Gate matrices and complex amplitudes remain double precision; proof of structural equivalence is not a proof of machine-rounding-free computation.

Two implementations of the collective action:

- normalized symmetric-power recurrence, evaluating the admitted representation of the local unitary;
- sparse second-quantized logarithm, with local Schur reconstruction validated numerically and creation/annihilation coefficients, exponential applied to the state without materializing dense symmetric-power matrices.

The typed router selects the finite route using conservative matrix storage estimates and exact site groups, no metric fitting or answers. It separately admits rational symplectic Gaussian maps. It refuses incompatible instructions, invalid input, nonunitary/nonsymplectic maps and declared resource excess rather than assuming equivalence or truncating.

## 2. Finite-state benchmarks

Predeclared [protocol](../benchmarks/proof_geometry_r35_protocol.md). 24 fresh small circuits (288 steps) agree with a separate dense reference to max 4.78e-16; a second generator panel contains 36 circuits (432 steps, 12 additional cases), max error 7.14e-14. Exact split certificates and tamper controls checked. In the first structured panel, dynamic refinement reduced cumulative state entries 58.5% for 64 qubits and 68.9% for 18 qutrits relative to static final partition; peak state entries were equal. Sparse generator versus dense recurrence peak matrix entries were 193 vs 4,225 for 64 qubits and 1,216 vs 36,100 for 18 qutrits (counts, not equivalent RAM bytes). On the second panel the dynamic generator was ~1.0–1.4x against the best completed static/recurrence baseline; per-case timings vary. No general simulator speedup claimed.

| Structured program | Initial state entries | Peak after two singleton splits | Max difference vs static sparse generator |
|---|---:|---:|---:|
| 64 qubits | 65 | 252 | 2.36e-16 (first recurrence study) |
| 128 qubits | 129 | 508 | 3.80e-13 |
| 32 qutrits | 561 | 4,464 | 2.26e-14 |
| 16 four-level qudits | 969 | 10,880 | 2.10e-15 |
| 64 qutrits | 2,145 | 18,144 | 2.43e-14 |

The wide qutrit 64-site case took 1.20 vs 3.03 s in one matched run versus static sparse generator; the 128-qubit case took 0.52 vs 0.35 s and **lost**. These are one-run exploratory timings, not throughput guarantees. Dense general-state simulation is not attempted at those dimensions; the compared sparse baseline exploits the same mathematical symmetry. No-symmetry adversarial fixture reaches full 256 amplitudes on eight qubits. Coherent Fourier/inverse experiments preserve relative phases (return probability approximately 1 versus dephased `1/d^5`), but both are classical simulations.

Receipts: [initial](../benchmarks/proof_geometry_r35_receipt.json), [generator](../benchmarks/proof_geometry_r35_generator_receipt.json), [wide stress](../benchmarks/proof_geometry_r35_wide_stress.json), [auto router](../benchmarks/proof_geometry_r35_auto_router.json).

## 3. Continuous-variable proof

Pure rational Gaussian means and covariances preserve the exact identity `V Ω V = Ω/4` under rational local symplectic operations. 16 fresh 12-operation circuits (192 maps) agree exactly with independently accumulated global rational symplectic transformations, including purity. Three invalid maps are refused. Restricted infinite support, not arbitrary Gaussian/non-Gaussian superposition; global phases are not tracked.

| Squeeze factor | Exact mean photon number | Sufficient even-photon cutoff for tail bound <1e-8 |
|---|---:|---:|
| 2 | 9/16 | 36 |
| 10 | 9801/400 | 1,000 |
| 30 | 808201/3600 | 9,508 |

Each one-mode Gaussian chart uses two mean and four covariance scalar entries (rational integers have variable bit size). Squeezed vacuum has unbounded even-photon support; its tail bound is obtained exactly using geometric domination of the binomial probability coefficients, not a measured minimum cutoff. The result gives an alternative structural representation of infinite Fock support, not infinite usable computing capacity. [Receipt](../benchmarks/proof_geometry_r35_continuum.json).

## 4. Existing R33 actual-model test and redesigned feature pilot

Both frozen adaptive quantum checkpoints were reopened. On the first 24 validation positions of both, every site-specific preparation matrix was distinct: the eight-site occupation representation reaches full 256 amplitudes. All 1,104 chosen Pauli readouts agreed within 7.78e-16, but the incumbent polynomial route was much faster and full held-out scores replayed exactly. This is a concrete obstruction to applying exchangeability compression blindly to R33. [R33 audit](../benchmarks/proof_geometry_r35_r33_audit.json).

A separate trainable 23-channel interference residual uses two phase encodings and collective Fourier/inverse transforms, with analytic VJP across 16 shared angles. At matched 15-dimensional state count, 14 qubits versus 4 qutrits have different physical Hilbert dimension. Identical R6 warm start, 300 updates, same sample order and parameter budget. Historical Alice split (not blind):

| Arm | Seed 0 test PPL | Seed 1 |
|---|---:|---:|
| Qubit geometry | 6.13529 | 6.07614 |
| Qutrit geometry | 6.13269 | 6.07351 |
| R33 quantum | 6.12902 | 6.07066 |
| R33 classical trig | **6.12411** | **6.06566** |
| GELU | 6.13659 | 6.07630 |

Qutrit modestly improved over the matched qubit, not over R33 classical or quantum.

## 5. Fresh larger-dimensional corpus and arithmetic transfer

New [Frankenstein source](https://www.gutenberg.org/ebooks/84), exact raw hash and normalized 350,000-character prefix recorded in protocol/receipts, each 400 matched updates, 52,499 test targets. Fixed 23 features, expanded chart size 33–36 but identical trainable parameter counts:

| Arm | Seed 0 test PPL | Seed 1 |
|---|---:|---:|
| 14 qubits, 15-state chart | 6.85405 | 6.90843 |
| 4 qutrits, 15-state chart | 6.85594 | 6.90910 |
| 32 qubits, 33-state chart | 6.85865 | 6.91354 |
| 7 qutrits, 36-state chart | 6.85854 | 6.91282 |
| 4 ququarts, 35-state chart | 6.85806 | 6.91345 |
| R33 quantum | 6.84684 | 6.90244 |
| R33 classical trig | **6.83432** | **6.89363** |
| GELU | 6.85930 | 6.91293 |
| Full previous-three count | 4.75791 | 4.75791 |
| Count restricted to same unique new train blocks | 5.06244 | 5.05790 |

Larger dimensions did not improve prediction under this protocol. The strongest neural comparator remained R33 classical trig. The simple train-only count baseline wins strongly; this is character prediction, not general language intelligence.

Fresh modular arithmetic with non-overlapping tuple splits, 2,010 training examples, 425 validation, 480 same-modulus test, 2,392 unseen-modulus examples, 600 answer-only updates: all five learned models performed poorly (3.33–4.17% seen, 4.31–5.06% unseen). The explicit exact symbolic solver returned 100% by mathematical definition and independently parsed the encoded prompt. This is an algorithmic control, not a claim that neural or quantum learning discovered modular arithmetic. A proof-guided system should route such problems to the exact operator rather than attempt to learn this identity.

All 36 saved trained checkpoints independently reopened, exact SHA256 verified, validation/test/transfer NLL and accuracy replayed. No new production model promotion. See machine receipts and weights in `benchmarks/proof_geometry_r35_{model,arithmetic,wider}/`.

## 6. Validation and reproduction

Python/NumPy/SciPy CPU, explicitly scoped. Final focused suite (new geometry/router, R33 coherent features and memory): 11 passed, 2 optional Qiskit skips. Full repository and hosted CI not asserted. Reproduce from pinned public-domain source using the benchmark scripts, no data-dependent tuning of the geometry router; compare stored receipts. All results, including inferior candidates and exact model binaries, are retained. The next candidate needs multi-structure invariants across nonexchangeable gates or different input/observable encoding, not simply more dimensions.
