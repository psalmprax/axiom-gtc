# Prime-power coordinates for exact modular Fourier phases

## Derivation

Let N = product of pairwise-coprime prime powers m_i. Set M_i=N/m_i,
r_i=M_i^{-1} mod m_i, e_i=M_i r_i mod N. The e_i are orthogonal
idempotents modulo N: e_i^2=e_i and e_i e_j=0 for i != j.
An index x corresponds bijectively to (a_i=x mod m_i), with
x=sum_i e_i a_i mod N. Thus

    xy mod N = sum_i M_i*r_i*(x mod m_i)*(y mod m_i) mod N

and similarly k*x^2 mod N = sum_i M_i*r_i*k*a_i^2 mod N.
The exact exponent identity establishes Fourier interference and
quadratic modular phase equivalence, not merely numerical equality.

Consequently the unitary cyclic DFT_N becomes a permutation of the
tensor product of smaller DFT_{m_i}, with the output local frequency
r_i*(y mod m_i) mod m_i. The inverse uses the opposite sign. This is
the established CRT/Good-Thomas factorization; the implementation is a
new project experiment, not a mathematical priority claim.

For an arbitrary full vector, all N coefficients remain necessary.
The separable matrix representation stores sum(m_i^2) coefficients
instead of N^2 and the dense axis contractions use N*sum(m_i) complex
terms rather than N^2. The actual index permutation is an additional
N-entry array. The optimized native FFT is a stronger computational
baseline and does not allocate the dense matrix.

For explicitly supplied, normalized product states in CRT coordinates,
the transform preserves product structure exactly by the identity.
Only sum(m_i) complex coefficients are stored; selected amplitudes
are products of local amplitudes. General inputs are **not** assumed
to be products. This restricted representation is useful for modular
quantum-state/compiler research in composite cyclic domains, without
claiming a new physical QFT gate count. A qubit register has dimension
2^n, a single prime power, and this cross-coprime decomposition gives
no extra axes unless a nontrivial composite-dimensional subspace is
encoded. Encoding, permutation implementation and physical resource
costs are not included.

## Results

The receipt contains eight deterministic matched transforms, exact
bilinear exponent audits (all pairs for small N, 10,000 random pairs
for others), exhaustive modular quadratic phase checks, full forward
and inverse numerical results, and prime/prime-power controls.

N=1155 = 3*5*7*11: 1,334,025 dense coefficients vs 204 local
coefficients (matrix storage 21,344,400 bytes vs 3,264 bytes, not
including the permutation/state). Warmed dense local contraction was
faster than the dense full matrix on this case; N=315 timings were
mixed across runs. Small N=105 was slower due Python/tensor overhead. Prime
127,509,1153 and prime power 256 give no factor storage reduction.
Every native optimized NumPy FFT was faster than the Python CRT
full-vector route. No generalized speed superiority is established.

Explicit product input:
- dimension 105: 15 coefficients;
- dimension 1155: 26;
- dimension 30030: 41, versus 30030 dense; random product full FFT
  independently verified at selected outputs;
- dimension 9,699,690 = product of primes 2 through 19: 77
  coefficients, 125,970-fold representation reduction versus dense.
  Transform 256 selected queries without materializing the full state:
  measured time and error in receipt. Random product checked against
  independent scalar local DFT sums, and uniform output from a product
  computational basis independently checked by closed form. The large
  arbitrary random full vector was not simulated or verified.

Negative control: a prime-marked phase gate f(x)=-1 if x is prime,
+1 otherwise, cannot generally be factorized by these prime axes.
For N=105 the CRT-coordinate matrix contains the exact 2x2 minor at
physical indices (0,66,70,31) with signs (+,+,+,-). The two products
are -1 and +1, contradicting rank-one separability. The same negative
control holds on the other composite fixtures. Transforming the
full prime-marked input still matches the ordinary FFT, but the
prime oracle itself is not magically compressed. There is no
Riemann hypothesis, prime discovery or quantum supremacy result.

## Reproduce

    OPENBLAS_NUM_THREADS=1 python benchmark.py
    OPENBLAS_NUM_THREADS=1 python -m unittest -v

Uses NumPy only. See receipt.json and tests.log for measured output.
