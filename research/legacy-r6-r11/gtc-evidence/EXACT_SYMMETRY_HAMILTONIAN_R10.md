# R10 conserved parity, modular phase powers and Hamiltonian exponential

This increment preserves the R9 protected-state and CRT benchmarks.
The experiments use exact algebraic structure (odd/even parities,
eighth roots of unity and commuting exponentials), not numerical
coincidences associated with mathematical constants. It does not claim
novel properties of e or pi, a proof of RH, or arbitrary physical
quantum acceleration.

## Conserved Pauli subgroup in arbitrary supported circuits

The initial computational zero state has the commuting Z_i stabilizers.
Every Clifford gate conjugates this subgroup exactly, including its
Pauli signs. At a T/TDG gate, the subgroup intersection with the
constraint X_q=0 is retained. Crucially, if two generator rows contain
X_q, their product can satisfy the constraint even though both
individual rows fail it. A binary kernel operation preserves these
products rather than merely dropping generators. CCZ imposes the
three corresponding X support restrictions; CCX uses its exact
Hadamard-CCZ-Hadamard identity. These constraints are conservative:
there may be additional state-specific symmetries not discovered by
this procedure.

Eliminating the X masks in the surviving subgroup discovers all
diagonal parity constraints within that subgroup. For a Z^m
stabilizer with sign (-1)^b, a computational basis amplitude at y is
exactly zero when m·y != b modulo two. A requested Hermitian Pauli
anticommuting with any known stabilizer has exact expectation zero.
For an observed marginal, combine diagonal rows to cancel all
unobserved coordinates before testing the requested parity. This
is a proof-based bypass, not a threshold or numerical approximation.

The exact separator/parity-quotient backends execute admitted queries.
The graph is compiled lazily; an entirely forbidden query batch can
return exact zeros without constructing a potentially difficult
nonzero-amplitude representation. This is query-specific success,
not a claim that the entire state has been simulated. The source
certificate contains original and folded circuits, conserved Pauli
generators and diagonal parity constraints, canonical SHA256.

Before tracking the subgroup, consecutive commuting diagonal gate
blocks are folded using exact phase exponents modulo eight:
T=P(pi/4), S=P(pi/2), Z=P(pi), with inverse powers and P8/RZ8
(projective phase P(k*pi/4)). Repeated CZ/CCZ signs cancel in
pairs. Even phase powers become Clifford operations, odd powers
retain a T-like phase. This preserves absolute amplitudes under
the declared P8 phase convention and avoids conservatively losing
a symmetry at rotations which cancel within the block.

### Matched actual engine benchmarks

Same exact separator/parity-quotient backend, 19 basis queries
(two intended support labels plus 17 additional labels) and three
Pauli observables, same caps. One local timing sample per arm,
including gate construction, symmetry discovery, and all queries.
All exact coefficients match.

| circuit | n | parity rank | bypassed basis / Pauli | baseline s | symmetry s | total speedup |
|---|---:|---:|---:|---:|---:|---:|
| saved GHZ + relative phase | 64 | 63 | 17 / 2 | 0.0401 | 0.0231 | 1.74x |
| saved GHZ + relative phase | 128 | 127 | 17 / 2 | 0.1523 | 0.0776 | 1.96x |
| saved phase Bell pairs | 64 | 32 | 17 / 2 | 0.0541 | 0.0236 | 2.29x |
| saved phase Bell pairs | 128 | 64 | 17 / 2 | 0.1315 | 0.0928 | 1.42x |
| saved R6 overlap ring | 8 | 0 | 0 / 0 | 0.0786 | 0.1038 | 0.76x |
| saved R6 overlap ring | 128 | 0 | 0 / 0 | 2.6950 | 2.8044 | 0.96x |
| overlapping even-parity blocks | 32 | 4 | 17 / 2 | 0.6826 | 0.1589 | 4.30x |
| overlapping even-parity blocks | 64 | 8 | 17 / 2 | 1.9778 | 0.4582 | 4.32x |

The R6 ring has no detected subgroup and overhead worsens execution;
retain incumbent route. The new overlap fixtures use genuine
overlapping XX phase rotations compiled to H/CX/T/CX/H gates.
They conserve parity per eight-wire block. Sixty fresh mixed 4q
circuits passed all 960 absolute amplitudes, 240 Hermitian Pauli
expectations and 240 selected marginals against the exact engine.
Tests additionally verify parity products retained through T,
exact phase folding, and forbidden queries with the backend not built.

## e exponential and odd/even Hamiltonian sectors

A Hermitian Pauli sum H=Σ c_j P(x_j,z_j) acts on a computational word
by XOR with x_j, up to its exact Pauli phase. The binary span S of
all X masks is therefore an invariant affine basis sector b+S
for an input basis word b. Its orthogonal nullspace yields conserved
Z parities. Discover the basis by Gaussian elimination and build the
Hamiltonian only in this exact sector. Numerical Hermitian
eigendecomposition computes e^{-itH} and imaginary-time e^{-βH};
no precision claim beyond complex128 is made. Integer powers H^k
can use repeated sector-local sparse action. A chiral parity mask
q additionally satisfies q·x_j=1 for every nonzero term;
when such a mask exists, H anticommutes with Z^q, so odd/even
powers switch/preserve the q parity. A diagonal term or inconsistent
odd cycle can obstruct this relation; the implementation checks
the equations rather than assuming it.

For actual XY-chain Hamiltonians, the global parity sector halves
the dimension. Disjoint XY pair clusters give more independent
sectors. Transverse Ising with independent X flips has full rank,
no reduction. Matched numerical dense eigensolver versus sector
matrix construction/evolution timings (one local run):

| Hamiltonian | n | dense dim | sector dim | cold exponential speedup |
|---|---:|---:|---:|---:|
| XY chain | 8 | 256 | 128 | 4.04x |
| XY chain | 10 | 1024 | 512 | 8.53x |
| XY disjoint pairs | 8 | 256 | 16 | 5.22x |
| XY disjoint pairs | 10 | 1024 | 32 | 885.61x |
| transverse Ising | 8 | 256 | 256 | no structural reduction |

The disjoint-pair ratio is specific to the strongly separable
fixture and single-run eigensolver comparison, not a general sparse
solver advantage. Dense/native BLAS for H^6 is faster than the Python
sector action on most small/chain fixtures. The measured unitary
evolution error is at most 1.25e-15, imaginary evolution 1.89e-15,
and H^6 max absolute error 4.37e-11. No matrix-vector superiority
is inferred when the incumbent wins.

## Actual 64-data CSS stabilizer Hamiltonian

The R6 rank-exchange code's 20 independent X checks and 32 commuting
Z checks give a concrete physical Hamiltonian H=-Σ S_i
on computational basis input |0^64>. This is not a prepared logical
codeword. The X generators span 20 independent directions; Z terms
are constant on this affine sector. For independent pure-X factors
and commuting diagonal terms, exponential factorization follows
from the actual commuting generators:

    e^{-itH}|b> = e^{-it E_Z(b)} Π_j [cos(t c_j) I - i sin(t c_j) X^{x_j}] |b>

Imaginary time replaces trigonometric functions with cosh/sinh
and the real exponential. No other arbitrary Hamiltonian is admitted
to this route. The exact support can contain 2^20=1,048,576 basis
words but is represented by 20 independent two-coefficient
factors (evaluated on demand), rather than a full 2^64 vector.

On the actual full 52-term code Hamiltonian at t=pi/4, 256 selected
amplitudes compute in 8.68ms in the receipt, with uniform magnitude
2^-10 verified to 7.59e-19 max error. The β=0.1 imaginary-time
formula is independently checked to 3.47e-18 max error.

For integer coefficients, the exact H^k selected amplitude is the
multinomial sum in which the number of occurrences of each X
direction has parity equal to the requested affine coordinate.
An integer binomial convolution computes this without expanding
2^20 states. If diagonal energy is zero, odd/even parity can
immediately rule out impossible powers. On the actual CSS64
Hamiltonian, 256 H^32 selected amplitudes independently match
an integer hypercube weight recurrence, 0.246s. Exact integer
results are returned as decimal strings in the CLI.
This is meaningful structure-specific arithmetic, not simulation
of arbitrary 64-qubit dynamics.

## Reproduce

```sh
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python scripts/benchmark_symmetry_r10.py
PYTHONPATH=src python -m unittest discover -s tests -p test_symmetry_r10.py -v
PYTHONPATH=src python -m axiom_gtc.parity_hamiltonian_cli examples/exact_frame/rank-exchange-css64-hamiltonian.json
```

All prior R9 results remain unchanged. The new exact symmetry circuit
CLI accepts the existing gate/query forms plus P8 powers. The sector
Hamiltonian CLI supports general bounded sectors, admitted commuting
pure-X/diagonal product models and the actual optional rank-exchange
CSS64 Hamiltonian. This is a practical research improvement with
explicit representation caps and retained negative controls.
