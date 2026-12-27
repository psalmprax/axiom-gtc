# R13: Signed Walsh orbit compiler and bounded-width interference trellis

**Status:** implementation and local tests, not published to GitHub. Copy `overlay/src/axiom_gtc/` onto the verified R12 AXIOM-GTC source or use the replay below. This is a new exact admission route for commuting Pauli Hamiltonians with a single computational-basis initial state. It is not a quantum advantage claim, a complete quantum computer, a new QEC code, a universal arbitrary-state simulator, or an approximation for noncommuting Hamiltonians.

## Fundamental problem addressed

R12 reduces interference among dependent commuting components by enumerating the kernel of their combined X-mask map. Large connected instances can have both rank and nullity high, so neither the dense reachable sector nor the nullspace enumeration is practical. For example, 256 independent field operators plus 255 adjacent dependent operators yield rank 256 and nullity 255. No split into independent X-space clusters exists. There are exactly `2^255` term-selection histories reaching each target before cancellations; R12 correctly refuses this workload at its resource cap.

## Exact algebra

Let each Hermitian Pauli be `P = i^popcount(x&z) X^x Z^z`; all admitted terms must commute. Pick linearly independent X masks from original Pauli terms, `B_i`, and let `B(c) = product_i B_i^c_i`. The orbit basis vectors are `|c> = B(c)|b>`, where `b` is the input computational bitstring. Their physical bitstrings are all distinct. For every original term `P_j`, solve the binary X equation `x_j = XOR_i c_{j,i} x(B_i)`. Then `P_j B(c_j)` has zero X mask and acts as a signed diagonal Pauli on the input. Its eigenvalue `rho_j` must be exactly +1 or -1. Because the Pauli terms commute, this eigenvalue is constant throughout the orbit, not an approximation depending on target. Thus, in orbit coordinates,

```
H |c> = sum_j w_j rho_j |c XOR c_j>.
```

This is an exact weighted XOR convolution on `GF(2)^r`. Every character diagonalizes it. For target `u` and orbit label `c`, with exact physical Pauli phase `eta(c)` from `B(c)|b> = eta(c)|u>`,

```
<u| exp(-it H) |b>
  = eta(c) / 2^r * sum_s (-1)^popcount(c&s)
                     * product_j exp(-it w_j rho_j (-1)^popcount(c_j&s)).
```

Do **not** enumerate all `2^r` characters. Every term is a factor whose scope is the support of `c_j`. Select among original-order/sparse-X/sparse-Pauli charts and forward/reverse/min-fill/min-degree elimination orders using deterministic factor-table work. Contract each dual variable once with its target character; normalize by 1/2 per real/imaginary exponential contraction. Bounded maximum live variables `w` yields table size `2^w` in lieu of rank/nullity enumeration. On one connected chain with 256 variables, only two variables are live at any elimination. On the 8×8 lattice the selected plan has width 11 and 32,156 estimated table-cell operations per query. The heuristic is not guaranteed optimal treewidth.

Exact powers `H^k` replace scalar factors by derivative arrays `[1,a,a^2,...,a^k]`, multiplying with exact binomial convolution. All contractions use arbitrary-precision Python integer arithmetic, normalize only after summing and check divisibility by `2^r`, then restore `eta(c)` as a Gaussian integer pair. Imaginary time substitutes a real exponent, with a conservative overflow cap. Exponentials use complex128 (algebra exact, numerical value floating point), and tiny amplitudes may lose relative precision due to cancellation. Report absolute errors and relative errors only where independent references exceed `1e-8`.

`walsh_certificate.py` independently checks each serialized admitted operator, sign, coordinate expansion, full rank, scope aggregation, elimination order, maximum width and work using integer Pauli multiplication rather than executor routines. The new route verifies its own certificate before admission. Six distinct corruption controls are rejected.

## Results

`selected-timing.json`: matched full R12/R13 compiler, route, verification and 256 numerical queries for the same hidden-Clifford connected 10-wire problem, three interleaved repetitions on a shared CPU host. R12 median 3.722682 s; R13 median 0.013866 s = **268.48×**. Slowest measured R13 vs fastest measured R12 = **117.43×**. This headline includes routing and certificate checking. `receipt.json` records direct-engine cold and warm runs, which are not the same end-to-end comparison. Shared host timing variance is visible in the receipts.

`receipt.json` contains six connected hidden-Clifford chains (10,16,32,64,128,256 wires), each 256 queries selected near a known high-amplitude target. Independent reference is a primal edge-selection transfer recurrence, not a second Walsh implementation. At 256 wires, hidden CZ/S/CNOT dressing with nonzero initial input and signed nonuniform integer weights leaves a 2-variable dual contraction. R12 refuses 16–256 at `nullity cap`. Largest absolute error on 256 wires ≈2.45e-15, largest expected amplitude ≈0.842; all references are >1e-8 and relative errors <1e-12 on every chain. The specialized primal recurrence remains a useful independent baseline; no claim that general Walsh contraction beats every specialized transfer solver.

Actual frozen 64-data/12-logical CSS64 source operators: augment the 20 actual X stabilizers with 19 adjacent pair products, preserve 32 actual Z stabilizers. This is a **new synthetic Hamiltonian built on the existing frozen code**, not a change to that code or a new reliability result. It has 71 terms, rank20, nullity19 and width2. R12 rejects it; R13 admits. 150 target amplitudes (149 meaningful and one certified unreachable), independent primal transfer error ≤4.01e-16, 24 independent exact H/H²/H³ probes. Legacy actual two-block perturbation remains R12, preserving prior winner.

8×8 two-dimensional grid 176 terms, rank64, nullity112, selected width11 (forward order alternative width9 but greater table work). 21 independent row-transfer reference values, maximum abs error ≈2.3e-15. R12 refuses. This demonstrates non-chain interactions with connected high nullity.

## Regression and fallback policy

Seven focused tests cover 20 seeded fresh mixed Pauli/CZ cases (all basis states and signed initial orbit, real/imaginary evolution, exact powers), diagonal sign cancellation, unreachable outputs, empty/cancelled coordinates, noncommuting and dense width rejection, explicit work cap and portfolio-bound propagation, actual portfolio/CLI path and certificate tampering. Root ran a separate independent dense oracle (not part of this directory) over 24 additional cases. R13 is selected when a connected commuting component exceeds both legacy rank and nullity caps, or when static branch-term visits are at least 8× greater than bounded contraction work (only consider moderate connected rank/nullity). These counts measure different operations; the separate wall-time benchmark is the evidence for actual speed. Other cases preserve legacy portfolio; if legacy refuses and a commuting bounded-width chart exists, use R13; noncommuting cases remain legacy only. High-width commuting cases may still refuse, and disconnected small components may remain faster with R12.

## Replay without installing pytest

From the checkpoint root, if R12 archive is extracted alongside this folder as `AXIOM-INVENTIVE-R12`:

```sh
cp -a AXIOM-INVENTIVE-R12/axiom-ir-gtc/src r13-replay-src
cp r13-simulator/overlay/src/axiom_gtc/*.py r13-replay-src/axiom_gtc/
PYTHONPATH=r13-replay-src python r13-simulator/run-tests.py
OPENBLAS_NUM_THREADS=1 PYTHONPATH=r13-replay-src python r13-simulator/benchmark.py
OPENBLAS_NUM_THREADS=1 PYTHONPATH=r13-replay-src python r13-simulator/selected_timing.py
PYTHONPATH=r13-replay-src python -m axiom_gtc.walsh_cli r13-simulator/example.json
```

If the packaging root already includes `axiom-ir-gtc`, use that snapshot instead of the R12 extraction path. Source modules need only the existing R12 Pauli/portfolio dependencies and NumPy. No new external package, hardware or compiled binary required.
