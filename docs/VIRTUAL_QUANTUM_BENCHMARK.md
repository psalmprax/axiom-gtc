# Virtual quantum execution benchmark — 2026-12-26

This is a research benchmark of the **existing** AXIOM-GTC sparse and matrix-product-state (MPS) quantum simulators, pinned to implementation commit `1a415ed21be82267e7abbf47b7541ab396ac1b1b`. It complements APEDP's [[15,3,5]] error-correcting code benchmark; these are not 64 encoded logical qubits or a fault-tolerant computer.

## Independent accuracy checks

A fixed seeded panel of 32 circuits across 3, 6, 9 and 12 qubits uses H/X/Z/S/CX and, in 16 cases, T (a non-Clifford gate). A separate dense bit-index implementation computes amplitudes; MPS uses local SVD and routes nonadjacent pairs with SWAPs. The sparse Gaussian-integer backend handles the 16 Clifford-subset circuits exactly. All 32 MPS circuits pass the predeclared 2e-10 state-vector L2, norm and discarded-norm admission thresholds. Max observed L2 difference: 6.60e-15 (MPS) and 1.12e-16 (sparse after conversion to binary64), with exact sparse probability mass one. No full simulator superiority is inferred from this small fixed panel.

## 64-qubit structured workloads

| Workload | Actual admitted representation | Stored complex MPS coefficients | Coefficient bytes only |
|---|---|---:|---:|
| Clifford GHZ | Sparse, exact two nonzero amplitudes | — | — |
| GHZ with T phase | Numerical MPS, bond 2 | 504 | 8,064 |
| Product of 64 H–T states | Numerical MPS, bond 1 | 128 | 2,048 |

The Clifford GHZ has probability 1/2 on all-zero and all-one bitstrings, with exact norm. Its non-Clifford T-phase MPS counterpart verifies five analytic quantities including both all-body X and YX...X interference observables = 1/sqrt(2), end-to-end ZZ = 1 and local Z = 0. No singular-value truncation was recorded. The product state has all 2^64 amplitudes nonzero, but every local X/Y/Z expectation agrees with the analytic result to 1.02e-14 and no vector materialization is required. The hypothetical dense complex128 state would require 2^68 bytes (256 EiB); no dense 64-qubit allocation was attempted. Coefficient bytes exclude Python objects, temporaries, allocator overhead, and output measurements; they are not peak process RAM. Times are local CPU timings, not matched competitive simulator comparisons.

## Negative controls and limitations

- Sparse support budget 1,024: the eleventh independent H is rejected with state unchanged, explicitly exposing exponential support expansion.
- Eight Bell pairs spanning a 16-qubit central cut have Schmidt rank 256. At cap 8 and cap 128, the MPS cannot preserve the state. The cap-128 result has norm squared about 0.5 and L2 error 0.7071. Both are explicitly rejected, not called virtual execution successes. An 8-qubit rank-16 positive control matches dense and sparse references.
- The actual MPS supports general one-/two-site unitaries only within numerical bond/step limits. The sparse path admits only its stated Clifford subset. Neither produces physical quantum advantage. A general strongly entangled 64-qubit circuit, scalable non-Clifford fault-tolerant logical gadget, realistic hardware noise and a competitive simulator benchmark are unverified. A separate APEDP experiment exercises the real QEC code and logical-state operations.

## Reproduce

From repository root, with NumPy installed in the selected Python environment:
```sh
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python benchmarks/virtual_quantum_benchmark.py --out /tmp/virtual-quantum-benchmark.json
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests -p test_virtual_quantum_benchmark.py
```
The pinned receipt is `benchmarks/virtual-quantum-benchmark.json`. This is a research sidecar, not a new execution default or production release.

The subsequent [QEC code-sector optimization](QEC_CODE_SECTOR_OPTIMIZATION.md) uses APEDP’s selected unequal-block 64-data/one-logical code for a bounded, substantially cheaper simulation route.

The newer root-family code now has an opt-in [batched query and native executable route](QEC64_ROOT_CSS_BATCH_OPTIMIZATION.md) and [compact affine sampling and Pauli observations](QEC64_ROOT_AFFINE_OBSERVABLES.md). Earlier frozen benchmark and binary remain unchanged.
