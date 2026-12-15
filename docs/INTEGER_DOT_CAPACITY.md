# Exact integer dot: vary operand width and vector length separately

The pilot crosses operand widths 31, 256, 1,024, 1,900, and 2,050 bits with lengths 32, 256, and 2,048. Native AXIOM direct, modular, and auto paths are compared with [python-flint](https://python-flint.readthedocs.io/en/latest/fmpz_mat.html) and Python integers on the same signed dot product. All returned results are checked against an independent Python-integer loop. Seven rotated measurements per admitted case include the API boundary, conversion, modular reduction and CRT reconstruction where applicable. The independent oracle, input generation, library loading and warmup stay outside timing.

- Native direct accepted all 12 cases through 1,900-bit operands, including a 3,804-bit result at length 2,048. It rejected the three 2,050-bit operand cases because the **proved product-sum bound**, not the individual inputs, exceeded 4,096 bits. FLINT and Python completed all 15 cases.
- Direct beat modular in all 11 cases where both completed. At length 2,048 with 1,024-bit operands the medians were **12.91 ms direct**, **62.75 ms modular**, **61.09 ms auto** (auto chose modular), and **2.54 ms FLINT**. There is no competitive AXIOM speed or range win in this grid.
- The standalone modular request also rejected length 2,048 with 1,900-bit operands under its bounded modulus/work configuration, while direct completed. Automatic selection and its thresholds were **not changed** in this pilot; selecting an operation-specific default needs broader measurement, including preconverted and batched interfaces.

Reproduce from the repository root with its release native library installed and `python-flint==0.9.0` available:

```sh
PYTHONPATH=src python benchmarks/integer_dot_capacity.py
```

[Raw timings, fingerprints and all rejection reasons](integer-dot-capacity.jsonl). Host Linux x86-64, Python 3.12.16, FLINT 3.6.0, GMP 6.3.0, GCC 14.2.0 with `-O3 -DNDEBUG`. This is a single-host capacity pilot, not a peak-memory, native-only, sparse-tensor or cross-architecture benchmark.
