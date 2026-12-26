# Opt-in 64-allocated cyclic CSS affine-code simulator

This research extension consumes the actual selected cyclic CSS code from APEDP [b26f364](https://github.com/psalmprax/science/blob/b26f364fdae2279a83d8b19e87948097464aaeb1/benchmarks/qec_duel/geometry/QEC64_CYCLIC_DISCOVERY.md), 63 active coordinates plus fixed spectator at site 63. It preserves the [unequal-block simulator benchmark V1](QEC64_CODE_SECTOR_FROZEN_BENCHMARK_V1.md), its exact sources and receipt, all general simulator defaults, and the 1,000,000-entry sparse cap. It does not replace the frozen QEC extraction benchmark.

## Representation and scope

`CSSCode` accepts independent commuting binary X/Z check masks of rank n−1 for one logical qubit, validates anticommutation of the logical witness pair, and precomputes exact packed parity signatures using columns for sparse masks and per-byte lookup for dense masks. The selected code has 19 independent X checks and 44 Z checks. Its two basis branches are uniform over the distinct affine cosets `span(X checks)` and `logical_X XOR span(X checks)`. Each has 2^19 = 524,288 entries. `CSSCodeSector` stores the two numerical complex logical amplitudes, exact 64-bit Pauli masks and product sign. Indices use SparseQuantum's site-zero LSB convention, not the MPS dense-output convention.

An amplitude query removes the X frame, tests the Z checks for support, uses logical-Z parity to choose the affine branch, and evaluates the signed logical coefficient divided by sqrt(2^19). Abstract unitary logical gates operate only after resolving a zero-syndrome frame, retaining any residual undetected logical operator. Sparse branch output is a genuine existing `SparseQuantum` instance with ±1 Gaussian integer numerators and denominator exponent 19, **excluding** the logical coefficient; construction is analytical, not a physical encoder. General numerical sparse materialization is bounded by the existing cap. A two-nonzero-amplitude state would have 1,048,576 entries, so combined materialization is explicitly rejected before allocating; no cap bypass or arbitrary dense allocation.

A bounded opt-in radius-three decoder constructs packed syndrome maps of at most 100,000 patterns; degeneracy within the same logical class picks the first representative, distinct logical-class collisions or missing syndromes abstain without changing the state. The cyclic maps have 43,745 X and 41,728 Z distinct keys (spectator Z degeneracy). This is not the APEDP full-channel optimum or a complete higher-weight decoder. It cannot infer an error's actual weight, so a higher-weight syndrome that aliases a low-weight entry can be accepted with a residual logical action. The benchmark explicitly counts such outcomes; zero residuals in this fixed panel do not establish a general guarantee.

## Independent evidence and matched CPU query benchmark

Actual sparse branch output was compared with an independently Gray-enumerated support fed to the existing `SparseQuantum` reference, followed by four actual physical Pauli gates. All **524,288 signed entries** and denominator exponent 19 match exactly; total probability mass is exactly one. The combined 1,048,576-entry state is refused. No full arbitrary logical superposition is materialized by the sparse backend.

Each of three repeated seeded CPU trials produces exactly the same 96 full syndrome-pair results and 12,288 physical complex-amplitude query outputs. The panel alternates dense and sparsely occupied frames and includes known support and spectator off-support queries. The independent direct parity-row reference computes the same output using explicit check parities rather than packed signature tables. Compact route timing includes code table construction and per-case state setup. Timings exclude decoder construction and actual sparse materialization because the matched timed operation is **query output**, not full physical state materialization. Query panel maximum absolute amplitude error was 2.17e−19; all syndrome pairs match exactly.

| Measured CPU query operation | Direct parity reference | New packed affine route | Ratio |
|---|---:|---:|---:|
| 96 syndrome pairs + 12,288 phase-bearing amplitudes (median of three) | 81.240 ms | 29.540 ms | **2.7502×** |

Individual trial ratios: 3.34697×, 2.75022×, 3.03050×. The tests additionally recovered 80 selected weight-zero-to-three errors with exact numerical phase preservation, observed 83 abstentions across 100 selected weight-four-to-eight errors, and independently classified the 17 admitted higher-weight cases as correct logical cosets (zero admitted residual logical errors in this fixed panel). Three syndrome-invisible logical witnesses changed the logical state correctly; 256 abstract H/T gates matched the separate two-amplitude reference. This is a fixed synthetic CPU query comparison, not a timing claim against optimized stabilizer engines or the frozen V1 different code/output workload.

The compact phase-bearing state has two complex128 coefficients (32 bytes), two packed 64-bit masks (16 bytes), and sign (one byte packed). The two logical coefficients replace up to 1,048,576 physical nonzero coefficients in a generic nonzero pair, but total process memory savings are **not** measured: shared geometry checks, 4,096 precomputed signature entries, optional decoder tables, Python objects and queried outputs are additional costs. Do not equate 49 bytes of payload with total simulator RAM.

## Reproduction

```sh
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests -p test_css_code_sector.py
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python benchmarks/css_code_sector_benchmark.py --out /tmp/gtc-qec64-cyclic-replay.json
python benchmarks/replay_qec64_code_sector_frozen.py
```

The retained [receipt](../benchmarks/qec64-cyclic-css-sector-receipt.json) pins exact APEDP source commit and hashes of its upstream code/receipt plus exact GTC base and local critical sources. SHA-256 for the source APEDP code receipt is `398a323b6ac9404e6af70692c8f6fa3b2f37417261d0157cbe19c57aadb684e4`; its producer is `414e811d6170bc038bf488acc4989215c8251b1144cb991f6cff9614792073bb`. Timings may vary and are not correctness gates.

The APEDP distance and ideal-channel logical-failure bounds remain source evidence, not newly proved by this simulator. The implementation models only a single ideal CSS Pauli syndrome sector and abstract logical operations. Realistic syndrome circuits, arbitrary physical gate sequences, coherent syndrome superpositions, hardware fault tolerance, and a decoded full higher-weight noise channel remain outside scope.
