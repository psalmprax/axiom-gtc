# Twelve-site QEC, fused X7, and native real-gate execution

Research-only extension on the exact selected twelve-site 64-data/12-logical
CSS code, mask619317511169, sites 0,10,14,16,17,20,21,25,28,29,36,39.
The previous ten-site ideal lower bound is3.288796908984208e-11. The
new independently verified interval [3.271640164072005e-11,
3.285520965238441e-11] gives a strict **0.0996092%** reduction under
the same modeled independent data channel (pX=.001, pZ=.0001).
This is a very small improvement within a bounded search, not an optimal
quantum code or hardware claim. Physical X distance is still 11; all
physical weight≤5 X errors are correctable, not arbitrary 6/7 faults.
The exact full-character weight≤4 Z ML table has 329,133 losing units.
The same native X minimum physical weight≤7 and packed Z ML decoder
contract as the previous certificate is used.

## Native gates

The new optional Linux x86_64 `libcssrealgates.so` implements real-state
RY pair rotation and CNOT index swaps in place. The existing native frame
engine verifies signed residuals and handles both float64 and complex128
states. Generic complex logical operations explicitly promote and use
the previous path; no imaginary values are truncated. Inactive logical
sites remain explicit computational basis factors. Native binary
rebuilds byte-identically.

The separate native fused-X7 artifact accelerates one-site syndrome
removal after radius-six abstention while preserving exactly the previous
minimum-weight candidate and validity decisions. On the selected T12
geometry the independent 512-query physical weight-seven panel is
**2.50x** faster than the preceding X7 wrapper. All 512 are admitted but
21 have residual logical errors; weight≤5 sampled queries correct. The
weight10 control admits35/512, all35 have residual logical errors:
admission is not proof of correct recovery. Both decoder contracts and
actual masks agree exactly in retained comparisons.

## Actual encoded model workload

The original pinned eight-active-logical character checkpoint is
unchanged. Four arms on the new twelve-site code compare complex NumPy
batch, prior native real gates, new native in-place real gates, and
new native real gates plus fused X7. Same native exact Z4, exact measured
X7 decisions, physical faults, 32 held-out contexts and 38 abstract
gates per context; three cyclic-order repeats with state/frame setup
included, shared decoder setup excluded.

| Workload | Combined new vs prior real-native |
|---|---:|
| Clean | 1.85x |
| X weight1/Z weight3 |1.56x |
| X weight5/Z weight3 |1.28x |

Specialized gates alone show 1.66x/1.17x/1.33x on those panels; timings
vary and the combined heavy panel was slightly slower than gates-only.
Each active real logical state still stores 2,048 coefficient bytes;
complex baseline 4,096. All 32 argmax predictions per panel and trial
match, no numerical change beyond floating-point tolerance.
These compare identical numerical model operations, not quantum hardware.
The fused fallback is valuable on rarer weight7/unsupported syndromes,
not a blanket ordinary-query speedup.

```bash
./native/cssrealgates/build.sh --check
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python -m unittest discover -s tests -p test_native_real_gates.py
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python benchmarks/native_real_gate_model.py --out /tmp/real-gate-model.json
```

All previously frozen benchmark identities, native artifacts and default
execution paths remain unchanged.

Exact selected upstream receipt: [APEDP 1d2b690](https://github.com/psalmprax/science/blob/1d2b690900c7f71b0b5ab8d8038e92e4a1dc6af0/benchmarks/qec_duel/geometry/qec64-parity-next1112.json), SHA-256 `15c23533f2541ddbae4ec8ab3dc222fb95e6d845a199490a81abec0e0841d395`, retained byte-identical in `benchmarks/data/qec64-parity-next1112.json`.
