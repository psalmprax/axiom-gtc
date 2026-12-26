# Fixed-data higher-rate CSS: 64 data / 16 logical

Opt-in research candidate, source AXIOM-GTC
`506dc2f3d60a0d45239c085bbf1451cd0a20faa7`.
`parity_k16_css64()` returns the independently checked selected two-site
attachment (target mask 9007199254740994). Exact upstream masks are copied
without modification into `benchmarks/data/qec64-k16-selected-masks.json`,
SHA256 `529cf542643910e726d90dff50d2e03febae5e67b85282454703e40edd34e251`.
The original T12 [[64,12]] geometry, frozen records, native decoders
and all default routes remain unchanged.

| Capacity | Original T12 | Selected K16 |
|---|---:|---:|
|Data coordinates|64|64|
|Logical qubits|12|16|
|Logical rate|18.75%|25%|
|X/Z check ranks|19 / 33|20 / 28|
|Full complex logical coefficients|4,096|65,536|
|Logical coefficient payload|65,536 B|1,048,576 B|
|Support per logical branch|524,288|1,048,576|
|Fully populated physical support|2^31|2^36|

The relative logical capacity increase is 33.3%, with 16× dense logical
coefficient cost. Full logical state support is real: arbitrary normalized
complex 16-logical coefficients are stored exactly in the existing compact
sector. Physical state materialization is refused by the unchanged 1,000,000
support limit. No arbitrary physical 64-qubit array is allocated.

## Actual simulator and checks

Both geometries use the same general **Python MultiCSSDecoder** at X and Z
radius 3. This is intentionally not the existing geometry-specific native
BCH X7/Z4 decoder. Every physical mask at weight ≤3 is independently
checked on both axes against measured parity and the full logical character:
87,490 checks per code (174,980 total). The higher-rate code has 43,558
distinct X and 43,745 distinct Z representatives; no ambiguous logical
classes within these bounded tables.

| Actual full logical workload | T12 | K16 |
|---|---:|---:|
|Abstract gates and conditioned X3/Z3 rounds|24 each|32 each|
|Generic scalar median, ms|9.889|78.100|
|Existing native frame + generic decoder median, ms|8.431|25.017|
|Matched native-frame speedup|1.17×|3.12×|
|Max state error across arms|0|0|
|512 signed physical amplitude checks max error|0|0|
|Generic decoder setup, seconds|0.369|0.323|
|Approximate Python table payload|18,009,332 B|16,528,792 B|

The native frame is the previously independently checked arbitrary admitted
k≤16 ABI, used only for signed measured frame handling and logical residual
application. Its decoder adapter still queries the same generic Python
radius-three tables, so a specialized K16 native decoder claim is not made.
The two arms have exact matching states. A zero-syndrome injected logical X
is not erased; the K16 post-control infidelity is 0.999999273. The two
geometry workloads rotate all their logical sites, so their absolute
latencies are capacity scaling measurements, not matched work across K.
Coefficient and approximate table payload are not process RSS.

## Reproduction

```sh
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests -p test_fixed_data_k16.py
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python benchmarks/fixed_data_k16_benchmark.py --out /tmp/fixed-data-k16-replay.json
```

The simulator receipt pins actual masks and source hashes and records three
alternating-order CPU trials. The selected research geometry is not
promoted to the default. Conditioned radius-three recovery tests establish
software correctness within their specified domain only; they do not
estimate the extremely small ideal-noise failure probabilities certified
upstream under a different, stronger recovery decoder, nor imply physical
hardware, noisy logical gates or extraction.

## Separate upstream stronger-decoder certificate

The exact selected APEDP T2 checkpoint is preserved byte-for-byte in
`benchmarks/data/qec64-k16-study.json`, SHA256
`6a3c6f6befa3f0e3d83c9fc99b0f69a2bf1437e277c9097cf9c6726ad6533cbe`.
Its reported source APEDP parent is
`1d2b690900c7f71b0b5ab8d8038e92e4a1dc6af0`.
Selected masks agree exactly with this accessor. Its ideal independent
biased data-error, ideal-syndrome X7/Z4 certificate (not the generic
radius3 implementation above) gives:

| Candidate | Block failure lower | Block failure upper |
|---|---:|---:|
|Frozen T12 [[64,12]]|3.271640164072005e-11|3.285520965238441e-11|
|Selected T2 [[64,16]]|3.508528637298385e-11|3.735888581411239e-11|

The selected K16 lower is greater than the T12 upper, independently
verified by exact Fraction comparison of the receipt, so this selected
capacity increase **does not preserve the stronger T12 block-error interval**.
It remains a separate research option, not a promotion or global optimum.
The generic radius3 tests do not establish this ideal X7/Z4 bound.
