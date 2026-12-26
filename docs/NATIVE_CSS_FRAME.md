# Opt-in exact native batched CSS frame

Base: `5577a8186013c30c3fd43feb57fab21f2eda3378`. NativeFrameCSSSector is a
research-only subclass of BatchedCSSSector that retains its abstract logical
gate contract and decoder interface. It accepts admitted MultiCSSCode geometries
(1–64 physical sites, 1–16 logical sites, up to 1,024 independent rows), not
arbitrary physical quantum states. No previous benchmark or binary is changed.

The C context stores two combined syndrome/logical-character byte lookups.
Each signature uses eight table reads, with the low bits the measured syndrome
and the high bits the logical character. Signed Pauli composition uses the
exact character of the crossed Z and X masks. The recovery kernel verifies
every row's residual syndrome before writing anything, then applies the signed
logical action by in-place permutation and phase, preserving inactive fixed
basis bits. Validity vectors are mandatory: any abstention returns None with
all rows unchanged, and an inconsistent representative raises before mutation.
A zero residual syndrome does **not** imply zero logical residual; tests
deliberately inject undetected logical errors and compare full scalar states.
The decoder receives measured syndromes only.

ABI 2 explicitly supports complex128 and float64 coefficients, dispatched by
the current state dtype. The public constructor retains existing complex
behavior. A real-state specialization may explicitly assign a contiguous
float64 state; the kernel never drops imaginary components or promotes it.
Both routes preserve fixed-bit logical effects and signed amplitudes.
This mutable sector assumes single-threaded use and Python-owned arrays, not
concurrent writes. Existing gate implementation and validation still apply.

## Reproduction

```sh
native/cssframe/build.sh
PYTHONPATH=src OMP_NUM_THREADS=1 python -m unittest discover -s tests -p test_native_css_frame.py
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python benchmarks/native_css_frame_benchmark.py --out /tmp/native-css-frame-replay.json
```

Artifact: Linux x86_64 ELF shared object `native/cssframe/bin/linux-x86_64/libcssframe.so`,
ABI2, executable mode 755, SHA256
`85b3ade6a42eec158d3a75948f12debd8748c48375dd8378a10d9d715de74881`.
The same toolchain rebuilt byte-identically. The wrapper validates the
artifact hash and architecture; use the independently tested NumPy baseline
on unsupported targets. No Windows/native hardware benchmark is implied.

## Matched T8 benchmark

Receipt `benchmarks/native-css-frame-receipt.json` pins the code masks,
trained checkpoint, sources, random seed, contexts and three alternating-order
CPU timings. Both arms include sector setup and final state output; common
decoder build and workload generation excluded. Exact actual native X/Z
decoder shared. Frame-only panel uses the same precomputed verified
representatives on both arms and deliberately adds logical residuals.

| Rows | Frame-only speedup | Actual native X/Z recovery speedup | Native vs NumPy frame bytes |
|---:|---:|---:|---:|
|32|5.87×|3.76×|33,072 / 65,536|
|256|6.75×|2.63×|34,864 / 65,536|
|1024|7.82×|1.79×|41,008 / 65,536|

Per-sector frame payload excludes common immutable code tables, logical
coefficients, other arrays and Python runtime; it is not process RSS.
Actual trained QToken model replay (32 held-out contexts, 38 abstract gates
each, exact same fault masks) produces bitwise identical numerical states
against the existing NumPy route and max probability error 2.22e−16 vs clean
on the selected conditioned fault panels. Native speedup: 2.40× at X weight 1
with Z weight 3, 2.18× at X weight 5 with Z weight 3, and 0.93× with no faults
(slightly slower). No always-faster/default-promotion claim. The actual
physical error is not guaranteed to be in the decoder radius; abstention and
undetected logical fault semantics remain explicit. This is ideal measured
syndrome and abstract logical-gate software, not physical gate-noise,
fault-tolerant execution or arbitrary-noise correction certification.

Validation: four focused test methods (small and selected actual geometry,
independent full scalar complex state, explicit float64 and promotion,
transactional failures, actual native X/Z decoders); five prior batch tests;
frozen V1 identity unchanged. Timings are local observations, not certified.
