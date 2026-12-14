# Dev9 — aggregate bulk coefficient input budget

Date: 2026-12-15. Source commit: e157219a6fe8dc60428d665ae800455369e5252f.

## Implemented
- NativeEngine(max_input_bytes=...) bounds aggregate encoded bulk coefficient bytes in the Python C ABI binding before entering C++ (1..64 MiB, default 64 MiB, including NUL per coefficient).
- A fresh encoder per call shares the remaining budget across both dense or sparse operands, both CRT arrays, or the whole matrix chain. Matrix rank, Smith routines and planar geometry use the same encoder. No star-expanded temporary sequence of encoded coefficient strings is required.
- The isolated worker passes its transfer cap as the bulk coefficient limit. NativeInputLimit (ValueError subclass) reports rejection for in-process Python calls; the worker's existing input rejection mapping is unchanged.
- Native ABI remains v7; no C++ arithmetic changes.

## Verified
- Full bash verify-local.sh completed successfully using GCC 14.2.0: 92/92 unittest methods (four new), release standalone CTest and standalone ASan/UBSan CTest.
- New methods cover exact boundary, multi-operand aggregation, rejection and subsequent recovery, eight bulk operation families, invalid settings and 128 concurrent mixed-budget calls. All five modified source/test/package blobs match the locally tested versions.
- Dev8 source commit f68075c and exact-head documentation commit ade7b0a completed remote CI successfully (runs 49422096811 and 49422195693). Dev9 exact-head remote CI remains to be verified.

## API
```python
from axiom_gtc import NativeEngine, NativeInputLimit, NativeOutputLimit
engine = NativeEngine("build/native/libaxiom_gtc_native.so",
                      max_input_bytes=1024**2, max_output_bytes=1024**2)
```

## Boundaries
The input budget covers encoded bulk coefficient C strings, not scalar coefficient arguments (including CRT recovery bounds), shape/index/pointer arrays, pre-existing Python objects, Python object overhead, individual temporary encodings, native GMP limbs, scratch memory or physical RSS. Direct C ABI callers do not receive this Python-side input cap. The worker may conservatively reject decimal expansion of otherwise valid wire data. Native output cap is separate. This does not constitute a zero-copy API or a hostile-input sandbox. No measured memory reduction or speedup claimed. N01, N03, N04 and N05 remain open; no promotion.
