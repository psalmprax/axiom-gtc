# Native exact packed Z ML library

The committed `bin/linux-x86_64/libzml32.so` is a real stripped Linux x86_64 ELF C shared library (18,272 bytes, glibc >=2.2.5). [Manifest](binary-manifest.json) records SHA-256 `b584744cfd8be96fd52a8cd0a232dede9edcf4487a123ad09591e172d7c004b9`, source, compiler and binary metadata. `build.sh --check` compiles and compares bytes. Same toolchain required for binary identity; no Windows/other platform binary claim. This separate native artifact does not alter earlier CSS or BCH X binaries.

Use the verified Python `axiom_gtc.native_zml32.NativePackedZML` wrapper, which checks artifact SHA/ABI and uses native full logical quotient grouping of all weight≤4 patterns. The C library uses exact integer mass units, stable radix sorting, deterministic tie rules, replay-verifies each winning physical mask against the measured syndrome, and retains uint32 packed positions. It does not expose a CLI, X correction, full logical state, or actual quantum hardware. See [method and benchmark](../../docs/QEC64_NATIVE_ZML32_OPTIMIZATION.md).

```sh
native/zml32/build.sh --check
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests -p test_native_zml32.py -v
```

Use `with NativePackedZML(code) as decoder:` and call `.representative(syndrome)` or `.representative_batch(uint64_vector)`; check batch validity, because zero is also a valid decoded mask. The wrapper owns and frees native allocations and serializes calls/close for each context. `table_masks()` is an explicit expanded verification copy, not the retained internal representation. The native C ABI is version 1. No universal warm-query speed or hardware advantage claim.
