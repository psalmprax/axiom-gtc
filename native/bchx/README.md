# Native BCH X decoder library

The committed `bin/linux-x86_64/libbchx.so` is a real stripped Linux x86_64 C shared library (18,192 bytes, glibc ≥2.14). [Manifest](binary-manifest.json) records SHA-256 `232e310365111d258b1df43455ee8f4176d00d96bd2003f4763db0650a7047b7`, compiler, source and binary metadata. `build.sh --check` compiles and compares bytes. Same toolchain required for binary identity; no Windows or other platform binary claim. This is separate from the previous native CSS64 executables and does not change them.

Use the verified Python `axiom_gtc.native_bchx.NativeBCHX` wrapper, which checks artifact SHA/ABI and compiles measured root maps using the existing certified `BCHAxis`. The C library independently replays the supplied root maps, validates the graph stabilizer span, performs GF64 BCH X decoding, validates full measured syndrome and supports scalar and batch output. It does not expose a CLI, Z correction, full logical-state materialization or a physical gate circuit. See [method and benchmark](../../docs/QEC64_NATIVE_BCHX_OPTIMIZATION.md).

```sh
native/bchx/build.sh --check
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests -p test_native_bchx.py -v
```

The C ABI is version 1. The Python wrapper owns/free-closes the C allocation and serializes calls/close for each context. Use `with NativeBCHX(...) as decoder:` and call `.decode_x(measured_syndrome)` or `.decode_x_batch(uint64_vector)`; check batch validity, because zero is also a valid decoded mask. No native physical advantage is claimed.
