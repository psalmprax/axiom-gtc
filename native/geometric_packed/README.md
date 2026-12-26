# Native geometric packed linear research kernel

Actual reproducible Linux x86_64 ELF. Consumes the same packed codes, per-row
group scales, and optional signed dyadic Walsh-Hadamard basis as the Torch
reference. Uses a transient signed-int8 code expansion and one-row transform
scratch, not a persistent FP32 weight matrix. Accumulation is FP32.

```bash
./native/geometric_packed/build.sh --check
PYTHONPATH=src python -m unittest discover -s tests -p test_native_geometric_packed.py
```

The measured small-model CPU native route is slower than dense BLAS. The
artifact is retained as a reproducible negative execution result, not a
default or a promoted acceleration kernel.
