# ArtCog-inspired lossless BF16 sidecar (2026-12-25)

Base f2c7e013d15ae3b6b27ab8fe4891683491d434e8. Independent research baseline, not a port or validation of ArtCog. No production, frozen benchmark or CI changes. The codec chooses the smallest per-block representation (whole-word dictionary, exponent nibble dictionary with raw tails, or raw) with shape and block CRC32. CRC32 detects accidental corruption, not authentication. Finite BF16 dot reference uses integer shift-add and no floating rounding; exact output is integer x 2^-266. Not a performant kernel or a full-model reference.

## Reproducible local checks
Run `PYTHONPATH=src:. python -m unittest discover -s tests -p test_artcog_lossless.py` and `PYTHONPATH=src:. python -m benchmarks.artcog_lossless --self-test`. Local Python 3.12.16 / NumPy 2.3.5: 6 isolated unit tests passed (executed identical source in-memory because checkout is read-only); self-test CLI exit 0. Exhaustive all 65,536 word roundtrip, payload and endianness cases, raw fallback, exponent/outlier case, truncation/corruption, and 32 randomized dot products against independent Fraction reference. Full repository and existing NativeNeoX baseline not executed (no checkout available). No timing study while other parallel tracks contend for CPU.

Fixture seed 2512, raw bytes 131072 per arm:

| synthetic distribution | encoded bytes | zlib raw bytes |
|---|---:|---:|
| all words | 131225 | 118975 |
| repeated 128 values | 78009 | 73698 |
| BF16-like exponent concentration 118–129 | 98665 | 110324 |
| uniform words | 131225 | 131118 |

BF16-like fixture encoded 24.72% smaller than raw, 10.57% smaller than zlib; repeated values 40.48% smaller than raw but worse than zlib. Uniform/all-word negative controls expand 0.117% including metadata. These are storage only, not RAM or inference improvements. Decoder currently materializes output, so no fused-kernel performance claim. The study CLI returns exit 2 with explicit blocker rather than inventing measurements. `--words` accepts an authorized local .npy uint16 array for storage-only study.

## Remaining
Local approved original BF16 checkpoint, compatible vetted upstream runtime, actual GPU/CPU matched benchmarks vs dense/NativeNeoX, fused tile decoding, true memory accounting, prefill/decode/top-1/NLL checks and fresh/one_more/three_new measured scorer traces remain outstanding. Structured incidence runtime and single-round BF16 reference parity remain research, not verified here. No claims of universal multiplication-free advantage. Acceptance thresholds remain unchanged. No model downloads or paid compute performed.
