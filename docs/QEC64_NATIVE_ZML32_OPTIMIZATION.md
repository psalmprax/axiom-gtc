# Native exact packed Z ML construction (opt-in)

This addition targets the existing `PackedZML` truncated independent-Z decoder in AXIOM-GTC `99d432925ba74084942c191dd85f07a0e3bee0d7`. It preserves the exact weight≤4 ML policy, all logical characters, deterministic representatives, production defaults, old native executables and earlier benchmark receipts. It is not a new code family, physical syndrome extraction, hardware fault tolerance or a claim that physical quantum computers are replaced.

## Exact algorithm and representation

For a validated 64-coordinate `MultiCSSCode` (1–20 X checks, 1–16 logical qubits), the native implementation uses the actual complete `code.lx + code.sx` signature for each of the 64 physical Z coordinates. It independently checks that the joint measured checks/logical-X masks are linearly independent. Enumerate all **679,121** patterns of weight zero through four, in precisely increasing weight then lexicographic position order. A pattern's contribution is exactly the integer `9999^(4-weight)`, using the fixed independent-Z rate .0001 after factoring the common probability multiplier. Total units fit uint64 (10,060,183,378,795,665). This only aggregates the truncated distribution; omitted weight≥5 is not assumed corrected.

The native key is `[measured syndrome | full logical character]`, with all k logical bits, not a projected surrogate. Stable 11-bit radix sorting groups keys while preserving original order, then integer sums choose maximum mass per syndrome; equal mass selects the lowest logical character, and the first original physical representative within the winning key is retained. The native implementation replay-verifies every winner's measured syndrome. The retained table packs up to four sorted 6-bit site indices into 24 bits plus 3-bit length; `UINT32_MAX` is the missing sentinel. Unpacked representative is the identical original 64-bit bitmask when needed. This is a true 32-bit retained table, not a compressed serialization followed by full decompression. For 19 syndrome bits, **2,097,152 B** instead of **4,194,304 B**. Temporary construction buffers are freed.

`NativePackedZML` is an opt-in subclass of `PackedZML` exposing the same `code`, `patterns`, `syndromes`, `logical_classes`, `failure_units`, `retained_table_bytes`, `representative(syn)` interface plus bounded `representative_batch` and an explicit expanded `table_masks()` verification copy. It works with the existing `NativeParityMLDecoder` and `ParityPhysicalMLDecoder` integration checks; no changes to the earlier class or native X library. Batch accepts strict uint64 arrays up to one million syndrome queries, returns uint64 masks and bool validity, with whole-batch domain validation prior to output. `valid=False` distinguishes missing from a legitimate zero correction. The wrapper validates Linux artifact SHA/ABI and closes the native allocations. Expanded table copying is solely a verification operation and is not included in retained 32-bit table size.

```python
import numpy as np
from axiom_gtc.parity_wide_css64 import parity_wide_css64
from axiom_gtc.native_bchx import NativeBCHX
from axiom_gtc.native_zml32 import NativePackedZML
from axiom_gtc.native_parity_ml import NativeParityMLDecoder

code = parity_wide_css64()
with NativeBCHX(code, spectator_x_mask=528411, hybrid_radius=2,
                physical_min_weight=True) as x, NativePackedZML(code) as z:
    decoder = NativeParityMLDecoder(x,z)
    representative = decoder.representative((0,0))  # (0,0)
    masks,valid = z.representative_batch(np.array([0,1,2],np.uint64))
```

## Complete independent validation

The [receipt](../benchmarks/qec64-native-zml32-receipt.json) uses the then-selected wide graph mask 528411 (actual code source pinned, candidate document hashed). Native and existing Python table agree **on every one of 524,288 entries**, including missing syndromes, and the independent Python dictionary enumerates all weight≤4 patterns with a *different key layout*, independently verifies each winner's measured syndrome and full logical character, and produces the same complete table and exact risk mass.

| Selected wide geometry | Exact result |
|---|---:|
| Weight≤4 patterns | 679,121 |
| Full logical classes | 679,121 |
| Observed syndrome keys | 336,734 |
| Missing syndrome keys | 187,554 |
| Losing units | **342,387** |
| Total units | 10,060,183,787,795,665 |

Unpacked uint64 table SHA-256 (little-endian bytes) `927d668b02536f5689b710d31c0bff8c994f1d840a180201a7ad7a3ec6f9e530`. Full-table equality also passed on original fixed spectator (435,141 losing units, 262,144 entries), previous selected T5123 (356,752), and generic T127/T255 seven/eight-site controls (338,820 / 336,500), using the actual approved CSS code construction. The latter are correctness controls, not noise-optimization claims. A synthetic valid degenerate CSS geometry has equal-mass Z0/Z1 logical classes of a common syndrome; both implementations deliberately select logical character zero (physical mask 2) rather than the smaller physical mask 1. This separately tests the specified tie rule. The new combined-decoder test compares actual native Z + native X factorized-sector correction to the original Python Z + native X on 32 seeded physical state cases, phase exactly preserved. No winner/risk change on the tested geometries.

## Measured construction, retained storage and query performance

Three setup trials and five repeated warm query trials (same Linux x86_64 CPU, single-thread environment). Setup has a preconstructed common code and already verified library load; load timing is separately recorded. Python `tracemalloc` and exact C allocated bytes are intentionally identified as different accounting, not whole-process RSS.

| Wide geometry decoder | Python `PackedZML` | Native `NativePackedZML` |
|---|---:|---:|
| Setup median | 304.020 ms | 21.800 ms (**13.946× faster**) |
| Retained table | 4,194,304 B | **2,097,152 B (50% smaller)** |
| Native context fully allocated | — | 2,097,208 B |
| Incremental Python-traced retained allocation | 4,195,257 B | 864 B |
| Incremental Python-traced peak | 87,201,220 B | 1,140 B |
| Explicit native setup heap payload (table, context, two stable-radix buffers) | — | 23,829,080 B |

Native heap payload excludes allocator overhead, stack (radix counters), shared library, Python objects and code definition. The 23.8 MB native construction allocation is not the same metric as Python's 87.2 MB tracked peak; no universal peak-memory or process RSS ratio is asserted. Both construction and retained table reduction are real measured/verified improvements.

Warm queries use 8,192 fixed mixed observed/unobserved syndrome inputs, with matched output arrays of uint64 representatives and bool validity (6,329 admissions, 1,863 abstentions; exact equality all routes). Five repeats vary ordering.

| Route | Median |
|---|---:|
| Existing Python scalar loop | 4.38361 ms |
| Native scalar loop via ctypes | 15.73129 ms |
| Native batch loop | 0.21856 ms |
| Strong existing NumPy direct table vectorization | **0.09606 ms** |

Native batch is 20.0568× faster than a Python scalar loop, but 2.275× slower than direct NumPy vectorized table lookup, and native scalar via ctypes is about 3.59× slower than existing Python scalar. This is a **construction/storage optimization**, not a blanket warm-query performance win. Sequential full decoder/model performance must be measured independently; use native batch when convenient, direct existing vectorized lookup if warm-query speed is paramount. A physically unknown error of weight>4 can alias an admitted syndrome and leave a residual logical action; the exact truncated mass result does not guarantee arbitrary errors or source full-channel bounds beyond their published assumptions.

## Native artifact and replay

The committed [native shared library](../native/zml32/bin/linux-x86_64/libzml32.so) is a real 18,272-byte stripped Linux x86_64 ELF (glibc >=2.2.5), executable mode 100755, SHA-256 `b584744cfd8be96fd52a8cd0a232dede9edcf4487a123ad09591e172d7c004b9`. Built with GCC 14.2.0 and fixed recipe, reproduced byte-identically. The [manifest](../native/zml32/binary-manifest.json) pins C source, build recipe, binary and Python wrapper/source. No Windows-native build or Kaggle run verified; on other platforms use the preexisting Python decoder explicitly. No prior binary is overwritten.

```sh
native/zml32/build.sh --check
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests -p test_native_zml32.py -v
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python benchmarks/native_zml32_benchmark.py --out /tmp/native-zml32-replay.json
```

Five new tests cover real artifact and source hashes, full selected/generic table matching, exact weight aggregation and deterministic ties, bounds and invalid inputs, compatibility with existing combined factorized decoder, no change to default decoder. All timing measurements may vary. No physical quantum-advantage claim.
