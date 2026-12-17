# Opt-in binary exact integer dot

```python
from axiom_gtc import NativeEngine, prepare_binary_dot_operand

engine = NativeEngine("build/native/libaxiom_gtc_native.so")
left = prepare_binary_dot_operand(a)
right = prepare_binary_dot_operand(b)
value = engine.dot_binary(left, right)  # exact Python int
```

This optional ABI-10 route does not change `integer_dot`'s current defaults or
increase its range. Older binaries need a rebuild to expose the new symbol.
Vectors can be packed separately and reused. The layout holds fixed-width
little-endian magnitudes, separate sign bytes, and the declared maximum of
each input. The GMP kernel reuses import objects and uses `mpz_addmul` or
`mpz_submul` rather than the general rational tensor contraction. On
little-endian, no-nail GMP 6+ it copies each magnitude into GMP limbs; the
portable route uses `mpz_import`. The output is binary as well.

The kernel checks work and input/output byte limits, validates every sign and
the true maxima, and requires the same conservative bound as direct dot:
`length * max(abs(left)) * max(abs(right))` must fit in 4096 bits. This bounds
the magnitude of every partial sum as well as the final result. Even exact
final answers may be rejected when the bound is too large. No partial result
is published. The packed bytes are an in-process representation, not a file
format. Byte caps do not bound temporary Python/GMP allocation or process RSS.
A fixed width may waste space when a few large outliers set the width for the
whole vector.

## Matched pilot

The [capacity grid](INTEGER_DOT_CAPACITY.md) is unchanged: three lengths,
five widths, three fresh timing processes, nine rotated timed calls per
method and process. Every arithmetic result was checked against a separate
Python integer fold. Linux x86-64, Python 3.12.16, GCC 14.2, GMP 6.3.0,
python-flint 0.9.0 with FLINT 3.6.0. These timings are medians of process
medians, not dispatch thresholds.

| 2,048-term operands | AXIOM direct ms | Binary one-shot ms | Binary packed reuse ms | FLINT one-shot ms | FLINT matrix reuse ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 31 bits | 3.403 | 0.713 | 0.061 | 0.454 | 0.016 |
| 256 bits | 4.401 | 0.828 | 0.085 | 1.585 | 0.121 |
| 1,024 bits | 11.467 | 1.522 | 0.417 | 2.322 | 0.504 |
| 1,900 bits | 25.853 | 2.768 | 1.097 | 3.701 | 1.236 |

One-shot charges input conversion, computation, and result conversion;
reuse excludes initial packing of **both** vectors or FLINT matrices.
Binary one-shot beat AXIOM direct in all 12 admitted cases and was about
1.53× and 1.34× as fast as FLINT at the two largest widths above. It lost
to FLINT on the 31-bit cases and did not win consistently over reused FLINT
matrices across the grid. Both bounded AXIOM routes rejected all three
2,050-bit operand cases while FLINT and Python completed them.

### Where the time went

At 2,048 terms and 1,024-bit operands, decimal packing alone took 5.908 ms
versus 1.065 ms for binary packing. The pre-encoded general rational tensor
call took 3.838 ms; the benchmark-only, pre-encoded decimal GMP integer
probe took 2.050 ms without API admission or tensor overhead. The checked
binary call with both inputs already packed took 0.417 ms. These are
separate matched diagnostics, not additive stage timings or a scalar
multiplication comparison. At 1,900 bits, the limb-copy fast path also beat
the portable binary import on the same buffers (1.097 vs 2.481 ms).

For that 1,024-bit case, the two binary inputs used 528,640 bytes vs
1,271,319 decimal token bytes including terminators: **58% fewer payload
bytes**, excluding pointer arrays/objects. In separate child processes,
the one-shot path's peak traced Python allocations were 1.05 MB vs
1.80 MB direct; sampled total peak RSS was 31.31 MB vs 32.49 MB.
FLINT's native allocations are not counted by Python tracing. These are
not disk, energy, cloud-bill or system-wide memory measurements.

### Reproduce

[Raw timings and process memory samples](integer-dot-binary.jsonl).

```bash
g++ -std=c++17 -O3 -fPIC -shared benchmarks/integer_dot_stage_probe.cpp \
  -lgmpxx -lgmp -o /tmp/integer-dot-probe.so
g++ -std=c++17 -O3 -DNDEBUG -DGTC_PORTABLE_DOT_IMPORT -fPIC -shared \
  -I native/include native/src/gtc.cpp -lgmpxx -lgmp -o /tmp/gtc-portable.so
PYTHONPATH=src python benchmarks/integer_dot_binary.py \
  --probe /tmp/integer-dot-probe.so --portable /tmp/gtc-portable.so
PYTHONPATH=src python benchmarks/integer_dot_binary.py \
  --memory trace 2048 1024 binary_one_shot
```

## One reused vector and width dispersion

A separate synthetic study uses 12 changing left vectors and one retained
right vector at length 2,048. Timings are for the 12-call batch: both
methods repack each new left vector, with **right setup excluded on both**.
Three processes, seven rotating trials; an independent signed integer fold
checked every result. The balanced family retained a speed and packed-byte
advantage. For 1% large outliers, the fixed-width binary buffer can be much
larger than the previously tested decimal token stream. Storage below refers
to the **right input payload only**, not pointers or resident FLINT memory.

| Inputs | Binary ms | FLINT ms | Binary right kB | Decimal right kB |
| --- | ---: | ---: | ---: | ---: |
| Balanced 1,024 bits | 13.59 | 17.36 | 264.32 | 635.68 |
| Left 31 bits; right 1,900 bits | 5.11 | 3.86 | 489.71 | 1174.54 |
| Mixed widths; 1% at 1,900 bits | 7.10 | 3.43 | 489.71 | 25.61 |
| Mostly zeros; 1% at 1,900 bits | 6.27 | 3.21 | 489.71 | 15.52 |

Independent right setup medians ranged from 0.41–0.73 ms for binary and
0.22–1.29 ms for FLINT; adding right setup does not change any winner.
This is useful evidence against a blanket switch. A width-aware packed
route (or a truly sparse dot in the mostly-zero case) should be compared
against FLINT and Python before changing defaults.
[Raw reuse study](integer-dot-binary-reuse.jsonl).

```bash
PYTHONPATH=src python benchmarks/integer_dot_binary_reuse.py
```
