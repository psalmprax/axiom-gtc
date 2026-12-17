# Bounded scalar multiplication

The optional ABI-10 scalar route `NativeEngine.multiply_integer(a,b,max_bits=2**21)`
accepts exact Python integers, encodes canonical signed binary magnitudes and
calls GMP once. The caller chooses a positive input/product bit ceiling up to
2**24. Existing tensor and dot limits remain 4096 bits. Byte budgets apply
before packing and publication; these are not physical memory or CPU caps.

For nonzero inputs with bit lengths p and q, the product has p+q-1 or p+q
bits. Reject definitely excessive sizes before computing; check the actual
product length before publishing. Zero has a single zero sign byte. Negative
zero and redundant high zero bytes are rejected. No partial output on error.

The fixed binary singleton dot validates its duplicate maxima directly and
computes the product once; compact singleton dots validate both cursors and
check the exact product before publication. Multi-term dot skips the exact
bound multiplication only when p+q+ceil(log2(n)) <= 4096 or a maximum is
zero; otherwise it retains the exact original admission calculation.

GMP selects its existing algorithms. There is no new Fourier algorithm,
proof of sub-n-log-n complexity, or claim of improved timings without a
matched benchmark. Further work: compare conversion-inclusive and prepared
GMP/Python/FLINT, independent holdouts, configurable worker isolation and
energy measurement; study the theoretical multiplication algorithm and
its computational model separately before implementing a new backend.

## Word-size fast path and native binary export

Where the compiler exposes unsigned 128-bit integers, nonzero operands of
at most 64 bits use one exact unsigned 128-bit product without allocating
GMP objects. Both the actual bit length and output bytes are checked before
publication; sign is applied independently. Otherwise use GMP. The binary
publisher copies GMP magnitude limbs directly only on little-endian no-nail
GMP 6+; the portable macro forces mpz_export and mpz_import. Existing compact
singleton calls also skip unused maximum imports.

A local isolated-excerpt pilot (not a full native build), GCC 14.2,
GMP 6.3.0, AMD EPYC 9V74, five medians, prepared byte inputs:
the old singleton and revised singleton and scalar paths were compiled
in the same process, with prepared GMP as an arithmetic-only baseline.
See [raw timings](scalar-multiplication-isolated.csv). Timed output is binary;
GMP is measured without validation, import or export. Arms ran sequentially,
not randomized; noisy host, no statistical or portable crossover claim.
Python 3.13 independently checked 775 previous fixed binary cases and
577 scalar cases per native and portable build, including million-bit
operands and failure atomicity. Compact singleton and full wrapper
coverage rely on the repository tests; no new algorithmic complexity
or universal superiority is claimed.

The isolated diagnostic has a limited scope; rerun the full native
library comparison on a dedicated host before selecting thresholds.

## Reusable native GMP operands

```python
with engine.prepare_integer(large_a) as a, engine.prepare_integer(large_b) as b:
    product = engine.multiply_prepared_integer(a,b)
    square = a.multiply(a)
```

Preparation copies the integer into immutable GMP storage. Product execution
does not re-import either operand. Creation charges input bytes; multiplication
charges both original logical input payload sizes and checks the caller's bit
and output budgets independently. Explicit close/context management releases
the handle, finalization is a backup; operands from different engine instances
are rejected. Ordered locks protect both handles against concurrent close.
No serialization, copying or untrusted native handles are supported. Result
scratch allocation and physical RAM limits remain distinct. The local native
excerpt passed 684 prepared-scalar cases (including exact results and rejections);
full Python wrapper/ownership coverage is in CI. No prepared speedup is claimed
until matched timing includes preparation and repeated execution.

### Rotated Python-to-native ABI pilot

[Benchmark script](../benchmarks/scalar_multiplication.py) and
[raw median results](scalar-multiplication-rotated.csv). Seven randomized
route-order trials per width, deterministic signed operands; all initial and
last timed outputs checked against Python multiplication. Iterations were
calibrated per route; setup-inclusive prepared timing starts from already
encoded bytes and includes both handle creations, multiplication and frees.
Scalar packing-inclusive timing starts from Python integers. All native routes
include ctypes and Python result decoding but omit the additional NativeEngine
policy/locking wrapper. Local isolated libraries, same compiler/host as above;
FLINT was unavailable, so no FLINT results. Full-library reproduction:

```bash
python benchmarks/scalar_multiplication.py --baseline /path/to/old/libaxiom_gtc_native.so --candidate /path/to/new/libaxiom_gtc_native.so
```

At 1,048,576 bits, observed medians were 117.58 ms Python, 6.15 ms scalar
packing-inclusive, and 5.14 ms prepared reuse (setup-inclusive 7.00 ms).
At 64 bits, Python was 130 ns vs 3,161 ns scalar packing-inclusive.
At 2,048 bits the old binary dot was 5,692 ns vs 3,904 ns new,
while the new scalar prepacked route was 3,197 ns. Prepared reuse did not
consistently beat scalar prepacked (e.g. 512, 16,384, 65,536 bits), and
occasional setup-inclusive wins over reuse indicate timing noise. Do not
derive universal thresholds from this run. GMP chooses basecase, Karatsuba,
Toom and FFT according to its own tuned configuration; no hand-forced
switch or theoretical-algorithm implementation is claimed.

## Word and bounded limb acceleration, square specialization

Baseline: `78c702192e27cd1d081bece7a3760d26b95b12bd`. Use bounded
aligned stack buffers (eight limbs per input) with GMP's tuned mpn_mul
or mpn_sqr on little-endian no-nail builds. The scalar word-size path
uses unaligned-safe memcpy and nonzero bit scans. Equal magnitudes
use GMP squaring even when signs differ. Larger unrelated magnitudes
retain the prior mpz multiplication. All input, exact product and
publication bounds are unchanged. The portable import macro disables
the limb path; the word path retains its endian-aware fallback.

Local isolated source excerpts: 5,776 independent Python-oracle cases
per baseline, candidate and portable build (17,328 executions), including
signed squares, unbalanced widths, zero, 1, bit bounds and output
atomicity, through million-bit operands. The initial wider 32-limb
candidate was narrowed after noisy medium-width regressions.

[Native A/B harness](../benchmarks/scalar_native_limb_ab.cpp),
[39 paired median cases](scalar-native-limb-ab.csv): eight seeded
operands per case, nine randomized A/B order rounds, same shared host,
prepared binary input, binary output, no Python API overhead.
64/128/256/512-bit random products improved 2.96/2.18/2.06/1.48x;
all 13 square medians improved (up to 2.70x). At 1,048,576 bits
squaring improved 3.63 to 2.47 ms. Unrelated large products did not
improve consistently (random 1,024 bits 0.89x, 65,536 bits 0.92x);
some asymmetric medians also regressed. Shared-host noise and few
large repetitions limit conclusions. Not a new multiplication theorem,
full API comparison, or claim to beat GMP; full-library CI required.

## Single-call scalar transport limits and opt-in Python/native dispatch

Optional limited ABI symbols apply the caller's input/output byte limits
inside the native call and restore thread-local state on success or
failure. Matrix planner limits are not configured for scalar calls.
The existing ABI-10 symbols remain available; old libraries use a
scalar-specific input-limit exchange instead of the matrix planner
exchange. The same object used twice is packed once when the limited
symbol supports aliasing read-only inputs. Prepared operands also use
the limited symbols when available.

```python
# Explicitly choose a caller-calibrated crossover:
result = engine.multiply_integer_adaptive(a,b,python_max_bits=1024)
```

The Python route checks identical logical signed-binary input/output
budgets and actual result width. Larger inputs use the native path
without retrying failures. No global default threshold or automatic
fallback is introduced. Python's raw multiplication itself remains
faster for very small trusted ints; the additional checks enforce the
AXIOM contract.

An isolated wrapper/ABI pilot used the same optimized native kernel
for old and new wrapper methods, seven randomized route-order
rounds, independent Python exact-result checks. The adaptive arm
used an illustrative 1,024-bit threshold. The 10,209 local checks
covered old/new/adaptive exact and budget outcomes, native prepared
symbols and TLS restoration; full public-wrapper tests run in CI.
[Raw pilot medians](scalar-wrapper-isolated.csv). Random 64–1,024-bit
products showed 1.47–1.67x faster bounded native calls and
4.47–9.76x faster adaptive calls vs the old bounded wrapper.
Large products remained dominated by GMP, with noisy mixed results.
These are isolated wrapper measurements, not full checkout or
portable crossover evidence. Repeat the public API benchmark with
both complete checkouts before adopting a default threshold.

## Fused multi-factor product tree

```python
result = engine.product_integers(values, max_bits=2**21)
```

One native call, each nonzero factor imported at most once, no intermediate
Python conversion. Recursively split by factor count with sequential leaves
of at most eight factors. Machine-word leaves use GMP's mpz_mul_ui; signs
are accumulated separately. Empty product is 1, zero short-circuits only
after validating *all* factors. The API admits at most 100,000 factors and
checks each input and exact final result against max_bits, independently
of logical binary input/output byte limits. The lower bound
1+sum(bit_length(abs(x))-1) for nonzero factors is saturated and checked
before multiplication. A possible over-limit product may use up to
count-1 extra bits before exact rejection. No physical RAM claim; no
partial output on failure. Skewed factor widths may warrant weighted
planning; this tree is balanced by count, not claimed optimal.

Local isolated source pilot: 5,877 total Python-oracle and rejection
checks across balanced, sequential-control and portable-import builds.
Same shared host and compiler as previous local pilot. Twelve workloads,
five randomized route-order trials, seeded signed operands, checked
every initial and final timed result against math.prod. The old native
fold repeatedly called the limited scalar ABI, packed its intermediate
and decoded the result on each iteration. Tree packing-inclusive builds
the signed bytes and ctypes pointer/size arrays but excludes NativeEngine's
additional policy checks; prepacked excludes these input conversions.
All routes include result decoding; math.prod is unbounded raw Python.
The sequential control is the same product API with
-DGTC_PRODUCT_SEQUENTIAL (diagnostic only). 
[Measured results](scalar-product-tree-isolated.csv).
For 8192 32-bit factors: 335.46 ms old fold, 7.86 ms tree including
packing, 1.75 ms prepacked tree vs 15.03 ms prepacked sequential.
For 1024 1024-bit factors: 224.72 ms old fold, 8.67 ms packing-inclusive
tree, 8.19 ms prepacked tree vs 108.15 ms sequential. The two 16-factor
small-width cases favor raw math.prod; their prepacked sequential native
medians were also slightly lower. No automatic dispatch or claim to
outperform direct GMP or the theoretical sub-n-log-n algorithm.
Full checkout/CI, independent holdouts, mixed-width and physical
resource measurement remain required.

## Adaptive weighted trees and opt-in bounded parallelism

Baseline: `599057cf4ade85747d95e27822db323952072112`.
The original count-balanced route is retained for small and approximately
balanced inputs. Validation gathers magnitude bytes per half, the largest
magnitude, and unit count. Weighted planning is selected if a quarter of
the factors are units, a magnitude exceeds a quarter of total nonunit
bytes, or one half has less than a quarter of those bytes. The weighted
tree drops magnitude-one factors after sign validation, uses prefix byte
weights to move markedly uneven splits toward half the weight, and packs
multiple machine-word factors into a single word when overflow-free.
This is a heuristic, not an optimal scheduling theorem.

```python
result = engine.product_integers(values, max_bits=2**23, workers=4)
```

The optional ABI symbol admits 1..4 workers per call, including caller.
Parallel weighted splitting is considered for total nonunit magnitudes
of at least 32768 bytes, forks only when both subtrees have at least
16384 bytes, and partitions the available worker budget. Subtrees own
their GMP objects and read immutable inputs; all tasks join before
result publication. Default remains one worker. Concurrent calls can
collectively exceed four threads, and byte budgets do not limit physical
GMP scratch, thread stacks, or CPU time. No changes to existing scalar
or dot contracts. The diagnostic sequential macro still forces the
original sequential computation.

Local same-host isolated source A/B: GCC 14.2, GMP, AMD EPYC 9V74,
container quota of four CPU equivalents. The single-worker trial
compared original count tree to adaptive weighted tree, 24 seeded
workloads, seven randomized arm-order rounds, prepacked inputs and
Python result decoding, Python math.prod oracle. The pilot showed
improvements across all six clustered and single-heavy cases,
up to 2.245x; uniform cases ranged from 0.951x to 1.092x (noise
and validation overhead remain). Unit-heavy gains were 1.186–1.811x.
[Raw paired medians](scalar-product-weighted.csv).

Separate parallel pilot on the new implementation: eight workloads,
seven randomized route-order rounds, prepacked inputs with Python
result decoding, independent balanced Python product oracle. Four
workers improved the four approximately four-million-bit cases by
1.408–1.783x; two workers beat four for the million-bit uniform case.
The single-heavy case regressed with either parallel setting. Large
cases have only one iteration per round. Do not select worker count
automatically from these diagnostics. [Raw parallel medians](scalar-product-parallel.csv).

Final native and portable excerpts plus baseline passed 5877 regression
and admission checks; the parallel pilot passed 96 additional checks
including worker limits and exact results across 1..4 workers. These
are local excerpt tests, not full CI. The weighted A/B was measured
before adding parallel dispatch; the parallel pilot uses the subsequent
implementation. Full API, independent workload and RSS/energy
evaluation remain open. No new asymptotic multiplication algorithm.

## Packed signed-64-bit product route

```python
from array import array
# The typed-array route creates one immutable, little-endian byte string.
packed = engine.prepare_product_i64(array('q', values))
result = engine.product_i64(packed)
```

The optional ABI consumes exactly eight bytes per signed factor, without
per-factor pointers or lengths. It handles the full signed int64 range
including INT64_MIN without signed overflow. All factor widths are
validated before returning zero; signs are accumulated separately.
Unsigned magnitudes are combined into checked uint64 words until the
next multiplication would overflow; a balanced GMP tree combines those
words, with leaves of up to 16. The output is still arbitrary precision,
with the existing configurable scalar bit and output ceilings. Input
budgets charge eight actual bytes per factor, which can be more than
the variable-width format for small values. The one-worker packed route
is explicitly selected; general variable-width and parallel paths are
unchanged. Immutable bytes may be reused without repacking; native
grouping/scratch is reconstructed per call, not a persistent workspace.

Local isolated native/portable builds: 4,490 Python-oracle and
rejection checks across 500 seeded input sets, including int64 extrema,
zero, exact result/factor bounds, truncated or inconsistent lengths,
input/output budgets and atomic publication. Both excerpts compiled
with GCC 14.2 -O3 -Wall -Wextra -Wpedantic -Werror.

[Raw paired pilot](scalar-product-i64-isolated.csv): 12 workloads,
seven randomized route-order rounds, same shared host as prior pilot.
Baseline packing-inclusive creates one signed magnitude byte string
per factor and ctypes pointer/length arrays; packed preparation uses
array('q', values).tobytes() (already valid exact int64 benchmark
inputs), not the strict generic-iterable public method. Both include
native calls and Python result decoding; neither includes full public
wrapper validation. At 8192 three-bit factors, 4.60 ms vs 0.169 ms
(27.24x), and prepacked 177.07 vs 53.93 us (3.28x). All 12
packing-inclusive medians improved; prepacked 1024 32-bit factors
regressed (0.875x), and 1024 63-bit was near parity. Do not treat
these as universal speedups or a new multiplication theorem.
Full wrapper/CI and dedicated independent host calibration remain
required.

## Framed arbitrary-width packed products

```python
packed = engine.prepare_product_packed(values)
result = engine.product_packed(packed, workers=4)
```

This optional transport uses one immutable buffer of LE uint32 length
headers followed by canonical signed-magnitude records. Native validates
all framing, exact factor widths, signs and final product every call,
then uses the existing weighted/parallel product engine. Count, length,
worker, input and output limits are checked. Actual framed bytes
(including four-byte record headers) count against input limits, unlike
the pointer API which counts scalar payload only. No native handle or
scratch is retained, no automatic dispatch, no partial output. The
parser reconstructs temporary native pointer/length arrays; repeated
identical products should normally be cached by the caller if needed.

A separate local isolated pilot passed 5,366 Python-oracle and
rejection checks across 300 seeded input sets and native/portable
builds. [Nine paired median workloads](scalar-product-framed-isolated.csv),
seven randomized arm-order rounds, same shared host. Packing-inclusive
uses length-prefixed records built via join, not the strict public
prepare method. At 128 factors of 128 bits, 96.34 vs 62.62 us (1.54x);
unit-heavy 8192 factors, 4.87 vs 2.95 ms (1.65x). The 1024x1024-bit
packing-inclusive case was near parity (0.982x). Prepacked cases
have mixed results: e.g. zero case 0.565x due to parser overhead.
Expose reusable transport explicitly instead of replacing the pointer
path. Full public API, independent host and physical resource
comparisons remain open.

## Reusable packed-word workspace and exact power-of-two extraction

Baseline: `06c0e3a6da879c82cd873e9e7482ca227ed02965`.

```python
with engine.product_i64_workspace(max_factors=100000, max_bits=2**24) as ws:
    result1 = ws.product(packed1)
    result2 = ws.product(packed2)
```

This opt-in single-worker route retains a word vector, reusable GMP result
and operand objects, and a bounded pair of scratch objects per tree depth.
Out-of-place merges followed by swaps reuse limb allocations rather than
constructing a right operand at every internal node. Each nonzero unsigned
magnitude is factored as odd_part * 2**trailing_zero_count; accumulate
the exponents and shift the odd product once. The result is exact, with
sign tracked independently; the existing lower bound and actual output
checks are preserved, including all factors after zero and INT64_MIN.
The Python wrapper retains its output buffer and serializes execute/close.
Creation bounds factor count and maximum bit width, which may be narrowed
per execution. There are no retained input pointers or result memoization.
Logical bounds do not guarantee physical allocator/RSS limits; capacity
remains until explicit close or finalization and is not securely wiped.
The raw C ABI requires external synchronization and a valid owned handle.
Arbitrary-width and parallel workspaces remain future work.

Local isolated GCC 14.2 -O3 native and portable excerpts compiled with
-Wall -Wextra -Wpedantic -Werror. Each build passed 3,081 independent
checks (6,162 total): 512 input sets, including 500 random cases, 100000
unit/power-of-two factors, int64 extrema, exact bounds, output atomicity,
creation limits and reuse after errors, checked against a balanced Python
product oracle and old native route. Full public-wrapper CI is separate.

[Matched ABI pilot](scalar-product-workspace-isolated.csv): 16 workloads,
four distinct seeded input buffers per case, nine randomized arm-order
rounds, same optimized isolated shared library. Old packed-int64 vs
retained workspace vs create/execute/free workspace. All arms include
ctypes calls and Python result decoding, exclude input packing and public
wrapper policy; the reuse arm is warmed and does not memoize results.
At 8192 power-of-two factors: 1507.241 vs 64.866 us (23.236x); with
8192 even-heavy factors: 3630.317 vs 1159.645 us (3.131x).
Random cases ranged from 0.730x to 1.678x; 8192 three-bit factors
regressed to 0.746x and zero-heavy to 0.705x. Cold vs warm results
are mixed; the power-of-two extraction and scratch reuse were combined,
so do not attribute all gains to scratch retention alone. Large cases
have few repetitions. Keep the existing default path unchanged.
No universal speedup, full-library/RSS/energy evidence or new
asymptotic multiplication algorithm is claimed.

## Arbitrary-width reusable workspace

Baseline `8cb9e6e08057d2d119da693f8271df58b3aa4901`.

```python
with engine.product_packed_workspace(max_bits=2**24) as ws:
    result = ws.product(engine.prepare_product_packed(values))
```

The optional single-worker ABI parses and validates canonical framed
records directly, retaining offsets and reusable GMP scratch rather than
input pointers. It extracts low zero bytes before GMP import, accumulates
remaining low-bit shifts, omits powers of two from the multiplication tree,
groups odd machine-word factors when overflow-free, and performs one final
exact left shift. The depth-bounded count tree uses reusable out-of-place
merge objects with swaps. It does not cache products. Factor, result, input
and output ceilings are unchanged. Every factor is validated even after
zero or a saturated lower bound. Python serializes execute/close and accepts
only prepared immutable records (no user iteration under the lock).
No secure erasure, physical allocator quota, or parallel workspace claim.

Local isolated native and portable excerpts compiled with GCC C++17
-O3 -Wall -Wextra -Wpedantic -Werror. 4,177 checks each, 8,354 total,
against an independent balanced Python product and the previous packed
route: 511 sets including 500 seeded random sets, 100000 factors,
malformed framing, zero, signed values, exact bit limits, invalid creation
limits, byte limits and atomic failure. Full public-wrapper CI separate.

[Paired pilot](scalar-product-wide-workspace.csv): 14 workloads, four
different buffers each, seven randomized arm-order rounds, prepacked
inputs and Python result decoding, isolated shared library. Warm workspace
vs existing packed single worker vs cold create/execute/free. At 256
4096-bit powers of two: 3.833 ms vs 0.107 ms (35.859x); at 1024
1024-bit even-heavy factors: 8.892 vs 1.294 ms (6.871x). Random
128-bit cases improved 1.111–1.282x; larger random and mixed cases
regressed to 0.895–0.972x. Results are workload-dependent; large
cases have one iteration per round. Keep existing weighted/parallel
API as default. The baseline excerpt uses the identical framed tree
as the preceding branch; not a complete checkout or full Python API
benchmark. No independent FLINT comparison, RSS/energy measurement,
or new asymptotic algorithm. Local reproduction code accompanies the pilot; full-library regression tests are in tests/test_scalar_multiply.py.

Workspace lifecycle hardening: int64 iterable preparation now occurs outside
its execution lock and lifetime is rechecked immediately before calling C.
A user iterator that closes the workspace cannot pass a stale handle; nested
products during preparation remain independent. Regression tests cover both.

## Exact repeated-factor grouping (opt-in)

Baseline `50f3ef94b8cf81054a250a52151bd9ea515446b0`.

```python
with engine.product_packed_workspace(max_bits=2**24) as ws:
    result = ws.product(packed, group_repeated=True)
```

Adjacent runs are compressed during parsing. Remaining descriptors are
sorted by trimmed byte width, residual bit shift and exact byte comparison;
identical descriptors are merged into multiplicities. This deliberately
does not identify every equivalent odd factor with different residual
shifts, but never merges unequal ones. Signs and low zero bits are accounted
for before grouping. Compute each distinct odd component with GMP
`mpz_pow_ui`, and merge using prefix weights (trimmed bytes times
multiplicity). Limit weighted splits to 16 levels, then count-balance;
34 scratch slots bound recursion for at most 100,000 factors. No hash
collision assumption, approximate equality, or result cache. Every
original factor and byte remains charged and validated, including after
zero. Reuse the same handle, preserve exact output admission and atomic
failure, and retain the original arithmetic route as default. The
grouped route is single-worker and may allocate extra sorting/weight
scratch. No global memory/CPU quota or secure erasure claim.

Local final isolated GCC C++17 -O3 -Wall -Wextra -Wpedantic -Werror
baseline, grouped native/portable and original-route native/portable
all passed 5,742 checks each (4,177 preceding regression checks plus
1,565 repeated-input/sign/shift/limit/reuse checks): 28,710 executions,
not distinct cases. Independent Python balanced product oracle.
[16 matched workloads](scalar-product-grouped-isolated.csv): four
distinct seeded buffers per workload, nine randomized A/B order rounds,
warm workspace, prepacked inputs, ctypes calls plus Python result decode.
At 1,024 repeated 1,024-bit factors: 8.090 ms vs 2.167 ms (3.734x);
256 repeated 4,096-bit factors: 7.902 vs 2.155 ms (3.668x).
Alternating two factors: 1.454x; skewed repeated/random: 1.193x.
Short-run 8/32 cases improved 1.145/1.183x. Random small inputs
regressed to 0.429x; zero-heavy case to 0.744x. Some timings have
only one iteration per round, and the shared host is noisy. Do not
enable globally. The rejected adjacent-only prototype showed mixed
short-run and skewed performance; the sorted weighted version is
the opt-in implementation. Full public API and CI separate; no
new asymptotic single-product algorithm or independent FLINT comparison.

## Bounded structure-aware dispatch (opt-in)

Baseline `1d16c06e5378b86e4b4abe1135610232302f42cc`.

```python
with engine.product_packed_workspace(max_bits=2**24) as ws:
    result = ws.product(packed, adaptive=True)
```

All original factors are validated once, before route selection. Sample
four evenly spaced blocks of eight adjacent nontrivial descriptors when
there are at least 64 descriptors and either 256 or more descriptors or
an odd-product lower bound of at least 64 bits per descriptor. Use at
most 32 fingerprints combining up to eight bytes at each end, width
and residual shift. Sort the sample and count duplicate fingerprints;
select grouping at eight duplicate observations for wider inputs or 24
for narrow inputs. The thresholds are heuristics, not universal crossover
claims. If selected, compress exact adjacent runs, sort and merge exact
descriptors, and compute the same grouped weighted product. Fingerprints
are solely a routing hint and may collide or miss repetitions; no
mathematical equality is inferred from them. Ordinary and explicitly
grouped routes remain available; adaptive is mutually exclusive with
explicit grouping and remains opt-in. Single worker. No input limit
changes or retry after failure. Regression tests include deliberately
colliding fingerprints, boundary counts, atomic failure and TLS.

Isolated GCC C++17 -O3 native and portable builds passed 5,742 checks
each (11,484 executions, not distinct cases), comprising the prior
4,177 regression and 1,565 repeated-input checks with independent Python
exact oracle. The full public API and collision controls are separately
covered by new repository tests.
[Matched 16-workload pilot](scalar-product-adaptive-isolated.csv):
three modes in one candidate library, same host, four seeded buffers per
case, nine randomized route-order rounds, prepacked inputs, ctypes and
Python result decoding, warmed independent workspaces. Repeated
1024x1024-bit products: 8.917 ms ordinary, 2.253 ms grouped, 2.260 ms
adaptive (3.947x ordinary); alternating 1.370x ordinary; shifted 2.723x.
Random 128x32-bit: 6.644/20.121/7.722 us respectively; adaptive
2.606x grouped but 0.860x ordinary. The small random and power-of-two
cases retain overhead/noise. The sample may miss localized repetitions
or overpredict grouping; no automatic global default, no guarantee of
matching the fastest route. Large workloads have only one iteration per
round. Full checkout CI and independent holdout/resource benchmarks
remain required.

## Explicit compressed factor/exponent transport

Baseline `f32eb7859e85430e61a8f160bdef2f727afa48c0`.

```python
packed = engine.prepare_product_powers([(3, 8192), (-5, 2)])
with engine.product_packed_workspace(max_bits=2**24) as ws:
    result = ws.product_powers(packed)
```

Each record encodes a LE32 payload length, LE32 positive multiplicity,
and a canonical signed magnitude. Sum of multiplicities (not just
record count) is bounded by the workspace's factor ceiling. Actual
encoded bytes, including both headers, count against the input budget.
All bases and multiplicities are validated even after zero. Saturating
lower bound uses 1+sum(e*(bit_length(abs(base))-1)); powers of two
and sign parity are handled separately. Native reuses the existing
weighted grouped tree without sorting or expansion. Duplicate records
are allowed but not merged. Scratch and output buffers remain owned
by the single-worker workspace. Python sizes output from the requested
bit ceiling, so use a tight ceiling when possible. The new route is
explicit and does not change ordinary/grouped/adaptive defaults.
No physical allocation or CPU quota claim.

Local isolated source excerpts built with GCC C++17 -O3 -Wall -Wextra
-Wpedantic -Werror, native and portable import. Each passed 2,540
exactness/rejection checks (5,080 executions) against independent Python
pow and balanced product, including 500 seeded random record sets,
100,000 expanded factors, malformed framing, zero multiplicity, invalid
sign/magnitude after zero, count/bit/byte limits and reuse after errors.
Full public-wrapper CI separate.

[12 matched workloads](scalar-product-powers-isolated.csv): prepacked
expanded grouped route vs explicit compressed powers in the same
candidate library, four seeded buffers per workload, nine randomized
arm-order rounds, ctypes plus Python decoding. No input packing or
full public wrapper in timed region. Unit-only 100,000-factor case:
600000 to 10 bytes and 662.084 to 2.879 us (229.94x). This is a
validation/transport result, not a general arithmetic speedup.
8192 repeated 3-bit factors: 4.654x; 1024 repeated 1024-bit factors:
1.197x. The repeated 128-bit case regressed to 0.598x, and the 32-record
case to 0.854x. Unique inputs add four bytes per record and may be
larger than ordinary framing. Large cases have few iterations;
shared-host variation is significant. No general multiplication
complexity improvement or claim to outperform GMP itself.

## Sparse binary scalar multiplication (opt-in)

Baseline `3c2947563e6511b912422d2721e40e8c326062ca`.

```python
result = engine.multiply_integer(a,b,sparse=True)
```

Unlike product-chain optimizations, this accelerates a single pair of
large integers with a low Hamming weight (number of set bits). For two
nonzero magnitudes of at least 4096 bits, the optional route scans up to
4, 8, or 16 set-bit positions (minimum operand widths 4096, 16384, 65536
respectively). Scans stop at the first excess set bit. If the first
operand fails, try the other. When a sparse operand qualifies, compute
the sum of shifted copies of the other magnitude. Otherwise use ordinary
GMP multiplication (including equal-magnitude squaring). Small operands
keep the existing paths. Exact canonical sign handling, input/output
budgets, product bit admission and atomic publication are unchanged.
The default scalar route is compiled separately without the probe.
No retry after error; no floating point or approximate arithmetic.

Local isolated candidate and portable-import builds (portable also
disables native int128), GCC 14.2 C++17 -O3 -Wall -Wextra -Wpedantic
-Werror. 9,948 checks per build (19,896 executions; 994 input pairs
per build, both routes, five admission controls, malformed records).
Python integer oracle through 1,048,576-bit operands, signs, operand
order, exact capacity, input/output rejection and output atomicity.
Full repository CI separate.

[42 paired median cases](scalar-sparse-isolated.csv): four seeded pairs
per case, equal full operand widths, first operand has exactly k set
bits (k=0 means random full-width, not zero), second random full-width.
Seven randomized A/B order rounds, prepacked inputs, ctypes calls and
output publication (not Python decoding or full public wrapper).
At 1,048,576 bits, one set bit: 5029.57 vs 54.364 us (92.517x);
two: 4094.624 vs 80.029 us (51.164x); sixteen: 3480.971 vs
441.098 us (7.892x). Dense case 3780.963 vs 3893.173 us (0.971x).
At 65536 bits, four set bits: 126.995 vs 9.104 us (13.95x).
Some nonqualifying cases regress or show noise, and the largest
cases have a single call per round. Thresholds are illustrative,
not calibrated across machines. The benchmark compares the old
native ABI route, not a bespoke sparse GMP implementation or a
different multiplication theorem. Retain opt-in; independent holdouts,
physical resources and full API benchmarks remain open.

## Signed binary-run scalar multiplication (opt-in)

Baseline `538f58dfd631eece9dc29b0c93ccab9bcbcbddd3`.

```python
result = engine.multiply_integer(a,b,signed_sparse=True)
```

A consecutive run of ones on bit positions [l,h) equals 2**h-2**l.
A singleton uses one positive term. The optional route uses GMP scan1
and scan0 to collect at most 4/8/16 signed terms for minimum operand
widths 4096/16384/65536 respectively, stopping immediately when the
term budget is exceeded. Inspect the other operand with a strictly
smaller term budget if the first qualifies; otherwise use the full
budget. The chosen representation is exact, with the highest term
always positive. Evaluate in descending bit order using Horner shifts
and addition/subtraction of the other magnitude. The singleton is a
direct shift; no full-width initial copy. This is run compression,
not a globally minimum signed-digit representation. Dense fallback
uses GMP (including squaring). Small operands retain existing paths.
Nonzero signed-run terms can introduce a high bit one above the
original highest bit; existing final result admission and atomic
publication still apply. No constant-time or physical memory claim.
Both earlier routes remain available; signed_sparse and sparse are
mutually exclusive.

Local isolated native and portable excerpts (portable import and
int128 disabled), GCC 14.2 C++17 -O3 -Wall -Wextra -Wpedantic -Werror.
7,239 independent checks per build (14,478 executions; 1,447 pairs
each, five admission controls plus malformed inputs). Independent
Python product oracle; runs, sign, both operand orders, dense
fallback, width/term boundaries, asymmetric widths, up to 1,048,576
bits, output/input capacity and atomic rejection. Full public API
CI separate.

[30 matched workloads](scalar-signed-sparse-isolated.csv): three
routes in one isolated candidate library, four seeded signed pairs
per case (both operand orders), nine randomized route-order rounds,
per-arm calibrated repetitions (at least three), prepacked inputs
and native publication, no Python packing/decoding or full API cost.
At 1,048,576 bits, all-ones magnitude times random: 3,737.172 us
ordinary sparse vs 50.133 us signed (74.546x); four long runs:
4,206.041 vs 153.091 us (27.474x). Near-power single run:
4,685.156 vs 134.103 us (34.937x). Single-set-bit case 44.103 vs
42.603 us; random 3,858.084 vs 3,820.606 us. Smaller random and
existing sparse cases show mixed results, including 0.925x vs
prior sparse at 4096-bit single-set-bit. Shared-host timings
and few slow-arm repetitions limit generalization. Keep explicit
opt-in; no claim to accelerate arbitrary dense multiplication or
implement a new sub-n-log-n multiplication theorem.

## Bounded signed sparse-by-sparse convolution

Opt-in `engine.multiply_integer(a,b,convolution=True)`. Baseline
`0e24e211135c57841baf9a5fc1f8a22941b3df46`.
For minimum width 16384 bits, both signed-run representations must have
at least four terms and at most 128 pair products. Multiply signed terms
by adding their exponents, accumulate positive and negative bitsets
separately with exact binary carry, subtract once. Reserve up to
ab+bb+8 bits per accumulator. Otherwise use the existing signed-run
or GMP route. Default unchanged. No general NAF minimization yet.
Signed-term count and width limits are heuristic, not universal crossovers.
Local isolated native/portable builds passed 7739 checks each (15478
executions, 1547 input pairs per build, five admission controls and
malformed records). Includes sparse-by-sparse, duplicate exponents,
both signs and orders, exact Python oracle, atomic rejection.
[30 paired medians](scalar-convolution-isolated.csv): four seeded pairs,
nine randomized arm-order rounds, prepacked ctypes ABI including output
publication, excluding decoding and full wrapper. Eight-set-bit pairs
at 1048576 bits: 294.431 vs 56.440 us, 5.217x over signed-run route.
Four runs: 1.688x. All-ones and singleton fallback cases can regress
due to probing overhead; retain explicit opt-in. Random million-bit
case near parity (1.030x). Shared host, no independent resource or
full public API measurements. Not a new general multiplication theorem.

## Bounded non-adjacent signed digits and single-pass dispatch

Baseline `55d9397f4b61e44ae4dcf40383d639ae2bcb3133`.
The existing convolution=True route now uses non-adjacent form (NAF).
At the next effective odd bit i, emit -1 when bit i+1 is set,
otherwise +1. With -1, carry through consecutive ones to the next
zero bit; with +1, skip the following zero and seek the next one.
The input magnitude is never modified. The standard NAF recurrence
is evaluated through GMP bit scans, not bit-by-bit shifts of the
whole operand. Abort at the existing 4/8/16 term budget. This is
especially useful when runs are separated by a single missing bit,
where independent run encoding spends more terms. Each operand
is scanned at most once; retain the detected terms for convolution
or Horner fallback. Skip the second scan for a singleton first
operand, and restrict its term budget when convolution is not
eligible. Convolution gates and output checks remain unchanged;
the ordinary, sparse=True and signed_sparse=True routes retain
their previous arithmetic. No new public flag or ABI change.

Local isolated GCC C++17 -O3 -Wall -Wextra -Wpedantic -Werror
native and portable-import builds (portable int128 disabled).
Each passed 7739 preceding regression checks and 2748 targeted
checks (1024 short patterns lifted above 16384 bits and 350
structured pairs including missing bits, carry chains, both signs,
dense counterparts and exact bit ceilings). Total 20974 executions
across builds, independent Python product oracle and atomic output
checks. Not distinct tests; full repository CI is separate.

[45 matched median cases](scalar-naf-isolated.csv): previous
convolution and candidate isolated libraries, four seeded signed
pairs per case, nine randomized A/B order rounds, separately
calibrated repetitions (at least three), prepacked ctypes ABI
including output publication but excluding decoding and full
wrapper. At 262144 bits, two operands with 12 missing bits:
1336.186 to 150.529 us (8.877x). At 1048576 bits, 12 missing bits:
3891.398 to 468.313 us (8.309x); six missing bits: 423.375 to
66.102 us (6.405x). Six missing bits times dense: 1.803x at 1M.
Single-set-bit fallback at 1M: 66.769 to 50.864 us (1.313x).
Random and existing sparse cases mixed; 4096-bit mixed case
0.783x and 262144-bit eight-set-bit 0.822x. Shared-host noise,
small slow-arm repetition counts and structured synthetic inputs
limit generalization. Keep convolution opt-in. No proof of a
general dense multiplication speedup or sub-n-log-n algorithm.

## Compressed signed-digit operands

Baseline `667123c9473e42010f1772606988a23d2537d441`.

```python
a = engine.prepare_signed_terms([(0, -1), (1048576, 1)])
b = engine.prepare_signed_terms([(0, 1), (1048574, 1)])
result = engine.multiply_signed_packed(a, b, max_bits=2**24)
```

Known NAF structures can be supplied directly rather than expanded and
rescanned. One global sign byte, followed by at most 16 five-byte
records (LE32 exponent and digit sign). Strictly increasing nonadjacent
exponents, highest digit positive, zero is a single zero byte. Each
operand is at most 81 bytes. Exact operand bit length is determined
from the highest exponent and sign of the second highest digit:
nonadjacency ensures lower digits cannot reverse that sign. Both
operands are validated even after zero. The same 2**24 operand/result
bit ceiling and scoped actual-byte budgets apply; no physical allocation
quota is implied. Accumulate at most 256 signed term pairs with exact
binary carry, subtract once if necessary, and publish canonical dense
signed magnitude. No dense operand construction, import or sparsity
scan. This is a separate explicit API, not an automatic conversion
from arbitrary dense integers. Output is still materialized and decoded.

Isolated GCC C++17 -O3 -Wall -Wextra -Wpedantic -Werror native and
portable-import builds (portable int128 disabled), each 4300 successful
checks, 8600 total executions. Per build: 466 seeded pairs with
seven checks each (including existing convolution differential,
reversed operands, exact bit/byte limits and atomic failure),
1024 exhaustive short NAF patterns, 11 malformed inputs and three
boundary cases including the 2**24-bit maximum. Independent Python
product oracle. Full repository CI separate.

[25 paired workload medians](scalar-compressed-naf-isolated.csv):
four seeded signed pairs, seven randomized arm-order rounds,
separately calibrated repetitions, prepacked ctypes ABI including
dense output publication, not Python packing/decoding or complete
API. Width column is highest exponent + 1 (actual bit length can be
one smaller). At 65536 bits, 16 terms per operand: 109.208 vs 4.810
us (22.705x); at 1048576 bits, 16 terms: 287.762 vs 31.353 us (9.178x).
Million-bit single-term inputs: 262146 combined dense bytes vs 12
compressed bytes, 27.352 vs 8.678 us (3.152x). 4096-bit 16-term
case regressed to 0.966x; keep explicit rather than replace ordinary
multiplication. Larger improvements partly reflect bypassing the
previous 128-pair convolution gate; the new route guarantees known
sparse input and permits 256 pairs. Shared-host measurements and small
slow-arm repetitions limit generalization. No new asymptotic dense
integer multiplication theorem. Native compressed output and full
public API/resource comparisons remain open.

## Integrated sparse arithmetic and parallel workspaces

Baseline b477940462aecd75b47ac76ab5230abb8cc95001.

```python
from axiom_gtc import signed_to_int
with engine.sparse_arithmetic_workspace() as ws:
    a = ws.prepare_signed([(0, 1), (1000000, 1)])
    compressed = ws.product_signed([a] * 8, max_bits=2**24)
    exact = signed_to_int(compressed)  # optional, explicit dense conversion
    p = ws.prepare_polynomial([(0, 3), (1000000, -2)])
    q = ws.prepare_polynomial([(2, 5), (9, 7)])
    coefficients = ws.multiply_polynomial(p, q, workers=4)
with engine.product_packed_workspace(max_bits=2**24) as ws:
    exact = ws.product(packed, adaptive=True, workers=4)
```

Sparse integer convolution sorts exponent/coefficient events, reduces
duplicate positions, then normalizes to canonical NAF using local parity
and signed carry. Zero gaps are skipped rather than materialized. Output
and intermediates remain compressed, at most 256 terms each, encoded in
the same sign+five-byte record format (the previous dense-output API
still accepts only 16 input terms). Up to 65536 pairs per product and
1000000 cumulative pairs per chain, 100000 factors, 2**24 bits per
operand/intermediate/result. If any limit fails, reject atomically;
no automatic expansion. Empty product is one, zero validates all
factors first. Polynomial mode accepts sorted distinct degrees up to
2**24, at most 256 nonzero signed int16 coefficients, and returns
sorted degree/int64 pairs with zero coefficients omitted. The largest
sum of 65536 int16 products fits int64. Output degrees may reach 2**25.
It is an exact bounded univariate kernel, not arbitrary coefficient
size or sparse polynomial chain closure.

Reusable event buffers; optional workers 1..4 with per-lane sorting,
reduction and k-way merge (16384-pair threshold). Wide GMP workspace
adaptive route supports reusable lazy worker scratch, weighted partitions,
minimum 65536 total encoded odd bytes and 16384 per partition, join
before merge/publication. No persistent thread pool; Python serializes
calls and close. Logical bounds not RSS quotas, no secure erasure.
Existing defaults and opt-in modes unchanged.

Isolated GCC C++17 -O3 -Wall -Wextra -Wpedantic -Werror native and
portable-import builds passed 5838 sparse and 111 wide checks per
build (11898 total executions). Independent Python integer/NAF and
polynomial oracles, exhaustive -32..32 products, random signed inputs,
chain validation, term-cap rejection, byte/bit admission and worker
equivalence. Full repository CI separate.

[23 matched cases](scalar-sparse-result-isolated.csv): previous
compressed-input/dense-output scalar ABI vs new compressed-output
ABI, warmed owned scratch, prepacked inputs, output publication only,
no Python decode. Four-million-bit four-term case 103.553 vs 1.816 us
(57.011x), output 1048577 vs 81 bytes. Million-bit four-term 16.135x.
Small 4096-bit 16-term case 0.690x with output slightly larger.
Output representations differ: no assertion of equal-cost dense
materialization. Polynomial 256x256 four-worker vs one 1.506x;
64x64 below threshold near parity. [Wide matched cases](scalar-wide-parallel-isolated.csv)
1 vs 2 vs 4 workers, seven randomized single-call rounds:
4096x1024-bit 45.738 vs 27.324 ms (1.674x); grouped repeated
single-base workloads near parity. Shared-host timings, no full API
or independent memory/energy benchmark. Keep explicit worker selection.

### Compressed chain pilot

[Three structured chain cases](scalar-compressed-chain-isolated.csv) for
(2**shift+1)**factors, repeated old ordinary dense scalar ABI with each
intermediate copied to bytes vs one compressed native chain call. Both
include ABI and result copy, prepacked input; seven rotated median rounds,
Python oracle outside timing. At 8 factors and shift=1000000: 64.692 ms
vs 3.139 us (20611x), output 1000002 bytes vs 76 bytes. This is a
representation-preserving structured chain comparison, NOT a general
integer multiplication speedup or a comparison to the best possible
specialized dense exponentiation route. Explicit dense conversion not
timed. Full public API and independent calibration remain open.

Fourier research is tracked in [FOURIER_MULTIPLICATION_RESEARCH.md](FOURIER_MULTIPLICATION_RESEARCH.md).

### Stronger optimized baselines and dense conversion

[Six-arm comparison](scalar-chain-optimized-baselines.csv) includes the old
compressed-exponent GMP power route and old signed convolution chain with
dense intermediates, both returning Python integers. New compressed chain
alone returns bytes; the other new arms include dense decoding. Seven
randomized median rounds, prepacked inputs, Python oracle outside timing,
not full public policy wrappers. At eight factors, shift=1000000:
previous power 17.424 ms; previous convolution chain 2.152 ms; new
compressed 3.615 us (595x vs prior convolution, different output);
compressed plus borrow-aware dense decode 802.463 us (2.681x vs prior
convolution, equal dense result). The earlier Horner decoder took
3.717 ms; it has been replaced by a single bytearray filled using the
binary borrow recurrence, then one int.from_bytes. This preserves exact
admission and avoids repeated large Python shifts. Local exhaustive
-65536..65536 plus 70 random structured controls through 2**24 bits:
131143 successful independent decode checks. Performance is not a
universal claim; prior dense routes may win on other workloads.

## Hybrid exact integers and persistent worker lanes

Baseline b969e97a19157b0ed07123b98c08afd47a3a5fb0. The optional tagged
hybrid API (prepare_hybrid_signed, prepare_hybrid_integer, multiply_hybrid,
product_hybrid, hybrid_to_int) accepts NAF up to 4096 terms or canonical
dense signed magnitude. Native uses sparse convolution up to 1M pairs;
if the normalized result exceeds the term cap, is larger than dense, or
an input is dense, use exact GMP. No malformed input, bit or transport
rejection is retried. Output has a format tag and may be reused directly.
Balanced Python chain up to 1024 factors, 10M cumulative sparse pairs,
all original factors validated before zero; aggregate original bytes and
each intermediate transport must fit configured limits. No unbounded
arithmetic or implicit dense conversion on the older strict API.
Dense outputs remain dense in subsequent operations; automatic re-sparsification
is not implemented. Physical allocation quotas are not implied.

Wide adaptive and sparse workspaces now own lazy persistent worker lanes.
Threads start before tasks are published; all active lanes finish before
return, including exceptional paths. Worker count 1..4 including caller;
up to three previously started idle threads remain until close/free.
No process-global pool. Serialize execution and destruction; do not fork
a process with live threaded workspaces. Existing one-shot product tree
still uses its original worker strategy. Local isolated C++17 native and
portable builds passed 1506 hybrid + 5838 prior sparse checks each
(14688 total executions), including >256 terms, cap/density fallback,
mixed/dense inputs, malformed records, atomic rejection and worker
equivalence. Full repository CI separate.

## Arbitrary-precision multivariate polynomial arithmetic

```python
from axiom_gtc import SparsePolynomial
p = SparsePolynomial.from_terms(2, [((0,0), 2**1000), ((1000000,2), -7)])
q = SparsePolynomial.from_terms(2, [((0,0), 1), ((3,5), 2**2048)])
result = p.multiply(q)
```

Immutable sorted exponent tuples over Z, up to 16 variables; no int16
or int64 coefficient restriction. Explicit per-coefficient ceiling up
to 2**24 bits, exponent ceiling 2**31-1 per axis, 100000 terms, total
input coefficient widths <=2**27 bits, and bounded sparse pair/bit
work. Outputs are values in the same representation, usable as inputs.
Compact support may use mixed-radix Kronecker substitution: each axis
radix exceeds the largest summed exponent, preventing degree aliasing;
signed coefficients are packed into byte-aligned balanced integer
slots larger than twice the worst-case coefficient magnitude, multiplied
with Python's exact integer backend and recovered with signed carry.
No modular aliasing or floating-point error. Packed bit budget up to
2**24; otherwise sparse dictionary multiplication with 1M pair and
2**29 logical bit-work ceilings. Auto uses packing for >=256 pairs
when support fits and slots <= twice pair count. This is a conservative
heuristic, not a universal crossover. Explicit strategies available.
The old bounded native int16 polynomial workspace remains available.

600 local successful checks across 1..4 variables, 1..4096-bit
coefficients, independent dictionary oracle, cancellation/zero and
invalid inputs. Eight full Python method medians, seven rotated calls
per arm on preconstructed values, including validation, encoding,
arithmetic and result construction, [raw CSV](polynomial-packed-isolated.csv).
128 terms, 32-bit coefficients (univariate): 8502.565 vs 440.601 us
(19.298x); 512 terms, 32-bit coefficients (three variables):
159904.138 vs 9094.409 us (17.583x). Comparison is to this module's
dictionary path, not FLINT's polynomial implementation. All eight
compact-support pilot cases improved; huge sparse degrees take the
dictionary route. No physical quota or arbitrary ring claim.

### Persistent lane timing and lifecycle pilot

Standalone C++ pool stress: 500 varying-worker runs, exceptions
in each of four lanes and reuse after every failure (508 assertions).
Process thread count increased by three on warmed four-worker execution,
then returned to baseline on close. [12 matched cases](persistent-lanes-isolated.csv)
on isolated old/new native libraries with prepacked ABI, nine rotated
single-call rounds. 128-term polynomial, four workers: 730.038 to
598.453 us (1.220x). 256-term case 0.919x. 4096 factors of 1024 bits
with four workers: 28038.795 to 36379.756 us (0.771x); most large wide
cases near parity or slower. Below threshold the 64-term polynomial
does not spawn workers in either arm, so differences there are noise.
The last two wide rows are 1024 factors of 4096 bits; the first two
wide rows are 1024 factors of 1024 bits. Pool is a lifecycle feature,
not proof of general speedup. Worker selection remains opt-in.

## Full public API evidence harness

`benchmarks/direct_scalar.cpp` uses independent GMP mpz multiplication,
and optional FLINT fmpz multiplication (GMP import and FLINT conversion
included). `benchmarks/compare_scalar_backends.py` compares Python,
these adapters, the actual NativeEngine ordinary method and its
convolution mode, with the same signed integer operands and exact
dense Python integer output. Encode/import/execute/export/decode
are included; no claimed comparison to prepared-only GMP.
Fresh child per backend and case, randomized backend order,
seven median rounds with calibrated repetitions and exact oracle.
Reports wall and process CPU time, Linux process peak RSS before
and after timing (including inputs, imports and oracle), and
optional readable RAPL whole-domain energy counter. Energy is
not attributable to the process alone, can be unavailable, and
assumes at most one counter wrap per round. Never estimate missing
measurements. The separate scalar-evidence workflow builds the
full checkout with both GMP and FLINT and uploads JSONL records.
Independent dedicated-host validation, allocation profiling, and
prepared-native comparisons remain open; shared CI timing is a pilot.

The evidence job is also wired directly into the existing reference/native CI workflow so every exact head has an automated public API comparison; the standalone workflow remains available for manual dispatch.

## Hybrid recompression and mixed signed arithmetic

Baseline 3b605df08136483422968008bec8aeb160458fb2.
`multiply_hybrid(...,recompress=True)` and
`product_hybrid(...,recompress=True)` select the new optional ABI.
Import dense magnitudes once and use a bounded NAF probe (64 terms
maximum and only when encoding is no larger than dense). Both qualifying
operands use the sparse convolution path; one qualifying short operand
can use signed Horner with the other magnitude, otherwise GMP. A bounded
probe on a dense product can recover a reusable compressed result.
All original admission and publication rules hold; no retry after
rejection. Hybrid chains conservatively charge up to 64 terms per dense
operand for this route, even when probes fail. The old default remains.
The Python output buffer still reserves the dense upper bound, limited
by the configured output budget; reduced returned bytes do not imply
a corresponding peak-RSS reduction.

Native and portable isolated builds compiled with strict GCC C++17
flags. Each passed 1686 new checks and 5838 existing sparse regression
checks (15048 executions). Exact Python oracle, signed dense/sparse
inputs, both orders, mixed Horner, width and byte limits, atomic
rejection and malformed zero counterpart. [21 paired cases](scalar-hybrid-recompress-isolated.csv):
prepacked inputs, preallocated output, seven randomized arm-order
rounds, native ABI publication, no Python decode, same candidate
library with old and new symbols. One seeded pair per case.
Million-bit dense-encoded eight-term inputs: 3732.044 to 19.716 us
(189.286x), output 262146 to 322 bytes. Two single-bit inputs:
3369.416 to 16.771 us (200.903x), output 262146 to 7 bytes.
Mixed signed-run/dense case 115.892x with equal dense output.
Random million-bit case 0.972x; small and unit cases regress.
These are structure-specific improvements, not a dense multiplication
theorem or a full public API/physical memory benchmark.

## Affine support compression and optional native polynomial multiplication

For each axis subtract each input's minimum exponent, then divide both
translated supports by the gcd of their exponent differences. The
result lies on the same affine lattice: recover original exponents
by multiplying by the common stride and adding the summed origins.
Original maximum summed exponent is checked before normalization.
Mixed-radix encoding and signed coefficient admission remain exact.
This often makes huge-degree structured sparse polynomials packable
without allocating enormous arrays. Pass a NativeEngine instance as
native_engine=engine to use its existing exact scalar multiply for
the packed integer; default remains Python. Backend resource errors
propagate, without retry. Sparse dictionary route ignores the backend.
No unrestricted native polynomial coefficient engine claim.

640 independent checks (1..4 variables, 1..4096-bit coefficients,
offsets, common strides, signed coefficients, all strategies) using
the previous dictionary oracle. The native arm used an isolated
scalar ABI adapter with encode/decode; the actual NativeEngine
integration is tested separately in repository CI.
[Eight matched cases](polynomial-lattice-isolated.csv): seven rotated
full polynomial method calls per arm. Univariate 512 terms,
1024-bit coefficients: old 82097.447 us, normalized Python
86098.812 us, normalized native adapter 8771.985 us (9.359x).
Three-variable 512 terms, 32-bit coefficients, stride 100:
221961.969 to 13164.566 us (16.861x Python) or 11868.744 us
(18.701x native adapter). Compact small input overhead is visible;
the compact 3D Python case regressed to 0.771x. Shared-host pilot,
not independent FLINT polynomial comparison or full public native
API benchmark.

### Rejected reduced-lane scheduling experiment

The candidate changed only sparse_convolve's worker selection from
`workers=pairs<16384?1:std::min(workers,a.size());` to
`workers=pairs<16384?1:std::min({workers,a.size(),pairs/8192});`.
On isolated strict C++17 builds, prepacked native polynomial mode,
four requested workers, 13 randomized paired rounds of five calls
per arm, six support sizes and two exponent distributions, both
routes matched the independent dictionary oracle.
[12 matched cases](sparse-lane-threshold-isolated.csv): 128-term
clustered 0.813x, 144-term random 0.821x, 160-term clustered 0.886x.
At 192 and 256 terms both policies select four workers; differences
there are measurement variation, not scheduler gains. The proposal
is rejected: existing persistent lane policy retained. More
representative holdouts and scheduling calibration remain open.

## Exact-size owned outputs and native sparse polynomials

Hybrid output now has an optional owned-buffer ABI, selected automatically
by the current Python workspace when present. The native computation
allocates the actual chosen representation after output admission, once;
no retry or size-query recomputation. Caller copies the bytes and always
frees through the matching library function. On failure the output
pointer is null and written=0. Existing caller-buffer ABI preserved.
Old libraries retain the prior buffer policy. New hybrid calls drop
previous retained output scratch; native arithmetic scratch and dense
operands can still require memory. Exact output allocation is not RSS.

SparsePolynomial.multiply(..., strategy='sparse', native_engine=engine)
now uses a native GMP map of exponent tuples and arbitrary-precision
coefficients. The auto strategy also selects it when packing is not
eligible and a native engine is explicitly provided. Sorted canonical
binary input/output, exact mpz_addmul, cancellation, up to 16 variables,
100000 live map entries, 1M pairs, 2^29 estimated pair bit work,
2^24 coefficient bits and aggregate 2^27 coefficient bits per value.
The live-map cap can reject products with excessive intermediate support
even if final cancellation would fit. Native resource failures propagate;
no retry. The packed native route remains available for compact supports.

Local isolated strict C++17 normal and portable-import builds passed
1349 checks each (2698 total) against independent Python arithmetic:
owned success and null-on-rejection, zero, dense/sparse outputs, exact
limits, 1..16-variable polynomials and 8..4096-bit coefficients,
input/output, term and pair limits, malformed framing. Full public
wrapper CI separate. Dedicated-hardware resource measurements remain open.

### Output allocation and native polynomial pilot

[12 paired local cases](owned-native-polynomial-isolated.csv), seven
randomized arm-order rounds. Hybrid compares fresh caller buffer per call
against exact native allocation (both copy returned bytes, prepacked
inputs). Four-million-bit power-of-two product: 71.669 vs 60.723 us
(1.18x), requested output storage 1000002 vs 7 bytes. A warmed reused
caller buffer can avoid the allocation cost; this is not that comparison
or a peak RSS claim. Random million-bit case 0.956x. The native sparse
polynomial arm includes framing and Python decode, compared to direct
Python dictionary convolution on preconstructed dicts. Four-variable
128-term 4096-bit coefficient case 199165.560 vs 93276.021 us (2.135x);
small coefficient cases 0.513--0.943x. No forced native default.

### Optional host-specific scheduling calibration

`calibrate_sparse_workers(ws,rounds=7)` returns a validated immutable
profile and raw median evidence. `ws.multiply_polynomial_calibrated(a,b,profile)`
selects a lane count without online timing. Six synthetic classes,
equal-size 128/192/256-term int16 polynomials, clustered/spread supports;
separate seeded training and holdout inputs. Accept training winner
only if both medians improve on one lane by >=10%; unknown classes use
one. [Local isolated ABI pilot](sparse-worker-calibration-isolated.csv)
includes decode, seven randomized rounds and cross-worker equality,
not full public policy wrapper. Clustered held-out gains 1.486, 2.167,
2.215x; spread retained one lane. Not universal or independent host
calibration, no new default worker policy. Wide GMP calibration remains
open. Do not reuse profiles across different host conditions blindly.

Dedicated hardware validation protocol: [DEDICATED_HARDWARE_VALIDATION.md](DEDICATED_HARDWARE_VALIDATION.md). Neural arithmetic pilot and remaining acceptance gates: [NEURAL_ARITHMETIC_RESEARCH.md](NEURAL_ARITHMETIC_RESEARCH.md).
