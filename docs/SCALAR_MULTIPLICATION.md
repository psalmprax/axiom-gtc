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
