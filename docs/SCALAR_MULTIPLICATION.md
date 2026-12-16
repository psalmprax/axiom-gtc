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
