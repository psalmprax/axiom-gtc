# Opt-in verified rank-0/1/2 integer matrices

`discover_rank2_skeleton(A)` proposes a small pivot witness. The proposal is
not proof that A has rank at most two. `verify_rank2_skeleton(A, certificate)`
verifies every entry and the nonsingular pivot minor over exact Python integers.
Discovery, verification and preparation do not import NumPy. A nonempty
immutable tuple of integer rows is required, with at most 256,000 entries
and a symmetric signed-word input bound.

`prepare_rank2_skeleton(A, certificate)` verifies A once and returns a callable
for changing NumPy int64 right-hand matrices. Calling the executor optionally
uses NumPy's float64 BLAS only when conservative absolute bounds keep all
intermediates exact in binary64, and otherwise uses checked int64.
Inputs outside supported arithmetic or entry limits are rejected.
Do not mutate the right-hand array while the executor snapshots it.
The default multiplication API is unchanged.

## Evidence and route selection

On a rank-two scatter matrix derived from checksum-pinned public MNIST,
all eight disjoint changing official test-image batches matched exact integer
matrix multiplication. In three fresh single-thread processes, median warm
CPU was 0.880 ms via exact-safe dense BLAS, 0.094 ms via the known analytical
factorization, and 0.097 ms via the verified executor. Median certification
setup was 89.1 ms including dense-to-tuple input conversion; first execution
took about 0.61 ms including lazy packing. Roughly 114 repeated calls are needed
to recover setup cost against the dense baseline on this benchmark.
Use known factors when available. Rank two belongs to the derived scatter
matrix, not to the underlying image data; a raw image matrix was rejected.
The timings do not establish a default threshold or a general speed/RSS claim.
