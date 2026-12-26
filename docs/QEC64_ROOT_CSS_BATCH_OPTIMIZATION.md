# Root-family CSS64 compact batch simulator (opt-in)

This adapts the real selected APEDP root-family code at [c2859609db5596bbd2c5037c6385560a8172f414](https://github.com/psalmprax/science/tree/c2859609db5596bbd2c5037c6385560a8172f414/benchmarks/qec_duel/geometry), selected root intervals `(59,13,17,6)`. The family receipt SHA-256 is `cb69ddfde72616985e9bdbb25b9dc65c623eb70ad9b066c5be727003317c7514`; tightened receipt SHA-256 is `8c43bd87d4bfaf6262620b7d90f8e688e1ca0c07d6fbd38ff7c53a71b9d09124`. The reported ideal independent-data failure interval is [1.0444074616361489e−14, 1.4199770141844979e−14], with X distance 14 and Z distance at least 9 in the tightened result. The source APEDP independent weight-nine Z witness establishes the matching upper distance bound; these are code research results, not re-proved by this simulator or hardware validation.

## Representation

63 active positions + one fixed spectator; independent CSS checks validated by the existing `CSSCode` constructor (23 X / 40 Z); one logical qubit. `root64_code()` and `root64_sector()` expose the actual selected geometry to the generic `CSSCodeSector` Pauli-frame, logical-gate and bounded-decoder implementation. `RootCSS64Batch` adds packed NumPy uint64 table lookups over batches of independent sector frames and physical-amplitude queries. The vectorized lookup computes both syndrome components and exact affine coset membership using the same binary checks as scalar `CSSCodeSector`. Binary parity and support are exact; complex amplitudes are binary64 numerical values. Indices use SparseQuantum site-zero LSB order. The batch API validates unsigned dtype, dimensions, sign, norm, finite state and one-million-query output limit. The limit is a query-count budget, not permission to materialize the full state.

Each encoded logical basis branch now has **8,388,608** nonzero terms; both nonzero logical coefficients imply **16,777,216** terms. Neither one complete branch nor the combined state may be materialized within the unchanged existing 1,000,000-entry sparse cap. Four explicit attempted materializations, including an oversized cap, are rejected before expansion. The route retains two complex128 coefficients (32 bytes), two packed 64-bit masks (16 bytes), and sign (one byte if packed), plus code definition, two byte-signature arrays (4,096 uint64 entries = 32,768 bytes in the NumPy arrays), generic Python tables and objects, and output buffers. This is **not** a 49-byte total RSS or arbitrary-state memory claim.

## Matched CPU evidence

The [new receipt](../benchmarks/qec64-root-css-batch-receipt.json) compares existing scalar `CSSCodeSector` to the new vectorized query route, using **the same selected root geometry**, same explicit input frame, same normalized arbitrary logical state per row and identical queried output arrays. Each trial computes 96 syndrome pairs and 12,288 physical amplitudes, including both affine branches, spectator off-support controls, sparse/dense Pauli frames, and signs. Both timed paths include code initialization, state setup and result allocation; neither includes full physical materialization, decoding or hardware operations. Three identical fixed seeded repetitions alternate route order. Exact output equality was observed (maximum amplitude discrepancy 0; all syndrome pairs match).

| Matched operation | Scalar CSSCodeSector | Packed batch route | Ratio of medians |
|---|---:|---:|---:|
| 96 syndrome pairs + 12,288 queries | 34.65747 ms | 5.266071 ms | **6.58128×** |

Individual trial ratios 6.48693×, 6.91976× and 14.44995×; variable CPU times, not an algorithmic performance guarantee. This same-geometry result must not be extrapolated to arbitrary quantum circuits, physical measurement/extraction, or the different frozen unequal-block/earlier cyclic workloads. It does not claim that a logical-failure probability improvement itself makes a simulator faster.

The original bounded radius-three generic decoder recovered 80 selected low-weight cases, and among 100 weight-four-to-eight cases abstained 83 times; 17 admitted correct logical cosets and zero admitted residual logical actions on this fixed panel. Three deliberately undetected logical witnesses changed the encoded amplitudes. The bounded decoder is not the APEDP full-channel optimum: higher-weight aliases can still leave undetected logical actions. No larger radius is certified by this speed benchmark.

## Compiled native candidate

The separate executable [`native/root-css64/bin/linux-x86_64/root-css64`](../native/root-css64/bin/linux-x86_64/root-css64) contains the actual root-family geometry, not the old cyclic masks. Its native source/geometry header are generated deterministically from the preserved [prior C implementation](../native/css64/css64.c) and new Python geometry; normalization and INFO identify the new 23-X-check root code. The generator is checked at build time. Two pinned local builds produced byte-identical executable bytes. [Native manifest](../native/root-css64/binary-manifest.json) pins sources, receipt provenance, 22,696-byte ELF SHA-256 `068557b4644ca29f7e07a614591b4d17bd1eb9770a1a00072fdc1c4fde6591dc`, target and build recipe. This is a separate scalar native compact-sector command engine; the 6.58× measurement is the NumPy batch route, **not** a native executable timing result.

```sh
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python benchmarks/root_css64_batch_benchmark.py --out /tmp/root-css64-batch-replay.json
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests -p 'test_root_css64*.py'
native/root-css64/build.sh --check
printf 'INFO\nSTATE .6 0 0 .8\nAMP 0\nPAULI 1 1\nSYNDROME\nCORRECT\nGET\n' | native/root-css64/bin/linux-x86_64/root-css64
```

The native binary targets Linux x86_64/glibc ≥2.35; no Windows binary or Kaggle execution verified. Five executable differential tests check 132 sequential frames, 2,112 amplitude queries, 180 recovery scenarios plus four spectator/undetected logical witness controls, 256 logical transitions including arbitrary unitaries, and invalid input rejection. The five batch tests check the source receipt, budget, 4,608 additional random phase-bearing amplitude queries and syndrome pairs, independent support membership, and invalid-input refusal. Prior native executable, earlier cyclic benchmark, and simulator Benchmark V1 remain unchanged; their regression tests and both byte-identical build checks pass.
