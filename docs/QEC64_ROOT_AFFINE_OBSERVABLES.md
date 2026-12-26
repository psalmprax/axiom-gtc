# Compact physical measurements for the new root-family 64-coordinate code

Opt-in research module `axiom_gtc.css_affine_observables` using the actual selected root-family geometry from [APEDP c285960](https://github.com/psalmprax/science/blob/c2859609db5596bbd2c5037c6385560a8172f414/benchmarks/qec_duel/geometry/QEC64_ROOT_FAMILY_DISCOVERY.md), 63 active coordinates and one fixed spectator. Its X/Z distances are 14/9; the code-capacity failure interval is separate evidence. This does not overwrite the previous native simulator binary, code-sector benchmark, or generic simulator defaults.

## Direct affine sampling and observables

For each CSS logical-basis state, computational basis words are an affine subspace with 23 uniform binary generator coefficients, and the two logical branches are disjoint. A numerical state with nonzero alpha and beta therefore has 16,777,216 occupied basis words; the existing 1,000,000-entry sparse-output cap is unchanged. Choose logical branch from the two logical probabilities and choose a uniform 23-bit generator coefficient mask. XOR selected X-stabilizer masks, logical-X witness for branch one, and current X Pauli frame. This directly samples physical computational-basis indices, including the frame, without constructing the support. Byte-packed lookup tables require 640 uint64 geometry entries for the selected code (5,120 bytes, excluding objects). Sampling uses the existing site-zero LSB convention and a seeded binary64 NumPy RNG.

For any Hermitian tensor-product Pauli i^wt(x&z) X^x Z^z, a nonzero stabilizer syndrome forces expectation zero. Otherwise its two logical witness commutations determine logical X/Z action on the two complex logical amplitudes; the Pauli frame adds the exact commutation sign, and the Hermitian phase is retained. The generic encoded-state amplitude/syndrome implementation remains available. This covers Pauli expectation values and destructive computational-basis samples in a single affine syndrome sector, not arbitrary measurements, coherent syndrome superpositions, hardware readout or general gate simulation.

## Matched performance

Three seeded CPU trials each produce 100,000 **identical actual physical measurement indices**, compared against the independent coefficient-by-coefficient affine loop. Both paths use identical RNG draws, geometry, framing, logical branch probabilities and output dtype. Timing includes table setup, RNG and output allocation, and excludes diagnostic support checking equally.

| Matched operation | Direct bit-loop reference | Byte-packed affine route |
|---|---:|---:|
| Median elapsed / 100,000 outputs | 356.789 ms | 6.651 ms |
| Ratio of medians | | **53.64×** |

Individual ratios 28.19×, 53.64× and 88.44× reflect local timing variation. No comparison to an optimized pair sampler, arbitrary 64-qubit simulator, hardware, or physical quantum advantage is made. Neither arm materializes the full support. Output bytes are 800,000 per trial, not total memory or RSS. All 300,000 seeded indices match exactly. For 512 mixed framed Pauli observations, the independent direct row-parity/logical-amplitude reference agrees exactly numerically. Exhaustive small CSS dense Pauli checks and generic sampling-domain controls corroborate the equations.

## Replay

```sh
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python benchmarks/qec64_affine_observables_benchmark.py --out /tmp/affine-root.json --samples 100000
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests -p test_css_affine_observables.py
```

The exact root geometry and source receipt hash are pinned in `benchmarks/qec64-root-affine-geometry.json`, with timing, exact output counts and diagnostics in `benchmarks/qec64-root-affine-observables.json`. New candidate circuit extraction, arbitrary states/multiple logical blocks, noisy quantum measurement gadgets and device validation remain outside this benchmark.
