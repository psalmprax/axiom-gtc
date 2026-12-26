# Native cyclic CSS64 executable (research-only)

`bin/linux-x86_64/css64` is a real stripped 64-bit x86-64 Linux ELF executable, not a zipapp or Python launcher. It runs the actual fixed 63-active + one spectator cyclic CSS geometry (19 X and 44 Z checks) from `src/axiom_gtc/css_code_sector.py` at AXIOM-GTC `dc11ada12d7798e27bcbcd817ee48a290a9ca851`, upstream APEDP `b26f364fdae2279a83d8b19e87948097464aaeb1`. The executable embeds the exact geometry and source/receipt SHA-256 identifiers; the build verifies the tracked header from the Python AST without importing that code. `binary-manifest.json` records its size, SHA-256, source hashes and compiler flags.

**Platform:** Linux x86_64, ELF PIE, dynamically linked glibc ≥ 2.35, generic CPU instructions (no GPU or AVX requirement). Size: 22,696 bytes. The local execution environment used GCC 14.2.0 and glibc 2.41. A Kaggle Linux x86_64 runtime with a compatible glibc can run it; this binary was not tested on Kaggle. A Windows-native executable was not built or tested because neither MinGW nor Wine was available. A compatible Linux environment such as WSL can run the Linux binary, subject to its glibc version. Rebuilding for a different glibc version or platform requires an appropriate C11 compiler/toolchain and fresh validation. There is no Python runtime dependency for this executable; Python 3 is used only for the build-time geometry hash check and differential tests.

## Run

```sh
printf 'INFO\nSTATE .6 0 0 .8\nAMP 0\nPAULI 1 1\nSYNDROME\nCORRECT\nGET\n' | native/css64/bin/linux-x86_64/css64
```

The native loop takes ASCII whitespace-separated commands, one per line; it starts in logical `|0>`, exact empty Pauli frame. An invalid command emits `ERR domain` without changing the state and the process exits with status 1 after consuming its input. Lines beyond its bounded 1,023 byte input buffer are rejected. Numeric inputs are finite decimal floating point for amplitudes, exact unsigned decimal or `0x` hexadecimal masks and indices in `[0, 2^64)`. Parse overflow or underflow is rejected. Blank lines are ignored.

| Command | Output / meaning |
|---|---|
| `INFO` | Geometry, source hashes, support cap |
| `STATE ar ai br bi` | Reset to normalized complex logical pair and clear frame |
| `GET` | `STATE ar ai br bi x z sign` |
| `PAULI x z` | Signed exact `X^x Z^z`, Z acts first |
| `SYNDROME` | `SYN packed_Z_check_bits packed_X_check_bits` |
| `AMP index` | `AMP real imag` phase-bearing physical amplitude, LSB site convention |
| `CANON` | Absorb zero-syndrome frame including residual logical action; reject nonzero syndrome |
| `CORRECT` | Ideal syndrome then bounded radius-3 correction, returns original `SYN` or `ABSTAIN` without state mutation |
| `LOGICAL H/X/Z/S/T` | Abstract 2×2 logical unitary, not a physical circuit |
| `UNITARY u00r u00i u01r u01i u10r u10i u11r u11i` | Arbitrary validated abstract 2×2 complex unitary, row-major |

The native decoder lazily builds two bounded tables for all weight-zero-to-three patterns; ambiguous logical classes or missing syndromes abstain. A larger-weight error that aliases a small syndrome can leave a residual logical action. The packed syndrome/affine support arithmetic and signed Pauli frame are exact; complex amplitudes are binary64 numerical values. The native CLI intentionally has no full physical-state materialization command. It does not simulate arbitrary 64-qubit states, coherent syndrome superpositions, hardware extraction, physical non-Clifford gates, or a full higher-weight noise channel. No binary speed comparison or hardware quantum advantage is claimed here; the existing frozen V1 and cyclic query receipts are untouched.

## Rebuild and validate

```sh
native/css64/build.sh --check  # compare fresh local build with tracked ELF byte-for-byte
# Or explicitly rebuild on Linux x86_64:
native/css64/build.sh
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests -p test_css64_native_binary.py -v
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests -p 'test_qec*sector*.py'
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests -p test_css_code_sector.py
```

The build script uses a temporary output and a fixed recipe, strips the resulting executable, omits the build-ID, and installs mode 0755. Two local builds produced identical bytes. Reproducibility is scoped to the pinned compiler/linker/libraries, not all toolchains. Five native test methods cross-check 132 sequential frames with 2,112 physical amplitude queries, 180 seeded correction scenarios plus four spectator/logical witness controls, 256 logical transitions (including arbitrary unitaries), malformed/overflow/nonfinite inputs, and exact artifact/geometry source hashes against the actual Python sector. All five passed locally, plus six cyclic Python tests and thirteen existing code-sector/frozen regressions. None of the preceding benchmark sources or receipts changed.
