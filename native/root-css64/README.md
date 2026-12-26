# Native root-family CSS64 simulator

This separate 22,696-byte stripped Linux x86_64 executable contains the root-family 23 X / 40 Z actual geometry of APEDP `c2859609db5596bbd2c5037c6385560a8172f414`. It does not replace the previous cyclic CSS64 executable. [Manifest](binary-manifest.json) pins the two source receipts, source and binary hashes, and compiler flags; the binary SHA-256 is `068557b4644ca29f7e07a614591b4d17bd1eb9770a1a00072fdc1c4fde6591dc`.

The command protocol is the same as the [prior native executable](../css64/README.md), except `INFO` identifies `root-css64-v1`, 23/40 checks, 8,388,608 one-branch support, and both discovery/tightening fingerprints. Commands: `INFO`, `STATE ar ai br bi`, `GET`, `PAULI x z`, `SYNDROME`, `AMP i`, `CANON`, `CORRECT`, `LOGICAL H/X/Z/S/T`, and `UNITARY` with eight real/imaginary components. Invalid input is rejected without changing state; radius-3 decoding abstains on missing or ambiguous syndrome. There is intentionally no full-state materialization command. The new one-branch and combined supports exceed the unchanged 1,000,000 cap.

```sh
native/root-css64/build.sh --check
printf 'INFO\nSTATE .6 0 0 .8\nAMP 0\n' | native/root-css64/bin/linux-x86_64/root-css64
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests -p test_root_css64_native_binary.py
```

`generate.py` verifies generated root geometry/source against `src/axiom_gtc/root_css64.py` and prior `native/css64/css64.c`; `--write` is an explicit regeneration option, not part of ordinary builds. The two adapted literals are the branch amplitude factor (2^(-23/2)) and INFO metadata; all native Pauli, logical and bounded correction logic remains the same. The executable runs without Python and is an actual ELF, not a zipapp. The build requires Python for source checking and a C11 compiler. Linux x86_64 with glibc ≥2.35 is the tested target; Windows-compatible Linux (WSL) may work with compatible glibc. No Windows-native build or Kaggle execution verified. No native timing superiority claim, arbitrary-state simulation, or hardware advantage.
