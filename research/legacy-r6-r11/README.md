# Historical exact arithmetic and optical structured-model experiments

This archive preserves previously verified R6/R8–R11 source, negative controls
and receipts unavailable in the initial stage import. It is not a new physics
claim. The photonic simulation operates on specified finite optical networks
and occupations; arbitrary interferometers can exceed the explicit caps.
Prime/modular and constant-specific identities do not imply universal
advantage, a Riemann result, or hardware fault tolerance. Original baseline
losses, refusals and negative perturbations remain in the receipts.

Identical photon modules live once in `photon-common`. From each photon study
directory use `PYTHONPATH=../photon-common python -m unittest discover -v`.
Benchmark scripts use the same common modules and hash the actual resolved
source; the R11 fixture is losslessly gzip-compressed, and the original
decompressed bytes match the archived hash. Earlier source hashes in old
receipts refer to the unmodified historical scripts, not the import-adapted
path handling. `SOURCE-MAP.json` pins original source hashes and describes
the matching canonical repo destinations.

For R8 CRT, run `python -m unittest discover -v` in its subdirectory with
NumPy installed. The newer package implementation remains in
`src/axiom_gtc/crt_fourier.py`. For R11 Hamiltonian use the existing
`scripts/benchmark_hybrid_hamiltonian_r11.py` and
`scripts/benchmark_frozen_hybrid_r11.py`; exact R11 receipts already reside
in `docs/evidence/hybrid-r11`. The unique test here imports the canonical
package and script, using PYTHONPATH=src:scripts from the repository root.
Install NumPy/SciPy for this test. Original R10 documentation and receipts
are preserved in `gtc-evidence`. No default route changes.
