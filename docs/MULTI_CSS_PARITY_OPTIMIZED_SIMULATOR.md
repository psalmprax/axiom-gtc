# Parity-extended 64-data / 12-logical simulator

This opt-in experiment advances the previous 64-allocated/12-logical CSS
design. The selected four-site graph extension initializes the old spectator
in |+>, adds CNOTs from it to active coordinates 0,1,10,12, and transforms
the stabilizers and logical witnesses exactly. The new code has 19 X and
33 Z independent checks, still 12 logical qubits. The APEDP search's ideal
independent data-component channel pX=.001, pZ=.0001 gives a strict upper
bound 3.615785070491516e-11, 16.4137% below the prior code's exact lower bound.
This is not a noisy extraction result.

## Actual compact data decoder

The selected code has physical X distance **11**; all weight≤5 X errors
can be recovered. The algebraic implementation evaluates root syndromes
from measured checks. The opt-in physical-minimum-weight route tries both
spectator X hypotheses, verifies the full syndrome, and chooses a
minimum physical weight representative up to weight6. It cannot guarantee
every weight6 correction; the independently identified weight-five / weight-six
same-syndrome logical pair is retained as a negative control.

The compact Z decoder aggregates all weight≤4 patterns by syndrome and the
*full twelve-bit logical quotient* with exact integer probability weights
9999^(4-weight). It retains one winning representative per syndrome as a
packed 4,194,304-byte uint64 array. The independent Python dictionary
enumeration verifies every winning logical class and the exact 356,752 losing
mass units for the four-site code. Weight≥5 is charged as a tail, not assumed
correct. Combining the actual physical minimum-weight X decoder with the
exact truncated Z ML route therefore matches the search's stipulated decoder
contract. The lower-memory effective-only BCH route remains available but
must not be assigned the same full ML failure bound.

## Physical measurement acceleration

Batch amplitude lookup and physical Z sampling work directly on the affine
state without materializing physical support. Exact parity lookup resolves
logical branches and the signed Pauli frame; sample draws combine
independent X-stabilizer coefficients and categorical logical-branch choices.
Matched seeded samples are compared to an explicit scalar XOR implementation.
For the 12-logical candidate, the logical state remains 4,096 complex128
coefficients (65,536 bytes), while a generic state has 2^31 physical support
words (32 GiB of complex coefficients alone). The existing support cap is
retained. Lookup tables and reusable logical indices occupy 76,032 bytes,
not a whole-process RSS figure.

The retained benchmark includes the original and the one-, two-, and
four-site candidate geometries, three repetitions each of 100,000 samples
and 100,000 physical amplitude queries, with lookup setup and output allocation.
All outputs are identical. Selected four-site median acceleration:
**35.67×** physical sampling and **33.76×** amplitude queries, against the
scalar implementation on that same code. Timing is local CPU and
workload-specific. All 256 Hermitian physical Pauli observables on a small
independent dense state agree, including phase-sensitive framed signs.

## Trained model controls

The actual trained 8-qubit character-predictor checkpoint is unchanged. The
64-data/12-logical sector replays its 38 abstract gates on eight logical sites,
leaving four unused logical sites in zero. In 32 fixed held-out contexts:

- Physical-minimum-weight X + packed Z ML: each step injects a uniformly
  chosen fixed physical X weight 1, 4, or 5 and physical Z weight 3, then ideal
  syndrome recovery. All 3,648 injection/recovery rounds preserve the
  predictions.
- Effective-only BCH: effective active X weights 4, 5, and 6 plus active Z
  weight3 and spectator toggles, all 3,648 rounds preserve predictions.
  This second panel conditions on effective weight, not arbitrary physical
  X weight6, and does not inherit the minweight ML bound.
- Maximum probability discrepancy against independent unencoded statevector
  inference is 3.89e-16; all 32/32 argmax predictions per panel match.

Neither panel is iid physical gate noise or physical syndrome extraction;
the logical gates are abstract, not fault-tolerant gadgets. They demonstrate
actual software recovery and preserve the original training and quality
benchmark (stronger classical models still win).

## Reproduce

```bash
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python -m unittest discover -s tests -p test_multi_css_observables.py
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python -m unittest discover -s tests -p test_packed_z_ml.py
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python benchmarks/multi_css_observables.py --masks <APEDP-qec64-parity-optimized.json> --out /tmp/packed.json
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python benchmarks/parity_bch_model_replay.py --physical --out /tmp/physical.json
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python benchmarks/parity_bch_model_replay.py --out /tmp/effective.json
```

The exact upstream candidate receipt is pinned to [APEDP 9c9d1c7](https://github.com/psalmprax/science/blob/9c9d1c766b3fd3f33cb4c4292604e89020b5ca86/benchmarks/qec_duel/geometry/qec64-parity-optimized.json), SHA-256 `243bcb5729b6cb6d31659fe567f25d84abb2c3d6c45c9b2f812e31140114d5c0`.
