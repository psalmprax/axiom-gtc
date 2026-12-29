# AXIOM R40 — physical-fault-constrained syndrome geometry and recovery

R39 is frozen. R40 discovers a **116-wire physical extraction layout**
on the existing 64-data/12-logical weight-8 CSS code with a certified
three-round detector-fault-distance lower bound of at least five under
both independent noise and explicit grid-correlated idle pair alternatives.
The result is a new bounded extraction/placement design, not a new
mathematical stabilizer code or a restricted-connectivity hardware layout.

## 1. Physical fault constraints before noisy selection

The full R38 physical checks span 26 X and 26 Z independent stabilizers.
R40 permits arbitrary complete-rank subsets, not only subsets retaining
the original fixed basis, and evaluates all four frozen shear8 crossing
orders. For each of 26, 27, 28, 29 checks per axis, 1024 deterministic
subset draws per axis are scored by data coverage and rank; three diverse
paired geometries per budget are instantiated with the actual physical
circuit and its exact Heisenberg measurement/logical-channel certificate.

Of 48 physical subset/order attempts, 32 passed independent-noise
detector-distance >=5 in both memory axes. **None** passed both axes
with the original 8-wide index-grid correlated-idle mechanism.

This motivated physical placement as an additional co-designed variable.
The smallest uniform-qualified design measures exactly the 52 independent
checks, using 64+52=116 wires. A preregistered 24-layout permutation
search changes all data masks and physical wire positions together,
preserving the exact stabilizer span, logical coordinates and CNOT count.
The new correlated channel follows the same 8x8 neighbor-grid convention
as the original R39 model; six layouts attained the >=5 floor in both
axes and both profiles. The lowest index 0 is frozen **before** drawing
noisy data, because all six relabelings are uniform-noise equivalent.
Choosing by uniform outcomes would select sampling variance.

The independent Stim fault explanation enumerates all nonzero single
fault signatures. For the correlated profile, mutually exclusive
XX/YY/ZZ alternatives are expanded into independent E channels *only
for the exact support census*, an enlarged set containing all actual
single physical alternatives. Absence of equal-detector/different-
logical collisions in zero/single/two-signature joins excludes every
<=4-location undetectable logical event; no independence or probability
inference is made from the expansion. A separate vectorized 128-bit
two-limb pair-sort (instead of the dictionary collision audit) reproduces
all results exactly.

| Profile/axis | Unique projected fault signatures | Distinct pairs checked | Logical conflicts | Lower bound |
|---|---:|---:|---:|---:|
| Independent/X | 1,156 | 667,590 | 0 | >=5 |
| Independent/Z | 1,156 | 667,590 | 0 | >=5 |
| Correlated/X | 1,538 | 1,181,953 | 0 | >=5 |
| Correlated/Z | 1,542 | 1,188,111 | 0 | >=5 |

The corresponding frozen R38 and equally fused IBM controls have
four-location undetectable logical witnesses in both bases under the
original correlated-grid model. To ensure these are actual physical
fault witnesses, independent replay maps all same-pair ELSE alternatives
back to their shared categorical location, checks all four locations
distinct, and injects their deterministic Pauli errors into the original
physical circuit (without all other noise). Each of the four witnesses
reproduces zero detectors and the specified nonzero logical mask
on all 16 replay shots. These are finite modeled counterexamples,
not a new physical-hardware threshold result.

| Architecture | Total wires | Data/logical | CNOTs/3 rounds | Prep/readout each | Idle locations | Correlated idle pairs | Ticks |
|---|---:|---|---:|---:|---:|---:|---:|
| R40 layout0 | 116 | 64/12 | 1,248 | 156 | 480 | 426 | 28 |
| Frozen R38 | 124 | 64/12 | 1,440 | 180 | 288 | 336 | 28 |
| Frozen equally fused IBM BB72 | 144 | 72/12 | 1,296 | 216 | 432 | 735 | 25 |

R40 uses 8 fewer wires than R38 (6.45%), 192 fewer CNOTs (13.33%) and
24 fewer preparations/ancilla readouts each. **The tradeoff is more
individual idle locations and more correlated-pair locations.** The
layout, rather than a reduction in correlated event count, removes all
detector-conflicting <=4-fault patterns in the precise tested model.
The all-to-all CNOT connectivity assumption remains unchanged; no
device routing cost, real measurement/reset duration or hardware
performance has been established. IBM's frozen physical placement
is a matched comparator, not a proof that no better IBM placement exists.

## 2. Conditional path recovery

Preserve the R34/R38 bounded split Tesseract and R39 opposite-axis
conditional BP decoder. R40 generates both candidates from the actual
same detector history and compares exact packed target syndrome paths.
Original Tesseract error indices are mapped through their detector and
logical masks into the projected model, and invalid path proposals
refused. The original split logical prediction is retained as baseline.

For each valid path, up to two local exchanges replace one or two
mechanisms by zero, one or two other mechanisms with identical XOR
detector signature. For a nonzero pair signature, exactly one member
of any replacement pair contains a chosen active detector; selecting
the least-incident such bit makes complement lookup efficient without
missing any local pair. The search focuses on up to 16 highest-cost
selected mechanisms. Every returned candidate is independently checked
against the observed target syndrome. The selected minimum-cost path
uses signed conditional log odds; an alternative mode blends equal
conditional and unconditional log odds to temper conditional dependence.
No logical truth enters path generation or selection. The projected
conditional probability model still approximates correlations between
individual fault marginals; this is not exact joint posterior inference
or a physical recovery pulse protocol.

The frozen development panel comprises 1,800 physical shots (300 per
basis, three arms, uniform p=.005). Total failures:
split Tesseract 170, R39 conditional 187, R40 conditional path 118,
R40 tempered path 120. The selected mode is R40 conditional path.
Full independent prior-entry-point replays exactly match split and
R39 prediction arrays. The pair-exchange suite time includes both new
modes, external split path and R39 candidate; no isolated decoder speed
claim is made from this timing.

## 3. Fresh independent holdout

The fresh preregistered primary 12,000-shot panel completed (1000
per axis, three arms, both profiles). Both decoder modes use the exact
same physical detector and logical truth arrays. Uniform p=.005 is
supplemented by the matched heterogeneous profile CNOT .004, prep .002,
readout .008, idle .0015, correlated idle pair .0003. Correlated sampling
uses the actual mutually exclusive same-Pauli XX/YY/ZZ alternatives.

Five all-mode rows completed before a finite-time amendment. The other
seven used the frozen selected mode plus split and R39 candidates;
unselected tempered mode was omitted, with all original arm, basis,
shot count, profile, circuit and seed identities unchanged. Exact
static complement lookup memoization and deduplication of identical
proposals reproduced every mode on a fixed 192-shot development-prefix
replay (768 prediction comparisons). The independent prior entry points
were rechecked on fixed first-32 prefixes for those seven rows. All
primary physical arrays and prediction hashes/counts were independently
replayed on all rows.

| Architecture/profile | Split | R39 conditional | R40 selected path | R40 vs split rescued/regressed | Holm adjusted p (vs split) |
|---|---:|---:|---:|---:|---:|
| 116-wire, uniform | 260/2000 | 320/2000 | 195/2000 | 68/3 | 3.54e-16 |
| 116-wire, correlated | 101/2000 | 148/2000 | 74/2000 | 27/0 | 8.94e-8 |
| R38, uniform | 202/2000 | 200/2000 | 123/2000 | 80/1 | 7.46e-22 |
| R38, correlated | 123/2000 | 89/2000 | 58/2000 | 65/0 | 4.88e-19 |
| IBM, uniform | 66/2000 | 38/2000 | 33/2000 | 37/4 | 5.13e-7 |
| IBM, correlated | 26/2000 | 33/2000 | 18/2000 | 13/5 | .1925 |

Across all 12,000 shots, split 778 -> R40 path 501 (35.60% lower;
R39 828). This pooled descriptive figure combines different
architectures/profiles. On the existing R38 architecture specifically,
uniform 10.1% -> 6.15% (39.11% reduction), heterogeneous 6.15% -> 2.9%
(52.85% reduction). The same-shot comparison against R39 is also
significant both uniform (200 ->123; adjusted p=4.06e-18) and
heterogeneous (89 ->58; adjusted p=3.14e-6). This is genuine matched
decoder improvement on our frozen code, not just independent variation.

R40's 116-wire schedule remains worse than R38 under the *same*
selected decoder at uniform p=.005: 9.75% vs 6.15%, Holm-adjusted
unpaired p=6.22e-5. Its heterogeneous 3.7% vs R38 2.9% is
inconclusive (adjusted p=.1841). IBM remains better under both matched
profiles (1.65%, 0.9%; adjusted p against116=4.55e-30, 6.25e-9).
Thus keep the 116-wire circuit as a Pareto alternative for the lower
wire budget and stronger modeled fault-distance floor; do not promote
it as a lower-error default. The improved conditional path recovery
is a candidate opt-in decoder supported by fresh matched data,
not universal superiority. The complete comparison retains all
12 paired tests and four architecture tests with separate Holm control.
Suite timings mix all-mode and primary-only scope; no decoder speedup
claim is made from those timings.

All 18 physical sample rows (13,800 shots including development)
were independently regenerated bit-for-bit. Every saved decoder
prediction array/hash/count matched. The finite detector-distance audit
does not imply the likelihood decoder always corrects every two-fault
pattern, and the final memory protocol does not implement noisy active
logical recovery gates.

## 4. Reproduction

Use the existing pinned optional QEC requirements
(`scripts/requirements-independent-qec.txt`). All geometry/fault search
negative results are retained. Run from repository root with
`PYTHONPATH=src:scripts`:

```bash
python scripts/search_r40_subset_geometry.py --out docs/evidence/axiom-r40-codesign
python scripts/search_r40_layout.py --out docs/evidence/axiom-r40-codesign
python scripts/audit_r40_correlated_controls.py --out docs/evidence/axiom-r40-codesign/control-fault-audit.json
python scripts/verify_r40_fault_floor.py --out docs/evidence/axiom-r40-codesign
python scripts/benchmark_r40_codesign.py --out docs/evidence/axiom-r40-codesign --phase dev
python scripts/benchmark_r40_codesign.py --out docs/evidence/axiom-r40-codesign --phase holdout
python scripts/verify_r40_receipts.py --out docs/evidence/axiom-r40-codesign
python -m pytest -q tests/test_r40_fault_codesign.py tests/test_r39_codesign.py tests/test_r38_steady_memory.py tests/test_r38_detector_order.py
```

22 tests passed, one inherited optional OR-Tools test skipped; after the primary-only amendment all four R40 focused tests passed again;
one third-party pytest plugin deprecation warning. The physical-memory
benchmark assumes ideal initial logical preparation, actual noisy
extraction, noisy terminal destructive data measurement, and simulated
same-tick measurement/reset. The decoder uses an approximate independent
DEM for disjoint correlated errors, whereas the physical sampler uses
the actual categorical correlated channels. No universal logical gate,
hardware experiment, code threshold or production default change.
