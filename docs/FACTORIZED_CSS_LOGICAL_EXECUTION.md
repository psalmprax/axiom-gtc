# Exact logical product-factor compression

The previous compact 64-data/12-logical affine sector stores 4,096 complex128
logical coefficients. In the actual trained eight-logical character predictor,
four logical sites are fixed computational-basis factors; they do not need to
occupy a dense 12-logical vector.

The opt-in `FactorizedCSSSector` stores an active logical subset and its
normalized amplitudes, plus a bit word for the remaining computational-basis
factors. Binary physical syndrome, signed Pauli frame, and logical X/Z action
are exact. A logical X on an inactive bit flips the fixed factor; a logical Z
multiplies the correct phase. A gate touching an inactive logical site promotes
that site and copies its basis factor into the expanded vector *before* applying
the gate. Arbitrary entanglement is never truncated. After all 12 sites are active,
the representation returns to the full 4,096-coefficient cost. This is separate
from the actual physical code's support count and does not compress arbitrary
64-qubit states.

## Matched model benchmark

Same trained checkpoint, fixed test contexts, ideal syndrome, exact physical
minimum-weight X plus packed Z ML decoder, physical fault masks and abstract
38 logical gates as the baseline. Three repeats, alternating order, state
setup and output allocation included; shared decoder and gate plan construction
excluded. Both arms return the same eight active logical amplitudes under
the same physical fault masks. On the existing four-site candidate mask5123:

| Workload | Dense vs factorized logical coefficient bytes | Median speedup |
|---|---:|---:|
| Clean | 65,536 / 4,096 | 1.45x |
| X weight1 and Z weight3 | 65,536 / 4,096 | 1.24x |
| X weight5 and Z weight3 | 65,536 / 4,096 | 1.84x |

A **16x reduction in logical state coefficient storage** (93.75% lower), not
whole-process RSS. 32/32 argmax predictions per arm match the same trained
model; maximum pairwise state error zero in the retained run and maximum
probability error 2.22e-16 against the independent unencoded statevector
inference. Three paired trials for each noisy panel perform 7,296 recovery
rounds per simulator, under deliberately conditioned small data errors.
This is not a measurement of iid circuit noise, syndrome extraction, hardware
cost or a claim that the character model beats classical LLMs.

Independent tests exercise random complex states with noncontiguous active
sites, explicit inactive logical Pauli errors, progressive expansion to all 12
logical sites, dense state equivalence, 60 random low-weight recovery cases,
physical amplitude queries, invalid masks and pending-syndrome guards.

```bash
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python -m unittest discover -s tests -p test_factorized_css_sector.py
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python benchmarks/factorized_css_model.py --out /tmp/factorized.json
```

## Selected six-site code and native execution

The next APEDP search evaluates all five- and six-site attachment subsets
modulo verified cyclic/Frobenius automorphisms. The chosen sites are
0,1,3,4,12,19 (mask528411), same 64 data /12 logical coordinates. Exact
ideal-model interval [3.4033872655009414e-11, 3.4736047678695095e-11] is
strictly below the previous four-site lower bound3.546177903197236e-11
(2.0465% guaranteed reduction). Physical X logical distance is exactly 11,
not a universal six-error correction guarantee. A shared-syndrome weight5/6
logical ambiguity is checked. The exact packed Z ML decoder independently
produces 342,387 losing units and the native physical minimum-weight X decoder
preserves the Python representative and abstention decisions.
`parity_wide_css64()` exposes this selected research candidate; existing
defaults and old receipts remain unchanged.

On the exact six-site code, the native batch X route is **299.80x** faster
on matched 4,096 low-weight syndrome queries and **146.78x** faster on a
mixed weight0–10 panel (warm execution, same outputs and validity).
All 43,745 weight≤3 physical X masks were checked against the Python route
and independent syndrome/logical-class algebra, 117.61x faster for that batch.
The native artifact is an actual reproducible Linux x86_64 shared library,
not hardware execution. The original, independent four-site native benchmark
is also retained.

The integrated trained-model pilot compares dense/Python, factorized/Python
and factorized/native on both four- and six-site candidates, using identical
X/Z error masks, identical X representatives, shared Z decoder and common
gate plans. For the six-site code, median complete recovery-loop speedups
against dense/Python are 1.31x clean, 2.25x physical X weight1/Z weight3,
and **3.51x physical X weight5/Z weight3**. Native-only speedup on the heavier
workload is 2.43x relative to the already-factorized Python model. Every
matched final complex state agrees exactly in retained runs; maximum
probability error versus the unencoded trained model is 2.22e-16.
This measures local CPU per-context model replay with ideal recovery and
shared setup excluded, not arbitrary 64-qubit acceleration.

The factorized logical coefficient payload is 4,096 bytes versus 65,536;
the native X context allocates 104,224 bytes and the packed Z table occupies
4,194,304 bytes, so the state compression is **not** a 16x whole-process
memory reduction.

```bash
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python benchmarks/native_wide_css_x.py --out /tmp/wide-native.json
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python benchmarks/native_factorized_css_model.py --target-mask 528411 --out /tmp/wide-model.json
```

The five-site and six-site failure intervals overlap; both beat the four-site
lower bound, and the six-site code is selected by best certified upper bound
rather than an assertion of strict six-site-over-five-site ML superiority.

Exact selected upstream receipt: [APEDP dfe0132](https://github.com/psalmprax/science/blob/dfe0132724b260a8ea4865e426750bdf512443d8/benchmarks/qec_duel/geometry/qec64-parity-wide.json), SHA-256 `657b7141cc62bdd7dd727a7f740bdc7471630ee8d7a933598bf98867a0c8dc93`; retained identical bytes in `benchmarks/data/qec64-parity-wide.json`.
