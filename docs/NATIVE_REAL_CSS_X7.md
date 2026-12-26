# Ten-site CSS and real-state native recovery

The selected ten-site parity extension retains 64 allocated data and 12 logical
qubits (mask 8865237303809, sites 0,9,17,20,22,24,27,28,36,43).
The bounded adaptive APEDP search screens 297,383 T9 and 316,286 T10
symmetry representatives and independently validates selected low-weight
logical X counts. The ideal independent data-channel interval is
[3.288796908984208e-11, 3.302087791894977e-11], 0.7006375% strictly below
the prior eight-site lower bound. Nine-site and ten-site upper bounds
also strictly beat the incumbent; ten-site upper beats nine-site lower.
Physical X distance is 11, and weight≤5 X errors have guaranteed correction;
there is no universal weight-six/seven correction guarantee.

## Actual physical minimum-weight X radius seven

The previous native physical-minimum-weight BCH route is complete for
physical X patterns through weight six. For a syndrome where that route
abstains, enumerate all 64 possible one-coordinate removals by XORing the
actual measured syndrome columns. Batch decode the reduced syndromes using
the certified radius-six route, restore each removed bit, and verify full
original syndrome and physical weight. If any physical representative of
weight≤7 exists, removing a nonzero coordinate yields weight≤6 and the
earlier route must return one. If it returns another equally valid
representative, restoring the coordinate still has weight≤7; a lower-weight
replacement would contradict the original radius-six abstention. Thus the
search gives a minimum physical weight representative whenever one exists
within seven, deterministically breaks returned ties, and abstains otherwise.
It does not assume extra BCH roots or inspect the actual error mask. Larger
fallback batches have an explicit work cap, not silent truncation.

This exactly realizes the selected certificate's minimum-weight requirement.
If a weight≤7 error fails logically, the selected no-heavier same-syndrome
representative has a nonzero logical difference of weight≤14. The upstream
direct physical enumeration counts A11=16,A12=65,A13=2081,A14=7553, no
logical word weights≤10. Failure count upper for weight6 is37,422 and
weight7 is18,542,040, charged with their exact Bernoulli probabilities plus
the full ≥8 tail. Packed exact Z ML has 330,859 losing units, all 524,288
table entries match the Python reference. Combined bound uses the stated
ideal independent data-error channel, not physical extraction.

In the 512-case physical weight-seven panel the old route admits nine,
all with residual logical errors; the new route admits 512, of which
490 have correct logical classes and22 have residual errors. All samples
through physical weight5 correct; one tested weight6 pattern fails in both
routes, and a constructive weight-five/weight-six indistinguishable pair
remains detectable as a logical ambiguity. Exhaustive all 43,745 weight≤3
physical patterns match the original decoder and correct logical classes.
Median weight7 batch time38.28ms versus0.446ms for the abstaining older
route; radius7 fallback is deliberately expensive but rare at the modeled
low pX. No blanket decoder speed claim.

## Exact real-state gate and native frame optimization

Real-amplitude states and real RY/CNOT operations use float64 rather than
complex128 coefficients. RY updates pairs directly and CNOT applies a
bounded cached permutation. A genuinely complex generic unitary promotes
storage to complex128 rather than dropping imaginary parts. Native frame
ABI2 performs signed Pauli/syndrome and validated residual character update
for both coefficient dtypes, with transactional abstention. No implicit
logical correction, no inactive-site promotion or approximation in the
batched route.

On the exact ten-site code compare four arms of the actual trained
character circuit: complex NumPy, real NumPy, complex native and real
native. All use identical native X7 and exact native Z ML decisions, same
32 held-out contexts and 38 abstract gates/context, same conditioned
physical masks, three cyclic-order repeats. Compared to the complex
NumPy batch, real-native median speedups are 2.12x clean, 2.75x physical
X weight1/Z3, and3.45x physical X weight5/Z3. Per 32 states the retained
logical payload drops 131,072→65,536 bytes (4,096→2,048 per eight-active
state), not a whole-process RSS figure. Native frame payload on the same
batch is33,072 bytes. Complex generic gates and logical negative controls
are independently checked; exact logical state max difference from
the reference is1.67e-16 and probability difference zero in retained
model panels. All 32 argmax predictions per panel and trial match.

These are CPU simulation measurements, abstract logical gates and ideal
data syndrome. Neither this result nor earlier one-logical noisy extraction
results establish actual noisy syndrome extraction, hardware error threshold,
or physical fault-tolerant logical gadget performance on the ten-site code.
Previous models, code defaults, binaries and benchmark receipts are frozen.

```bash
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python -m unittest discover -s tests -p test_native_physical_x7.py
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python -m unittest discover -s tests -p test_real_batched_css_sector.py
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python benchmarks/native_physical_x7.py --out /tmp/x7.json
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python benchmarks/native_real_css_model.py --out /tmp/real-model.json
```

Exact selected upstream receipt: [APEDP eabaf32](https://github.com/psalmprax/science/blob/eabaf32a98c85c5f9e5e54e4965c31555ff3278a/benchmarks/qec_duel/geometry/qec64-parity-next910.json), SHA-256 `7dfef689cb31d3dc2c60c9c31b9aab033e27a98936bd1b5ffccfdd8b60571c44`, retained byte-identical in `benchmarks/data/qec64-parity-next910.json`.
