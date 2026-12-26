# Multi-logical CSS affine sector and quantum language model bridge

The selected cyclic 64-allocated data / 12 logical candidate (63 active and one
fixed spectator) uses 18 independent X checks and 34 Z checks. The upstream
APEDP study certifies asymmetric distance lower bounds 13 (X) and 7 (Z).
The exact masks here are supplied by the selected high-rate research output;
they are not an unrestricted 64-qubit encoding.

## Representation and contract

For independent X-check generators \(s_i\) and paired logical witnesses
\(\ell^X_j,\ell^Z_j\), the physical encoded ket is
\[
|b_L\rangle=2^{-r_X/2}\sum_{g\in\operatorname{span}(s)}|g\oplus
\sum_j b_j\ell^X_j\rangle.
\]
The logical coefficient is identified by the vector of binary parities against
the logical Z witnesses, provided the word commutes with all physical Z
checks. A state consists of \(2^k\) complex amplitudes and a signed binary
Pauli frame. Arbitrary one/two logical-site unitaries act on these amplitudes
only after any pending nonzero syndrome is resolved. The implementation is
bounded to 16 encoded logical qubits and 64 allocated data qubits; physical
materialization retains the existing one-million-entry cap. For the selected
12-logical candidate, 4,096 complex128 coefficients occupy 65,536 bytes; a
generic superposition has 2^30 nonzero physical amplitudes, i.e. 16 GiB of
complex128 coefficients alone if listed without indices.

The bounded decoder independently enumerates X and Z component patterns up
to radius three (43,745 per component on 64 data sites), marks equal-syndrome
different-logical-character collisions ambiguous, and refuses missing or
ambiguous outcomes. This implementation does not exploit the full X distance
bound (radius six). Zero-syndrome nontrivial logical operators are preserved,
not reported as magically repaired.

## Verification

The independent dense physical oracle checks signed amplitudes for a small
two-logical code over 30 random frame updates. Two Steane blocks validate
all 42 single-site Paulis. On the exact 64/12 candidate, 24 random one/two-site
unitaries agree with independent scalar logical evolution over 4,096 complex
amplitudes, 128 explicit encoded words agree, 192 single-site X/Y/Z patterns
and 100 seeded independent weight-three X/Z component pairs recover, and all
24 nontrivial paired logical witnesses retain their logical action. This is
ideal-syndrome code-space validation, not physical extraction.

The model bridge replays the actual eight-qubit variational character circuit
in the first eight logical sites (four unused logical sites remain zero).
The 38 abstract logical gates each permit fixed-weight injected physical
Pauli components followed by explicit ideal syndrome recovery. The independent
unencoded statevector path checks every feature and predicted probability.
Nontrivial logical witness injections must change predictions on at least one
control. See the retained bridge receipt for the trained checkpoint hash and
exact test contexts, error counters, and matched results.

The experiment does not compile logical gates into physical fault-tolerant
gadgets, model noisy syndrome extraction, or establish an error threshold.
The conditioned fault injection result is not a measurement of unconditional
logical failure on a device. Simulation cost and model-quality tradeoffs
must be judged separately from data-channel QEC overhead.

## Reproduction

```bash
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python -m unittest discover -s tests -p test_multi_css_sector.py
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python -m unittest discover -s tests -p test_encoded_quantum_features.py
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python benchmarks/encoded_quantum_feature_bridge.py --checkpoint <trained-receipt.json> --out <new-receipt.json>
```

## Retained trained-model replay

The 32 sampled held-out unique contexts represent 1,875 next-character
occurrences. Clean, weight-1, weight-2 and weight-3 component-injection arms
all preserve 32/32 argmax predictions and identical perplexity 6.8685955 on
this subset (not the full language benchmark). In each noisy arm 1,216 gate
boundaries receive both an X mask and a Z mask, for 3,648 injection/recovery
rounds overall. Maximum feature difference is 1.45e-15 and maximum softmax
probability difference 3.34e-16. The 16 deliberately inserted undetected
single-logical X/Z controls change at least one predicted probability by
0.00311–0.25079. These are deterministic seeded controls within the guaranteed
correction radius, not population-level failure counts. Compact encoded
inference took 0.172–0.410 s for 32 contexts; this is not faster than the
unencoded model's batch path.

The exact high-rate upstream masks and full independent risk analysis are
pinned to [APEDP b583f2f](https://github.com/psalmprax/science/blob/b583f2f185be2263a0e0551b43d1a02588eeceb3/benchmarks/qec_duel/geometry/qec64-highrate.json).
All four mask lists match byte-for-integer. The upper block risk is
4.385487199041818e-11, lower 4.325810992362939e-11, compared to the prior
matched 12-logical four-block reference lower 1.670824108374555e-7.
These are ideal-bias ML code-capacity bounds; the bridge uses the smaller
radius-three decoder, so that ML failure bound is **not** assigned to it.
