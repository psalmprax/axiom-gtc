# R41 — one-bank reversible decoder architecture study

**Decision: research candidate only. R39 stays preferred.** This is a different representation, not another gate-level tweak to R39. No full-size competitive binary or official shot result was produced; never substitute these restricted counts for the official decoder.

## Mathematical representation
For a unit series of characteristic two, extract triangular factors of S/c as (1+a_k z^k), retaining c a_k in the original coefficient word. Reconstruct in reverse order to obtain c²/S; this scaled reciprocal is involutive. The unit case uses only multiply-XOR into distinct coefficient words and linear square-XOR; coherent lowering of the nonunit case requires inverse/temporary scratch. A zero constant is an identity for the fixed gate primitive. For the general rational transcript, use the full Laurent quotient, including leading-zero gaps and all polynomial coefficients: with f=x^-1 S(x^-1) and first nonzero term x^-d, store the complete quotient and consume 2d words. Reverse block order restores the input. The simpler constant-only fraction failed a GF8 counterexample and is rejected.

For a valid syndrome, f(x)=sum e_i alpha_i/(x+alpha_i). Evaluate the projective numerator P, denominator Q and W=P'Q+PQ'; at each simple root x=alpha_i, error e_i=P²/(xW). For the restricted full-weight degree-one case, embed P,Q into the last two transcript words, retain W in one scratch word, compute the root flag coherently, apply amplitude-dependent phase, then uncompute. The gate-level oracle is exact on its promise. General Laurent recovery is implemented at word level, not with a complete coherent dynamic fallback.

## Results
- All 1,079 valid GF8 weight-zero through weight-two syndromes recovered; 24 full-size planted GF4096 70-word syndromes, including leading-zero and high-weight cases, recovered locations, values, phases and original input. 255/256 additional random planted cases matched the fixed even-index transcript; this is not an official acceptance probability.
- Full signed gate-level oracle: 882/1,029 full-weight GF8 cases within promise passed exactly; 147 were outside promise. Full-size restricted oracle count: 894 qubits and 605,255,846 CCX. Width is a derived gate-layout count, not a fully emitted/simulated competition binary. Cost vastly exceeds R39's 317,271 static T-like gates (different accounting; not comparable as a speed measurement).
- 70-word unit reciprocal 840 wires; scaled reciprocal and fixed generic transcript 882 wires. Fixed transcript compute/uncompute 2,769,900 CCX. In-place GF4096 inverse width30 (12 data +18 scratch), 345 CCX: all 4,096 basis inputs verified. Small gate-level checks include zero constant, scratch restoration and phase.
- Alternative QD transcript width882, compute/uncompute 9,752,904 CCX; 25/32 fresh full-weight GF4096 cases exact, seven zero-pivot refusals. Not promoted.
- Six focused local tests passed; the independent source-block experiment is tracked in AXIOM-LOOP. No hardware/official full decoder verification; no competition submission changed.

Next: convert the transcript into packed monic numerator/denominator coefficient banks via reversible triangular transforms. A linear Chien evaluation of the polynomial and its derivative should avoid repeating projective arithmetic at each root. Prove an invertible mapping and degeneracy handling before any promotion; compare equal-width, exact-phase and gate-count baselines. This hypothesis remains untested.

Reproduce with scripts/benchmark_r41_series_transcript.py, scripts/benchmark_r41_generic_oracle.py, and tests/test_r41_series_transcript.py plus tests/test_r41_generic_oracle.py.
