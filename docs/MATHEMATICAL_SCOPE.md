# Mathematical scope and proof obligations (dev12)

This is a bounded implementation specification, not a proof of the original tensor-geometry preprints or a general solver for asymptotic spectral invariants.

Sources reviewed (README/abstract and source-level scope, not full proof audit):
- OpenAI, [Euclidean geometry in the asymptotic spectrum of tensors, November 24 2026](https://github.com/openai/math/blob/main/preprints/Euclidean-geometry-in-the-asymptotic-spectrum-of-tensors-November-24-2026/README.md). Theorem 1.1 uses Euclidean prices on tensor index sites; the shared-bit cost is mean width normalized so that a segment has its length.
- OpenAI, [Arithmetic tensor geometry, December 11 2026](https://github.com/openai/math/blob/main/preprints/Arithmetic-tensor-geometry-December-11-2026/README.md). The described planar two-error lower bound concerns Euclidean approximation and divisibility; its shared-index quantity uses half the hull perimeter times log2(index size). Adelic comparison is a separate theorem over number fields and completions.

## Geometry
For finite rational sites S in R^d define W(S)=E_u(max_{s in S}<u,s>-min_{s in S}<u,s>) for uniform u on the unit sphere. Let r_j be the range of coordinate j, c_d=E|u_1|. A segment joining coordinate-extreme points has length at least r_j, hence c_d*max_j r_j <= W(S). The containing axis-aligned box has directional width sum r_j|u_j|, so W(S)<=c_d*sum_j r_j. c_1=1, c_2=2/pi, c_(d+2)=d/(d+1)c_d (spherical first absolute moment). Use 3<pi<22/7 and rational multiplication to bound c_d for even d. Native and reference compute this coarse enclosure in 1..16 dimensions. It is not normalized by c_d and not an arbitrary precision integration. Segment-normalized width would be W/c_d; never treat raw output as the spectral price. The older planar kernel implements a restricted half-perimeter-times-log2 shared-index quantity; it does not certify the full two-error theorem for arbitrary tensors. Proof obligations: sharpened certified integration, precise normalization and theorem hypotheses, explicit spectral functional construction, independent theorem review.

## Exact integer arithmetic-domain certificate
For vectors a,b of length n, |sum a_i b_i|<=B=n max|a_i| max|b_i|. Chosen moduli are powers of distinct primes, hence pairwise coprime. If M=product(moduli)>2B, congruences determine at most one integer in [-B,B]; native CRT recovery checks the inclusive bounds. Domain choice is heuristic, not an optimality theorem. Conversion overhead and bit complexity are not included in product count. General rational and tensor-network domain switching remains open.

## Smith verification
Check shape and integer domains, D=U*A*V, det U and det V each ±1, D diagonal with nonnegative entries in a divisibility chain and zeros last. Then D is canonical Smith form. Verifier has its own coefficient/work limits; a certificate that exceeds these must be rejected, not silently trusted. This does not improve the transform algorithm's asymptotic complexity.

## P-adic refinement and scalar product formula
Exact-source refinement recomputes the original rational at a higher absolute precision and checks the old ball matches recomputation. Unknown correlated balls are not exact-source data. For q nonzero rational, a supplied prime set is checked to cover numerator and denominator prime factors by dividing them out. With the usual normalization |p|_p=1/p, |q|_infinity times product_p |q|_p=1. This elementary scalar identity is not an adelic tensor comparison theorem. Need number-field/completion semantics, tensor-specific comparison hypotheses, certified approximations and independent proof checks before M06/M07/M08 closure.

No new theorem, speedup over general optimizers, or physical quantum advantage claimed.

## Active Strassen/ATG investigation
See [R01–R10 research specification](STRASSEN_ATG_DISCOVERY.md) for the finite restriction/certificate model, dyadic two-error rank-estimate source and hypotheses, adelic scope, and absolute-shtuka source dependency. The executed bilinear probe is exact over integer coefficients, not an implementation of general asymptotic spectra or proof of the recent manuscripts.
