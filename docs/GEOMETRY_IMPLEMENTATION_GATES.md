# Geometry: implemented primitives and remaining gates

## What the library now computes

- `normalized_mean_width(sites, bits=40)` takes up to 256 finite sites in at most 16 ambient dimensions, with exact rational input. In affine ranks 0–2 it gives an exact radical expression as a scale and a list of squared lengths, plus outward-rounded rational endpoints. In higher rank the output is a certified enclosure, not a convergent integration routine and not an exact general evaluator. Requesting more bits tightens the radical rounding, not the structural gap.
- `shared_index_price_bounds(sites, index_size)` encloses this width times the binary logarithm of the index cardinality. A rectangular 3-by-1 site hull has price exactly 12 for an index with eight values. This prices one specified finite index, not an arbitrary tensor.
- `certify_rational_dot(left, right)` computes a bounded exact rational dot by clearing denominators and reconstructing a signed integer from residues; `verify_rational_dot` checks the claimed rational result by independent residue folding and a uniqueness interval, without calling CRT reconstruction. The current caps are 256 terms, 256-bit input coefficients and per-vector common denominator, and a fixed modulus product. This is a domain-selection primitive, not a proof of arithmetic tensor geometry.

## Finite network layout comparison

`compare_shared_index_layouts(layouts, indices)` takes the same explicitly listed shared-index capacities and participant IDs in up to 16 candidate placements. It sums each shared index's rational price enclosure and reports a winner only when its upper endpoint is strictly below every competing lower endpoint. Identical and overlapping intervals remain undecided. The aggregate cap is a structural work proxy, not a byte, energy or latency budget. It does not construct placements or choose a contraction order.

For example, place sites 0, 1 and 2 at `(0, 1, 4)` or `(0, 4, 1)` on a line. Share a four-valued index across (0,1) and a two-valued index across (1,2). A topology-only score sees the same two edges and cardinalities. The certified geometric sums are **5** and **11** respectively. This is a semantic positive control, not a workload speedup.

## Why the Euclidean enclosure is valid

For a unit direction, directional width is the largest projected coordinate minus the smallest. Its normalized mean divides the average by the mean absolute projection of a unit segment. Equivalently, average width against a standard Gaussian direction and divide by the mean absolute value of a standard real Gaussian; the radial factor cancels. Translation does not change it, and embedding into more ambient dimensions does not change the normalized quantity.

For a segment, this gives its Euclidean length. For a convex polygon, the total absolute projection of the boundary edge vectors is twice the directional width: the two boundary chains between extrema each traverse that span once. Averaging shows that the normalized result is half the perimeter. The hull is found using exact dot-product coordinates in its plane; the invertible Gram matrix preserves the hull, and distances are measured in the original metric.

For nonplanar input, the diameter is a lower bound. Conversely, for any direction the extrema are connected by a path in any spanning tree, and its projected edge lengths bound their separation. The sum of Euclidean tree-edge lengths is therefore an upper bound after averaging; enclosing axis-box side lengths give another. For an orthogonal planar projection, conditional Jensen applied to the convex width as a function of direction gives a lower bound. Subadditivity on the projected and residual parts gives an upper bound from their sum. The implementation intersects these safe bounds. Square-root intervals use integer square root with directed rounding; the index-size log uses the existing rational series with a remainder bound.

For the rational certificate, denominators are cleared on each vector. The verifier derives a bound on the resulting integer dot from the inputs; two integers in that signed interval with matching residues cannot differ by the modulus product once it exceeds twice the bound. The selected Fermat moduli are pairwise coprime regardless of whether an individual modulus is prime. These facts do not require coding arithmetic in a number field or treating the original rational denominators as units modulo those moduli.

## What “general geometry” still requires

| Source result | What this repository can check now | Remaining acceptance test |
|---|---|---|
| [Euclidean geometry, Theorem 1.1](https://github.com/openai/math/blob/main/preprints/Euclidean-geometry-in-the-asymptotic-spectrum-of-tensors-November-24-2026/README.md) | Price of one finite shared index for bounded rational sites. | Implement a proved scope of tensor functional or certificate evaluator on typed networks; match its hypotheses against executable fixtures, compare against a conventional planner, then obtain independent proof review. |
| [Arithmetic tensor geometry](https://github.com/openai/math/blob/main/preprints/Arithmetic-tensor-geometry-December-11-2026/README.md) | Bounded exact modular, rational and dyadic two-error/cut calculations, with independent checks for supported certificates. | Map the finite certificate assumptions to a particular proposition and field/place; do not infer the asymptotic planar two-error lower bound for arbitrary inputs from a rank replay. Add a positive, boundary and violating case per assumption. |
| [Adelic comparison for tensors and Hodge filtrations](https://github.com/openai/math/blob/main/preprints/Adelic-comparison-for-tensors-and-Hodge-filtrations-December-11-2026/README.md) | Rational scalar product-formula checks; no general comparison. | Specify number-field and place normalization, tensor height and a finite model of local gaps. An independently reviewed comparison certificate must match the theorem's field and tensor assumptions, not just the scalar identity. |

The full backlog is retained in [TODO.md](../TODO.md). Closing the finite engineering slices does not close independent theorem review, experimental ablations, or later compiler and hardware work. Hardware remains downstream of measured bottlenecks; public licensing and repository rules are owner decisions. [Integer-dot capacity results](INTEGER_DOT_CAPACITY.md) record measured losses as well as range.
