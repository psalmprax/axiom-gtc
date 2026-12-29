# Verified tensor rank refeed (opt-in)

Run from the repository root:

```bash
PYTHONPATH=src:. python scripts/benchmark_verified_rank_refeed.py --cases 16
PYTHONPATH=src python -m unittest discover -s tests -p test_verified_rank_refeed.py -v
```

The immutable control is the actual R46 projector in e441b61: two rank-42
GF(4096) products, 84 CCX, one clean helper, replacing the older 99-CCX
construction. The loop discovers rank-one products within the incumbent
matrix span by an exhaustive left parity sweep and right nullspace enumeration.
Every candidate is checked against independent polynomial convolution / long
division on all field basis pairs. It retains only strict nonlinear savings
and re-feeds accepted terms; no default path changes. The rank-8 redundant
GF(8) negative-control incumbent reduces to six products and then stops.

For degree 12, 4095 left directions yield exactly 49 rank-one atoms. The
nullspace of their 42-dimensional span has seven disjoint dependencies.
For any representation with those atoms, each dependency adds a common
output word to its participating coefficients; choosing that group's most
frequent coefficient minimizes nonzero terms exactly and independently.
Thus rank 42 is minimal **within the incumbent product span**. This does not
exclude a better rank-one support in another span, a different field tower,
or nonlinear non-bilinear synthesis. The separate bounded hyperplane greedy
search does not imply a global lower bound.

The actual R45/R46 extraction entry point is replayed with independent field
reference and fresh full-weight syndromes. Both candidates retain 187362
CCX across forward and reverse at 889 wires; no narrower/cheaper complete
decoder is claimed. R39+ remains the complete-decoder control at 900 wires
and 317207 static T-like gates; these extraction-only numbers are not a
like-for-like comparison. Timing is single-run diagnostic, not acceptance.

Machine-readable results: `benchmarks/r45/verified_rank_refeed_receipt.json`.
