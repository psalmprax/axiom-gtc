# Complete-network admission and finite-world optimal design (cycle 2)

The new PackedNetwork route composes multiple existing FP16 projections
and intervening tanh nonlinearities. It compares the final outputs rather
than composing independent per-layer quality assertions. Calibration
and validation activations are disjoint and every corpus passes the same
agreement, mean negative log likelihood difference, weight-storage,
median paired speed and p95 gates as the prior projection. Dense fallback
remains owned by the caller, which must release the original weights for
the packed-only storage measurement to apply.

Three synthetic dense layers of sizes 4096x1024, 1024x4096 and 8192x1024:
64 MiB total dense weights, 32 MiB packed, 32 vectors per corpus, two
calibration and two held-out corpora. All four passed: calibration paired
median ratios 1.878x and 1.749x; held-out 1.836x and 1.800x; top-1 agreement
100%, held-out NLL delta +0.00000202 and +0.00001246. These are random
synthetic activations and labels, not language-model tokens or accuracy.
The method is opt-in. A full pretrained transformer, tokenizer, attention,
KV cache, long context, training and GPU execution remain unmeasured.

The exact finite-world range planner computes minimax additive acquisition
cost by dynamic programming over live-state masks and depth. It enumerates
all undominated maximal overlap groups and all potentially better actions.
If budget exhausts a necessary subproblem it does not assert optimality.
The independent endpoint-cell verifier confirms any feasible policy and
cost. Explicit persistent nuisance worlds represent a finite shared
offset, instead of re-sampling a new offset per observation. Remaining
within-world residuals are represented by independent intervals. A finite
offset grid is not a continuous correlated physical model unless each
world is a certified cell enclosure.

Five 28-state, nine-sensor heterogeneous cases reached proven optima at
depth four:

| Seed | Earlier heuristic cost | Exact worst-case cost | Action scans |
|---|---:|---:|---:|
| 0 | 11 | 5 | 229 |
| 1 | 10 | 7 | 784 |
| 2 | 14 | 11 | 873 |
| 3 | 8 | 4 | 49 |
| 4 | 10 | 6 | 221 |

Exact optimization remains exponential in general. The budget limits
action scans, not all memory, floor calculation or independent replay.
25 additional small randomized cases compare against a separately
implemented brute-force cost recursion. A shared discrete offset example
needs a calibration reading and a second measurement; exact cost four.

Commands (src on PYTHONPATH, one BLAS thread):
python benchmarks/bench_packed_network.py
python -m unittest discover -s tests -p test_packed_network.py
python -m unittest discover -s tests -p test_optimal_resolution.py
See benchmarks/results/packed_network.json.
