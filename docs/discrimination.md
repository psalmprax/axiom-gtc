# Adaptive experiment design and accelerator kernels

Exploratory results from 23 December 2026. The four review branches are named work/active-experiment-kernels. This module is independent of Transformer projection and the default GTC execution routes.

## What to compute

Each experiment gives one integer prediction per hypothesis. Exact labels have diameter zero. For bounded errors, the diameter is twice the common measurement radius for the row. Intervals are closed, so equality still counts as a possible collision.

For each sorted row, find the earliest index i(j) at which the value is within the diameter below value j. The largest j − i(j) + 1 gives the maximum number of hypotheses that could all explain a single answer. The sum of j − i(j) counts ambiguous unordered pairs. We minimize these two criteria lexicographically, then use input order. Neither criterion counts the number of characters in an output or the cost of acquiring a physical measurement.

[Implementation](../src/axiom_gtc/discrimination.py) · [Planner](../src/axiom_gtc/adaptive_design.py) · [Timing records](discrimination.json)

```python
from axiom_gtc.adaptive_design import solve_two, next_action

# Neither of the last two rows alone is a universally useful second action.
table = [[0, 0, 1, 1], [1, 0, 0, 0], [1, 1, 1, 0]]
policy = solve_two(table, [0, 0, 0])
assert policy["valid_first"] == [0]
assert next_action(policy, [0, 1]) == 1
assert next_action(policy, [2, 3]) == 2
```

The two-step planner examines maximal sets of simultaneously compatible states at each first action. Every possible nonempty first observation leaves a subset of one such set. The second action must separate that whole set. Conversely, if no action separates a maximal set, there is an attainable first answer for which no second action suffices. The planner records one such obstruction per failed first action. It batches distinct sets by width and reuses their scores across possible first actions. The guarantee is conditional on a correct finite table and independent bounded errors.

The scoring limits are 65,535 rows, 4,096 columns and 2^24 elements. Predictions use int32, diameters use uint32, pair totals fit uint32, and subtraction uses signed 64-bit intermediates. Two-step planning is capped at 256 actions and 64 states. It has no prior, monetary cost, latency objective or general continuous-state guarantee.

## What was optimized

The C99 kernel uses a moving left endpoint and one pass after sorting. The CUDA kernel assigns one block to each experiment. Lanes cooperatively stage a sorted row in shared memory, locate their left boundaries by binary search and combine maxima and pair counts in two stages with warp shuffles. Only two numbers leave the kernel per row. The three schedules use 64, 128 and 256 threads. The resident API accepts already sorted contiguous device data, checks it once and reuses an output buffer on one device and stream. Treat the captured arrays as immutable and copy an output before the next launch if needed.

[Benchmark](../benchmarks/discrimination.py) uses seed 952312, alternating plans, separate calibration and test matrices, an untimed-for-selection first call reported separately, and nine warm samples. Every answer is checked against an independent Python sort and bisection implementation. Half of each batch uses exact labels. All host results include sorting and conversion back to Python tuples. CUDA host measurements include device transfers. CUDA event measurements are a separate device-only series for pre-sorted resident inputs.

| Matrix | NumPy loop, µs | NumPy batched, µs | Native CPU, µs | CPU speed vs faster NumPy |
|---|---:|---:|---:|---:|
| 64 × 8 | 374.435 | 46.340 | 46.641 | 0.994× |
| 512 × 96 | 3,847.523 | 1,664.921 | 397.630 | 4.19× |
| 1024 × 512 | 16,233.115 | 21,663.826 | 3,495.352 | 4.64× |
| 128 × 4096 | 17,629.750 | 25,961.298 | 9,760.111 | 1.81× |

CPU won calibration for all four sizes. Batched NumPy narrowly beat it on the smallest held-out matrix. Treat these numbers as single-host measurements of the scoring operation. No device was available for CUDA compilation, correctness or speed measurements. The host checks cover the per-lane arithmetic and 150 randomized comparisons against an independent two-step oracle. The full applications can spend most of their time generating predictions and independently verifying them.

## Reproduce across repositories

Use Python 3.12, NumPy 2.3.5 and a POSIX host with cc and c++. Run in this checkout with three trusted sibling checkouts on the corresponding review branches. The runner imports local modules and runs their scripts. The standard path checks screening summaries, query selection, simulated dynamics, the adaptive phase proof and the learned query experiment. The full path also regenerates all seeded screening runs and both larger menu studies.

```sh
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest discover -s tests -p test_discrimination.py
python -m unittest discover -s tests -p test_adaptive_design.py
python benchmarks/discrimination.py
python benchmarks/cross_project.py --full --plan cpu \
  --nnps ../non-neural-program-search --loop ../axiom-loop --mag ../mag-grav
```

On an NVIDIA host with a matching CuPy installation, run the following. Unavailable device execution raises an error. Each kernel must pass parity before interpreting its timing. Do not select a production route from isolated device timings.

```sh
export GTC_TEST_CUDA=1
python -m unittest discover -s tests -p test_discrimination.py
python -m unittest discover -s tests -p test_adaptive_design.py
python benchmarks/discrimination.py --cuda
python benchmarks/cross_project.py --plan cuda-128 \
  --nnps ../non-neural-program-search --loop ../axiom-loop --mag ../mag-grav
```

For the independent packed-expression kernels, use the separate NNPS commands. GTC scoring does not change the search backend on that benchmark.

The R32 replay uses a 128 × 24 table. The two-step search evaluates 78,208 second-action scores on 611 distinct overlapping state sets in 17 batches including initial scoring. The verifier in MAG-GRAV checks the result without using GTC. Only the delayed energy reading at row 3 permits a universal two-reading policy within the widest error scenario.

Engineering references include the [CuPy kernel API](https://docs.cupy.dev/en/stable/reference/generated/cupy.RawKernel.html), [performance guide](https://docs.cupy.dev/en/stable/user_guide/performance.html) and [KernelBench](https://arxiv.org/abs/2502.10517).
