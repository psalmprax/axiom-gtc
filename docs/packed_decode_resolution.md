# Packed CPU decode and range-valued experiment design

23 December 2026. Two opt-in, separately verified research routes.

The FP16 CPU weight-only projection uses native AVX512F/FMA/F16C with FP32
accumulation and tail handling. There is no full expanded weight temporary.
The admission route requires independent calibration and validation batches
(no repeated activation rows); all four synthetic batches must pass latency,
agreement, loss and storage gates. The caller owns the dense fallback and
must explicitly release dense weights if selecting packed deployment.
Unsupported CPUs return the dense route. This is a traditional matrix
projection benchmark in isolation, not a full language model benchmark.

On a 16384 by 1024 synthetic matrix, stored weights fall from 64 MiB to
32 MiB. Two 48-vector calibration workloads measured median paired speed
ratios of 2.062x and 2.125x; separate 48-vector validation workloads measured
1.952x and 2.183x. Top-1 agreement was 100% in all four, NLL delta was
between -0.0000362 and -0.00000244. Admission overhead took 2.85 seconds.
The reported bytes are resident weights (not process peak RSS); inputs,
outputs, Python, compile/setup and any retained dense weights are additional.
No measured GPU, prefill, full-model, distributed or long-context result.

For experiment planning, each hypothesized state now has an integer target
interval as well as an arbitrary interval for every measurement. A pair
that overlaps in every available action gives an attainable ambiguous
reading vector inside the independent box model. The largest difference of
compatible target endpoints is the exact worst-case diameter floor with
unlimited measurements, including uncertainty within a single state.
Such a certificate does not prove that the real physical joint observations
are independent or can attain that vector. Use a more constrained joint
model when correlations are known.

A bounded branching planner searches to meet a prescribed diameter. Replay
independently checks every endpoint cell and accumulates acquisition cost,
worst-case width and reading count. Budget/depth exhaustion returns
unresolved; an unattainable tolerance below the pair bound is impossible
only in the supplied box model. The heuristic is not a globally minimal
cost optimizer. The floor uses quadratic state storage and action-by-pair
work. Replay and floor costs are outside the search visit bound. Five
irregular synthetic problems with 109 states, 14 sensors and heterogeneous
prices attain the floor at depth three, with all 545 sampled endpoint
trajectories retaining the generating target. The benchmark logs the
search for depths one through six and the actual cost and uncertainty.

Reproduce from repository root with src on PYTHONPATH and one BLAS thread:
```sh
python benchmarks/bench_half_decode.py
python benchmarks/bench_resolution.py
python -m unittest discover -s tests -p test_half_decode.py
python -m unittest discover -s tests -p test_resolution.py
```
Receipts in benchmarks/results. Admit only the measured projection route,
subject to rerunning the benchmark on the target hardware and workload.
