# Choosing computation by workload

These are opt-in experiments. Existing solve calls preserve their reference behavior.

## Interval planning

`axiom_gtc.planning_routes.calibrate` compares the original and indexed exact planners in alternating order. Every result must equal the reference, including its visit count. A median speed ratio of at least 1.25, at least 80% wins and no p95 slowdown are required. Dispatch checks shape, prices, depth, budget and a coarse overlap statistic before using the index. It independently replays every solved plan. Calibration should be repeated when the machine or the workload changes. Similar overlap statistics can mask very different search trees.

[CPU results](../benchmarks/results/routes.json) include 15 calibration pairs and five state permutations per scenario. The medians below include dispatch and independent replay, excluding the one-time calibration. A permutation exercises ordering sensitivity on the same underlying problem.

| MAG-GRAV scenario | Calibration ratio | Median on reordered states |
| --- | ---: | ---: |
| Nominal | 2.35× | 2.16× |
| Priced | 4.29× | 3.60× |
| Calibrated | 14.64× | 16.55× |

`hierarchical_design.plan` accepts up to 1,024 states, 4,096 experiments and 32 decisions. It prioritizes worst-case state removal per unit cost. At most three splits are tried per node by default, with exact indexed planning on small subproblems. Every proposed policy is checked against all distinct endpoints and intervening regions on its reachable branches. A feasible result is an upper bound. An unresolved result leaves feasibility open. The action budget excludes replay and allocation. Large overlapping cases can still grow exponentially.

The independent checker replayed 1,024 binary-coded states in ten measurements. This is a structured diagnostic with a known solution. Arbitrary 1,024-state problems may be much harder.

## Accelerator work

`interval_policy.solve(..., backend="cuda_tiled")` assigns four rows per warp up to eight states, two through sixteen and one through thirty-two. Unused lanes participate in every collective. The C++20 emulator tests empty tiles and tail rows. The CUDA benchmark checks all twenty outputs of every timed device batch. It records first calls per case, round trips, device timings, CuPy comparisons and the original warp schedule separately. The overall status describes the original kernel. The tiled results have independent gates. CUDA hardware was unavailable here. No GPU speed claim or automatic promotion follows from simulation.

## Selective projection

[CPU projection trial](../benchmarks/results/guarded.json) checks a NumPy INT8 final projection and recomputes logits whose real-arithmetic error bound exceeds 0.0025. A close top-two margin triggers a dense row. The dense weights stay resident. The trial measures synthetic projections, with traced allocation as a proxy for memory. It does not measure full-model memory, prefill, GPU execution or a pretrained corpus.

Both batches preserved the top choice. The candidate achieved only 0.074× and 0.053× dense speed. Dispatch selected dense. Two distinct calibration sets must each meet the 98% agreement, 0.005 NLL degradation, 1.25× median speed, p95 and caller memory limits. Only use locally collected, trusted evidence for the same machine and weight configuration. Repeat on new workloads before deployment.

## Replay

From this repository with MAG-GRAV alongside it, using Python 3.12 and NumPy, run the following. CUDA trials also need CuPy and an NVIDIA device. Exit status 2 reports missing hardware or runtime.

```sh
export PYTHONPATH=src:../mag-grav OPENBLAS_NUM_THREADS=1
python benchmarks/bench_routes.py
python benchmarks/bench_guarded.py
python benchmarks/interval_device.py
python -m unittest discover -s tests -p test_hierarchical.py
python -m unittest discover -s tests -p test_guarded_projection.py
python -m unittest discover -s tests -p 'test_interval*.py'
```
