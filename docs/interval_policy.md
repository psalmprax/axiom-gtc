# Adaptive probes with unequal uncertainty and cost

The planner in [interval_policy.py](../src/axiom_gtc/interval_policy.py) accepts two integer matrices. Entry (a,i) is a closed interval of real readings for action a on latent state i. Different states can have different uncertainty widths. Each acquisition has a positive integer price. Every reading may vary independently within its interval. The objective minimizes the maximum total price subject to a limit of zero to eight readings.

For a response compatible with several states, move the response left to the largest lower endpoint of those states. All of them still match. Consequently the maximal overlapping sets at lower endpoints cover every possible response. A policy for a superset is feasible on each subset. The search stores only maximal nonsingletons and memoizes their values by remaining depth. An action preserving the entire live set cannot help in the worst case. The recursion adds acquisition cost to the largest continuation cost and skips choices that cannot improve the incumbent.

The model admits 1–64 states, 1–4,096 actions and signed int32 endpoints. A visit cap returns `unresolved`. An exhaustive depth failure returns `infeasible_at_depth`. Neither implies a fundamental impossibility outside this model. Observation-dependent errors, unknown states and delayed penalties need explicit modeling. The cache and search tree can grow exponentially. The visit cap bounds action checks, without a wall-time or memory guarantee.

```python
from axiom_gtc.interval_policy import solve, replay
rows = [[0, 0, 1, 1], [0, 1, 0, 1], [0, 1, 2, 3]]
plan = solve(rows, rows, [1, 1, 5], depth=2)
assert plan['cost'] == 2
assert replay(rows, rows, [1, 1, 5], plan['policy'], depth=2)['cost'] == 2
```

At execution keep the real survivor set, intersect it with each observed interval membership, and pass its bit mask to `choose`. Reject an empty set. Stop on a singleton. Policy masks are integers up to 64 bits, so retain precision when moving JSON to other languages.

## Independent checks

The replay checker evaluates both closed endpoints and all intervening open cells, with doubled integers. It verifies the returned policy's feasibility and worst cost. Optimality is separately cross-checked against 120 small randomized exhaustive instances. The 64-state test chooses six cheap binary readings over one direct reading costing ten, and switches back to the direct reading at depth five. MAG-GRAV uses the same planner on 128 and 129 action designs.

## Accelerator kernel optimization

One NVIDIA warp handles one action, holding two 32-state tiles in registers. A lane shuffle distributes each lower endpoint. Two warp ballots construct a 64-bit survivor mask. This avoids the broadcast reference's full three-dimensional intermediate. Only overlap construction runs on the device. Dynamic programming and policy replay remain on the host.

The [functional simulator](../tests/test_interval_warp.py) compiles the kernel body on a CPU with synchronized C++20 lane operations, testing partial tiles, signed extrema, 64 states and incomplete blocks. CUDA compilation, device behavior, latency and profiler counters remain unverified. No device was attached for this study.

```sh
export PYTHONPATH=src
python -m unittest discover -s tests -p 'test_interval*.py'
python benchmarks/interval_device.py
```

The device benchmark requires a matching CUDA build of CuPy. It compares all masks against NumPy before scoring, uses 21 alternating paired timings per shape after warm-up, and reports raw times. Resident timing uses CUDA events around 20 iterations. Round trips include both transfers and a host result. Acceptance requires at least 1.25× median paired speedup and 80% wins on both metrics at 128×24, 256×64 and 4096×64. Exit 2 means unavailable, 1 means below target or failed validation, and 0 means accepted on that device. The reference is CuPy broadcast and reduction. Separate baselines are needed for whole-planner throughput.

See the [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/) and [CuPy performance guide](https://docs.cupy.dev/en/stable/user_guide/performance.html).
