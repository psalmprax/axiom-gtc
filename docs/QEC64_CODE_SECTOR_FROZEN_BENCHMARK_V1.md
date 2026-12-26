# Frozen QEC64 code-sector simulator benchmark (v1)

This records the **existing optimized simulator**, not a new speedup or a change to the original QEC extraction benchmark. The v1 baseline is AXIOM-GTC commit [`8dcb69a1fd7c0d35864100a0e993a2fcbd786802`](https://github.com/psalmprax/axiom-gtc/commit/8dcb69a1fd7c0d35864100a0e993a2fcbd786802), tree `cdbec197b670aec93c873988dfea889fdd869930`. The original numerical [receipt](../benchmarks/qec-code-sector-benchmark.json), [methodology](QEC_CODE_SECTOR_OPTIMIZATION.md), workload generator, simulator, MPS backend, and original tests are unchanged and content-hashed in the [immutable manifest](../benchmarks/qec64-code-sector-frozen-v1.json). Its SHA-256 is `a43a8262dfa7f4536b86d2e1e650ea851934ca91019c37c53c04008b16b77d4a`.

## Historical CPU result (three identical trials; not a new timing claim)

| Matched operation | Chain-routed generic MPS | Code-aware route | Ratio of medians |
|---|---:|---:|---:|
| Materialized 64-qubit encoding | 315.686305 ms | 0.351479 ms | 898.1655× |
| 24 ideal QEC rounds, setup and final materialized MPS included | 11.715863188 s | 3.364424 ms | 3,482.2790× |

Per-trial preparation ratios: 1001.3173×, 823.6069×, 903.7843×. Per-trial full QEC ratios: 3529.4146×, 3482.2790×, 3353.0613×. Original environment: Python 3.12.16, NumPy 2.3.5, single-thread OpenBLAS; the original receipt does not identify a CPU model. Repetitions are not independent scientific cases. The benchmark reports measured wall time, not an algorithmic complexity bound or guaranteed speed.

| Deterministic counter | Frozen value |
|---|---:|
| Star / chain routed preparation steps | 437 / 167 |
| Star / chain / direct materialized complex coefficients | 1744 / 1584 / 1424 |
| Compact logical complex coefficients / payload bytes | 2 / 32 |
| Packed Pauli masks / sign if packed | 16 / 1 bytes |
| Syndrome comparisons per trajectory | 24 rounds × 63 stabilizers |
| Deliberate syndrome-invisible logical witnesses | 2 |
| Independent abstract logical gates | 256 |

792× fewer complex state coefficients in compact evolution compared with the chain MPS route is not a process-memory/RSS result. It excludes Python object and code-definition overhead. Materialized direct output has 1,424 complex coefficients (22,784 bytes). Historical maximum phase-sensitive comparison error over all preparation and recovery arms (including the star arm) is under 7e−14; the chain-specific error is under 5.1e−14. Both are well below the frozen 2e−9 acceptance tolerance.

## Fixed workload and regression rules

The manifest freezes all nine normalized complex input states as binary64 hexadecimal pairs (including six NumPy seed-261226 states), code blocks `(9,9,9,9,9,9,10)`, 64 physical data qubits and one logical qubit, 24 ordered masks including seed-606 random errors and syndrome-invisible controls at zero-based rounds 8 and 17, biased-data recovery probabilities, and all 256 abstract gates selected from H/X/Z/S/T with seed 261226. It also freezes the state choice, route order, three repeats, MPS budgets, dtype and error threshold.

Every preparation row must agree with the reference phase-sensitive overlap and norm criteria. Each QEC trajectory must match all syndromes and phase-sensitive overlaps, with identical recorded resource counters. The independent logical panel must retain all 256 gates and both numerical correctness checks. The original source includes actual routed physical-gate preparation, independent MPS stabilizer expectations, independent exact-rational recovery and dense small-system controls. The replay verifies the original benchmark code and fixture hashes, explicit input/event/gate generation, each receipt trial and summary arithmetic; NaN/Inf, negative values, missing trials and altered counters fail. It does **not** make a signature or formal proof of a manually supplied receipt.

## Replay (opt-in, slow)

From the repository root:

```sh
python benchmarks/replay_qec64_code_sector_frozen.py
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests -p 'test_qec*sector*.py'
python benchmarks/replay_qec64_code_sector_frozen.py --replay /tmp/qec64-v1-fresh.json
python benchmarks/replay_qec64_code_sector_frozen.py --verify-receipt /tmp/qec64-v1-fresh.json
```

The first command validates the pinned historical receipt and source identity, without running any timing. The replay executes the original three-trial benchmark with one-thread environment settings, checks the generated inputs against the manifest, refuses overwriting an existing receipt, and validates all recorded numerical and structural invariants. A supplied receipt can be checked for consistency, but this alone cannot authenticate its execution. Fresh CPU timings may differ; `timing_performance_certified` is always false, and historical speed factors are never used as pass/fail conditions. If a changed numerical environment generates different binary64 input bits, replay refuses rather than silently using a different workload. No default, frozen QEC benchmark, or competition submission is modified.

## Comparing future optimizations to v1

1. Keep this baseline version and receipt unchanged; run the baseline from its historical source snapshot when the production implementation diverges. A future benchmark must have its own clearly named manifest/receipt, not rewrite v1.
2. Compare the candidate and original chain-routed and optimized code-aware arms with identical frozen input/gate/error sequence, precision, output representation, three timing trials, CPU affinity/thread settings, software versions, and comparable warm-up/run order. Record host, library versions, thread limits, individual ratios and medians. A faster route without the same output or correctness check is inadmissible.
3. For an exact v1 replay, deterministic resource counters must match; for a different candidate, record its resource counters explicitly, with correctness, error and output checks unchanged. Report actual coefficient bytes separately from runtime peak memory, and collect whole-process RSS for any memory claim. Include all setup and final physical materialization in trajectory timing; exclude only matched diagnostics from both arms. Distinguish abstract logical operations from physical gates.
4. A speed or memory claim must be measured anew with matched baseline and candidate on the same host; no cross-hardware speed ranking. A general- or scientific-superiority claim requires independent optimized stabilizer/QEC baselines, broader held-out workloads and appropriate noise models.

Scope is restricted: single syndrome-sector ideal Pauli noise/recovery, one logical qubit and known code geometry; MPS physical output and abstract logical operations. It does not simulate arbitrary 64-qubit states, coherent syndrome superpositions, realistic extraction/noisy logical gates, hardware fault tolerance or physical quantum acceleration.
