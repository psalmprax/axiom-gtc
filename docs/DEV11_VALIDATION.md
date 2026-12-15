# Dev11 — configurable joint planner limits and native exhaustion checks

Date: 2026-12-15. Source commit: 8b625bc9c9afdf4f0d2f405ac632e7d1942ad857.

## Implemented
- C ABI v9 adds two thread-local limit exchange functions for the joint Pareto planner: candidate-pair evaluations (1..2,000,000) and retained states (1..100,000). The latter also bounds temporary peak keys in each planning cell. Default hard ceilings unchanged; invalid setters return zero without mutation.
- Count initial leaf states before allocating frontier storage. If a smaller configured state cap cannot accommodate the leaves, reject immediately.
- The planner and native chain execution report existing ABI status 3 on search exhaustion, never return a partial or purported optimal result, and distinguish this from infeasible live-entry budgets (status 1).
- NativeEngine exposes max_planner_candidates and max_planner_states; validates them and restores thread-local limits even on errors. IsolatedNativeEngine propagates both settings to its bounded subprocess; PlannerSearchLimit is preserved across that boundary.

## Validation
- Local bash verify-local.sh completed successfully using GCC 14.2.0: 101/101 unittest methods (96 previous + five new); release standalone CTest and standalone ASan/UBSan CTest each passed 1/1.
- New methods cover candidate exact boundary and recovery, rejection during chain execution, distinction from infeasibility, leaf and retained-state exhaustion, unchanged legacy work planning, direct ABI null output on rejection, restoration of settings, 128 concurrent mixed-budget calls, invalid settings and worker propagation. Standalone native smoke checks additionally exercise invalid setters and both exhaustion categories.
- All seven changed source/test/package blobs matched locally tested files before atomic, non-forcing publication.
- Dev10 implementation CI (49425123306) and exact-head CI (49425183985) completed successfully. Dev11 remote CI requires separate exact-head verification.

## Usage
```python
from axiom_gtc import NativeEngine, PlannerSearchLimit
engine = NativeEngine("build/native/libaxiom_gtc_native.so",
                      max_planner_candidates=10000,
                      max_planner_states=1000)
```

Rebuild for ABI v9. The knobs affect objective="joint", not legacy work or peak modes.

## Remaining boundaries
The counts do not measure physical memory, elapsed CPU time, all split/cell visits or GMP limb usage. The frontier table itself is not bounded in bytes by the state cap. Reduced native thresholds exercise real exhaustion paths but do not constitute a stress test at the full default ceilings, comprehensive fuzzing or verification of every temporary-map scenario. No change to bounded matrix-chain optimality model; no general tensor-DAG planning, no measured performance claim. N01 and N05 remain open in broader scope; no promotion. Preserve deferred research backlog.
