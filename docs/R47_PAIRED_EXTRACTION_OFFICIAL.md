# R47 paired phase-debt/division-credit official KMB module

The exact paired extraction + fixed nontrivial diagonal marker + restoration route was independently exported to original Kickmix KMB and reloaded. Two root source hashes and shared projective dependency hashes are bound in the receipt. Same seed 471864 and 64 accepted generic full-weight 35 cases as the root source test; zero refused. Independent simulator seed 472164; expected marker phase is computed from separately recovered chart/head words, not emitted circuit outcomes.

| Actual official KMB resource | Result |
|---|---:|
| Qubits |889|
| Classical bits |11,888|
| Native instructions |12,241,979|
| Toffoli-like / CCX |166,872|
| HMR |11,820|
| CX |10,580,202|
| Official reaction depth |1,364|
| Value and phase errors |0 / 0 of 64|
| Binary bytes |110,464,763|

KMB SHA-256 `d3a1f3be359be0365eb0d660f0e0262b6ef92bb7f55e3b83dc648d9a5c9a36ce`. Exact marker sign bitvector `0xf1ab240c24243723`; runtime masks unchanged and all classical helper bits restored. Export took 45.8 seconds and simulator execution approximately .071 seconds on this environment (not a hardware runtime claim). Native counts include all lowered parity/condition/classical operations.

This confirms actual module-level export, not a complete DQI decoder. The paired stage cannot be interpreted as separately exact forward extraction, and the marker is a fixed test diagonal rather than the missing general coherent normalization and root phase stage. The previous R46 measured forward/reverse modules were exported separately; their depths must not be summed to assert an exact paired depth comparison. No default, competition artifact, or remote branch changed.

Reproduce with Python 3.13, original authorized Kickmix module, and exact R47 source directory:
```sh
PYTHONPATH=src:.:<official>/kickmix OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3.13 scripts/benchmark_r47_kickmix_paired_extraction.py /tmp/r47-paired <R47-src>/axiom_gtc
```
Original Kickmix hash `c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e`. Compact source/panel/receipts are committed; full KMB is retained outside Git. No full official competition verifier run or hosted CI claim.
