# R46/R47 actual official KMB export bridge

Research-only. This is a gate-IR export/verification bridge, **not an integrated DQI decoder**, a candidate official competition submission, or a hardware threshold. Existing benchmark and default routes unchanged.

## Semantics

The original user-authorized Google Kickmix package was used directly: same SHA-256 `c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e` as prior verifier receipts. KMX text is streamed, parsed and serialized by original Kickmix, then the actual binary is independently reloaded for signed-basis replay.

- Literal X, CX, CCX, Z, CZ, CCZ, SWAP, CSWAP, NEG preserve signed permutation; conditional forms use actual classical guards.
- HMR is the original X-basis measurement and Z-reset, not a classical computational-basis measurement. Runtime classical mask and measurement indices remain separate.
- PCX, PCZ, PZ condition the named quantum operation on XOR of classical bits. Direct lowering emits one conditional quantum operation per distinct surviving term; accumulation uses BIT_STORE0 and conditional BIT_INVERT, followed by one conditional quantum operation. Duplicate terms cancel over GF(2).
- PCZB uses XOR of classical bit products, with diagonal terms reduced to linear and duplicate unordered pairs canceled. Nested PUSH/POP conditions implement products exactly; common factors permit a separate parity helper.
- Bounded memoization uses a classical bit namespace offset (all original IDs map to ID+offset), no new quantum wires. Cache keys include version of every source bit, and computation inside a branch does not enter the cache. HMR and explicit classical writes invalidate via versions. Delta reuse copies an existing valid XOR and toggles only the symmetric difference; one scratch-bit namespace and bounded cache, all used helpers reset to zero at exit.
- Fail closed on unknown opcodes, duplicate/out-of-range quantum operands, malformed classical forms, guard underflow and unbalanced guards. Exact 64-lane independent hand-oracle controls exercised nonlinear parity, duplicate cancellation, literal NEG, HMR phase repayment, runtime guards and classical/HMR overwrite. All four policies passed; malformed controls refused.

The bridge emits actual original-library instruction counts, classical and quantum bits, Toffoli-like count and **official reaction depth**. All modules below had reaction depth successfully computed. Individual forward/reverse depths are not to be added as a certified complete-decoder depth. Official verifier full DQI input/output contract is not satisfied by these isolated module files.

## Projected multiplication with runtime masks

128 independent arbitrary-target cases per arm, masks include zero, one and full. Inputs and runtime masks restored, helper clean, exact independent field projection and expected signed phase in every case. Counts from actual KMBs:

| Policy | R45 native ops | R46 native ops | R45/R46 T-like | R45/R46 reaction depth |
|---|---:|---:|---|---|
| direct |18,229|32,404|99/84|1/1|
| accumulate |20,606|40,469|99/84|1/1|
| memo64 |20,669|23,238|99/84|1/1|
| memo-delta64 |15,343|16,560|99/84|1/1|
| memo-delta256 |14,202|15,579|99/84|1/1|

T-like reduction and 99→0 HMR in R46 are real. Native instructions are **not** automatically reduced: stronger parity-delta policy R46 still costs ~9.7% more than the R45 equally optimized policy. No further full-scale parity-delta result is asserted.

## Full 889-qubit projective extraction and inverse stages

Fresh 64 generic, full error weight35 cases independently passed word-level rational recovery. Four actual KMBs use common memo64 policy with fresh simulator seeds; all 256 module replays produce exact expected signed values, restore as specified, and preserve scratch/masks. Small m2 controls also passed.

| Architecture/direction | Actual native ops | T-like | HMR | Official reaction depth | Classical bits |
|---|---:|---:|---:|---:|---:|
| R45 forward |7,027,523|94,191|11,652|962|11,718|
| R45 reverse |7,059,420|94,206|11,739|683|11,805|
| R46 forward |7,114,869|93,681|8,286|962|8,352|
| R46 reverse |7,149,335|93,681|8,274|690|8,340|

Totals R45→R46: 14,086,943→14,264,204 native (+1.26%), 188,397→187,362 T-like (−1,035), 23,391→16,560 HMR (−29.2%). Reverse depth increases 683→690. Thus R46 is a tradeoff, not universal superiority in resource usage. This implementation verifies the **generic** nonzero-pivot extraction domain, not all low-weight/singular inputs.

## Complete normalized-root phase stage, separate missing normalization

Every locator word (4,096) in isolated root-mark kernel tested with independent values and runtime masks, exact expected phase. Then 64 fresh matched degree35 monic locator + normalized error evaluator inputs. Independent polynomial arithmetic builds locator and Lagrange evaluator; runtime masks include 4,095 independent fields per case, expected phase computed directly from planted positions and values. All three native KMBs have identical exact output and phase hashes; no oracle input is substituted for the unknown *syndrome-to-normalized-evaluator* stage.

| Full normalized-root route | Native ops | CX | SWAP | T-like/HMR | Official reaction depth |
|---|---:|---:|---:|---|---:|
| R45 monomial |23,118,095|21,318,570|1,466,010|45,045/45,045|11|
| R47 recursive additive subspace |3,628,631|3,294,484|632|45,045/45,045|11|
| R47 optimized linear subspace |3,067,081|2,733,106|460|45,045/45,045|11|

All width851 and classical bits94,185. Optimized route cuts native ops 86.733% and CX87.180% vs R45 with unchanged T-like, reaction depth and width. Its binary SHA-256 `2a9b630f925539e18f06e1cdb228853902678473d77bba4c60c8d20affe4e851`, bytes 27,563,977; source SHA verified `f522d80bea10967e05108b7fd33175d0030fc7c4d3f69f92209d7cd864c2426e`. Original monomial binary 208,023,103 bytes, raw SHA `a0246eeaf36d0c3ff837806df3ff3150ecffe5c8c87f1873695049fcf6ed282b`. This is an independently validated actual module improvement, not a completed 889Q decoder. The missing coherent normalization and exceptional pivot handling remain limitations.

## Reproduce

Python 3.13, NumPy and original authorized Kickmix module. From repository root:
```sh
export PYTHONPATH=src:.:<official>/kickmix
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3.13 scripts/benchmark_r46_kickmix_bridge.py /tmp/r46-small
python3.13 scripts/benchmark_r46_kickmix_bridge.py /tmp/r46-delta --delta-only
python3.13 scripts/benchmark_r46_kickmix_bridge.py /tmp/r46-full --full
python3.13 scripts/benchmark_r46_kickmix_root_scan.py /tmp/r46-root
python3.13 scripts/benchmark_r46_kickmix_root_scan.py /tmp/r47-root --subspace-source <path>/r47_additive_root.py
python3.13 scripts/benchmark_r46_kickmix_root_scan.py /tmp/r47-root-linear --subspace-source <path>/r47_additive_root.py --optimize-linear
python scripts/verify_r46_kickmix_receipts.py benchmarks/r46_kickmix_bridge
```

All individual receipts and compact representative binary ZIP committed. The ZIP contains five real KMBs, verified member sizes and hashes against receipts; no duplicate full-size binary is checked into Git. Full binaries can be regenerated via scripts and matched source hashes. Wall-clock values are environmental, no universal speedup stated. Original Kickmix and large user challenge ZIP are not redistributed. Direct focused test functions passed under Python3.13 official library; no pytest runner in that system interpreter, hosted CI not run. No physical hardware test.
