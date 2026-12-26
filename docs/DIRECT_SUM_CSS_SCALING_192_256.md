# Exact modular CSS capacity: 192/36 and 256/48

Research-only expansion of [128/24 direct sum](DIRECT_SUM_CSS_CAPACITY.md) on AXIOM-GTC source `506dc2f3d60a0d45239c085bbf1451cd0a20faa7`, tree `69979fca6a1172e2f6482675989b3e67e37653a6`. No source code, frozen certificate, native binary, prior benchmark or default is changed. The new standalone benchmark measures the existing `DirectSumCSSCode` and `DirectSumCSSSector` at all four supported block counts on one local host. The 192-data/36-logical and 256-data/48-logical results use three and four disjoint copies of the unchanged T12 [[64,12]] code, not newly discovered higher-distance stabilizers.

## Exact allocation and noise boundaries

Every block retains 19 X and 33 Z checks and 12 paired logical witnesses; Python integer masks are shifted into independent 64-coordinate lanes and verified for exact rank and commutation. The rate stays 12/64 = 18.75%. Native X7 and exact packed Z ML decoders see each actual block syndrome and share the same verified immutable contexts (105,640 and 2,097,208 bytes) across **all** blocks. No new native binary is required.

The pinned T12 certificate [qec64-parity-next1112.json](../benchmarks/data/qec64-parity-next1112.json) has exact lower and upper bounds under independent IID data X=.001, Z=.0001 and ideal syndrome/recovery. For B independently failing blocks with identical block risk p, the probability of at least one failure is `1-(1-p)^B`. Its monotonicity gives exact interval composition, calculated as Fraction values before decimal rendering. An independent binomial sum checks the same endpoints.

| Geometry | Joint ideal failure lower | Joint ideal failure upper |
|---|---:|---:|
|64/12 (T12)|3.271640164072005e-11|3.285520965238441e-11|
|128/24 (2×T12)|6.543280328036972e-11|6.571041930368936e-11|
|192/36 (3×T12)|9.814920491894905e-11|9.856562895391484e-11|
|256/48 (4×T12)|1.3086560655645801e-10|1.3142083860306086e-10|

The previous frozen 128/24 composition matches exactly. Adding blocks increases the protected payload and roughly multiplies total probability of any block failing. Each block's code and distance are unchanged; no per-logical error probability, real hardware, noisy extraction, gate/recovery noise or arbitrary-state fault tolerance follows. Each geometry was also replayed on 4,096 IID joint trials, total 40,960 constituent native recovery queries, all admitted and zero observed failed blocks. These small finite panels test recovery plumbing, **not** the tiny certified rates.

## Actual structured state capacity and compute

All logical sites are active; product workload prepares and queries all 12/24/36/48 sites independently. The larger arbitrary-factor workload prepares one fully populated complex 12-logical state in each module, applies the same 23 local logical gates per block, plus 23 actual recovery rounds with conditioned physical weight-three X and weight-three Z errors on every module. Five trials alternate direct-sum and independently simulated per-block ordinary MultiCSSSector routes with identical inputs, faults and gates; timed work includes state initialization and recovery, excludes native context construction/fault generation and comparison queries. 512 logical and 512 physical amplitudes agree with independently assembled block states; no full logical or physical amplitude array is needed.

| Geometry | All-active product coefficients | Full separable 12-site factors | Full dense logical complex128 (not allocated) | Direct gate+recovery median | Independent blocks median |
|---|---:|---:|---:|---:|---:|
|64/12|384 B|65,536 B|65,536 B|4.388 ms|4.405 ms|
|128/24|768 B|131,072 B|268,435,456 B|11.545 ms|14.753 ms|
|192/36|1,152 B|196,608 B|1,099,511,627,776 B|15.729 ms|19.896 ms|
|256/48|1,536 B|262,144 B|4,503,599,627,370,496 B|20.020 ms|28.520 ms|

The 36- and 48-logical results store **192 KiB and 256 KiB** for arbitrary states within 12-site independent factors. The dense numbers illustrate the unallocated memory of a different (fully arbitrary logical) state, not an actual compression of an unrestricted state. Product coefficient bytes are lower only because product-state structure is stronger. Counts are coefficient payloads, not process RSS or full simulator memory. Local timings are preliminary five-trial observations, no general speed guarantee. All timings and per-route arrays are preserved in the receipt.

## Exact 16-active factor spanning every module

For two, three and four blocks, prepare respectively 8+8, 6+5+5, and 4+4+4+4 active logical sites in separate factors, then run 34 gates with cross-module CNOTs, merging exactly into one 16-active complex factor. All remaining logical bits are fixed. The independent dense 16-bit index oracle checks every one of its 65,536 complex amplitudes. Independently computed nonzero second Schmidt coefficients across **each module versus the rest** establish actual entanglement across all module cuts.

| Geometry | Exact active factor bytes | Max dense-reference state error | Smallest second Schmidt coefficient across module cuts | Native recovery fidelity after 16 rounds | Median direct gates / dense 16 reference |
|---|---:|---:|---:|---:|---:|
|128/24|1,048,576|5.55e-17|0.4866|0.9999999999999944|10.513 / 30.154 ms|
|192/36|1,048,576|4.16e-17|0.4226|0.9999999999999947|8.001 / 27.478 ms|
|256/48|1,048,576|2.78e-17|0.3775|0.9999999999999947|8.281 / 26.552 ms|

Each entangled test applies 16 actual all-module X3/Z3 data recovery rounds (32/48/64 constituent requests); gate timings exclude subsequent recovery. The undetected logical witness on the last module has zero syndrome and changes the decoded state (192/36 fidelity about 0.001185, 256/48 about 0.000693). The simulator does not erase logical faults. A gate that would grow a factor to 17 sites and a merge of two already-full 12-site factors both refuse before mutation. Full logical expansion above the 16-site cap is explicitly rejected; a fifth module is refused. No arbitrary fully entangled 36- or 48-logical state, no approximation/truncation, and no physical quantum hardware are claimed.

## Reproduce

```sh
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python benchmarks/direct_sum_css_scaling.py --out /tmp/direct-sum-css-scaling-replay.json
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests -p 'test_direct_sum_css*.py' -v
```

[Receipt](../benchmarks/direct-sum-css-scaling-receipt.json) pins exact native/source hashes, complete global masks, exact rational endpoints, matched workload counts/timings, independent error and Schmidt tests, native decoder payload, IID controls and explicit budget refusal. The prior 64/12 and 128/24 evidence remains unchanged. This capacity study is not the independent attempt to discover a denser code within the same 64 data coordinates.
