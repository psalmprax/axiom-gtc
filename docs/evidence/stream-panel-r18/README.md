# AVX2 transient prefill panel: verified bounded runtime candidate

The existing native NeoX panel prefill uses an AVX-512-only persistent
transposed INT16 duplicate of eligible weight matrices, capped at 128 MiB.
On an AVX2/FMA-only CPU that policy cannot run. This opt-in path uses
16 output channels per transient INT16 panel per worker, packed directly
from the existing INT4/INT8/INT16 rows (FP32 row-dot fallback). Each packed
coefficient is converted to float once and reused over token rows. The
scratch is capped at 4 MiB and included in `buffer_capacity_bytes()`.
No model-weight duplication, changed compression policy or default route.
`NativeNeoX.enable_stream_panels(min_rows=32)` enables the candidate on
CPU-supported engines at reset; shorter batches retain original exact
row-dot behavior. Disable at reset to release the scratch. Conflicting
prefill policies are refused. FMA reduction order differs on admitted
panel shapes; quality is measured, not declared bit-identical.

## Reproduction

Compile both the exact stage and candidate `native/src/neox_executor.cpp`
with identical compiler and OpenMP settings. The standalone component
build is suitable for the NativeNeoX entry point with all symbols used;
this is not full package/CI validation. The checked stage base is
`cb36c282c66c6ad411fe12bc34b07e72d1154726`.

```sh
g++ -O3 -std=c++17 -fPIC -shared -fopenmp -DGTC_NEOX_OPENMP=1 native/src/neox_executor.cpp -o libneox.so
PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python benchmarks/stream_panel_prefill.py \
 --snapshot /local/pinned-pythia-70m --corpus /local/wikitext2-test.parquet \
 --baseline-library /local/stage/libneox.so --candidate-library /local/candidate/libneox.so --output /local/results
PYTHONPATH=src python benchmarks/stream_panel_admission.py /local/results/results.json /local/results/qualification.json
```

The corpus and model digests, raw timings, native capacity, process RSS,
qualifications and test receipts accompany the external saved checkpoint.
The benchmark uses actual EleutherAI Pythia-70M uniform INT16 body and
vocabulary weights, on fresh WikiText-2 prompts. Comparison to direct
native INT8 body and external Torch/ONNX FP32/dynamic INT8 includes quality
rejection. All exposed routes are compared under fixed calibration then
holdout, including minimum-prompt agreement (exact conservative lower
bound from total errors); median+p95 and matched prompt signs are used for
strict admission. No real model 2.8B/6.9B, general optimized serving,
quantum advantage or GPU/AMX/energy claim. ONNX comparison requests
logits only, whereas native persists its own KV; future cached serving
comparison must include each runtime's own complete cache output path.

The native synthetic contract covers mixed row precision, prefill/decode,
short exact fallback, policy rejection, bounded memory and release; the
existing native NeoX contract also passes on the strict compiler build.
Candidate is experimental and remains opt-in pending more independent
model families, hardware, corpus and hosted CI validation.

## Measured 27 December 2026 result

Host AMD EPYC 7763, AVX2/FMA, no AVX-512; two native/Torch/ONNX threads,
Torch 2.10.0+cpu, ONNX Runtime 1.32.0. No OpenBLAS native build available.
Pinned actual 70,426,624-parameter Pythia-70M checkpoint revision
`a39f36b100fe8a5377810d56c3f4789b9c53ac42`, actual checkpoint SHA-256
`ebfa4e2f18696ebd83716a0d39fe2c025f2ff8483f72a83ca59c475692fc9d15`.
Fresh 8 calibration and 8 holdout WikiText-2 prompts, three interleaved
repeats each. Shared host load was variable; read timings as this measured
run, not a dedicated-hardware guarantee.

| Prefill | Stage INT16 median ms | Stream INT16 median ms | ONNX FP32 median ms | Native p95 stage→stream ms | Stream calibration/holdout top1 | Strict same-native admission |
|---|---:|---:|---:|---:|---:|---|
| 8 all | 51.18 | 49.12 | 36.50 | 148.03→257.68 | 100%/100% | No; exact prior fallback, noisy timing |
| 64 all | 308.41 | 216.45 | 148.87 | 720.77→480.01 | 99.8047%/100% | Yes |
| 64 last | 118.79 | 69.25 | 66.52 | 340.69→247.47 | 87.5%/100% | No; calibration failed |
| 128 last | 210.12 | 107.70 | 88.93 | 336.40→181.11 | 100%/100% | Yes |

The 64-all result passes the existing paired gate (paired median speedup
1.869×, paired-round prompt sign p=.03515625), 512 holdout predictions and
NLL delta -0.00012. The 128-last result passes the same gate (paired median
2.045×, p=.00390625), eight holdout predictions and NLL delta +0.00005. The
ordinary median speedups are respectively 1.425× and 1.951×. Both include
actual complete native prefill and vocabulary output, not kernel-only timing.
The 64-last candidate and stage each miss one calibration prediction; no
admission despite promising speed. Dynamic ONNX INT8 misses quality; uniform
native INT8 has misses too. ONNX FP32 remains faster on all held-out workloads.
The 128-last all-route calibration choice of stream16 does not reproduce an
external latency win, so do not adopt it as unconstrained fastest runtime.
The conservative proof of minimum-prompt agreement is computed from equal
prompt lengths and aggregate error count: every prompt's agreement is at
least `1-total_errors/positions_per_prompt`. This proves the 64-all
calibration lower bound 63/64 and holdout 100%, without assuming error
spread. Full optional per-prompt independent replay script is supplied but
was not run in this round; exact conservative admission was executed.

The native model-vector weight capacities are unchanged at 141,448,192
bytes; stream workspace adds 131,072 bytes and total owned capacity rises
149,556,352→149,687,424 bytes (+0.0876%). There is no storage reduction
versus the equivalent native weights. Separate fresh-process 64-all
resource workers using resident safetensors loading (native) measured:

| Route | Warm resident RSS MiB | Process peak MiB |
|---|---:|---:|
| stage native16 | 634.66 | 674.06 |
| stream16 | 633.70 | 698.96 |
| Torch FP32 | 778.01 | 894.54 |
| ONNX FP32 | 797.20 | 897.47 |

The warm RSS variation between two native workers is small and not a
same-native saving claim; candidate peak is ~3.7% higher than stage in
these fresh processes. Candidate resident footprint is substantially lower
than the FP32 external routes here, but the worker startup paths differ
and timing was not compared across these separate workers. These are whole
process RSS measurements including runtime libraries, not allocator totals.

The candidate and baseline were separate identically compiled native
component libraries; strict warning-enabled candidate + corpus score build
passed existing native NeoX contract (exit0), and new mixed precision
contract passed 12 prefill+decode cases, exact fallback and policy guards,
max absolute error `7.7486e-7`. No hosted CI or remote changes.

## Stage import

The source now lives at the native and Python entry points of this repository,
and the receipts and Linux x86-64 binaries are archival evidence. Use the
original pinned model/data hashes to replay. Libraries are CPU-specific
artifacts, not the default installed runtime. The stage import re-ran the
existing native NeoX contract, the new mixed-precision stream contract
(12 cases, max absolute error 7.7486e-7), and 38 structured simulator tests;
all passed locally. No hosted CI or larger model result is inferred.
