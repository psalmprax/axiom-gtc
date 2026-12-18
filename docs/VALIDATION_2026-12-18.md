# AXIOM-GTC continuation: local validation and measurement integrity — 2026-12-18

Base implementation inspected: `05e035144d07475919eee46720cc194a8d02e4da` on draft [PR #2](https://github.com/psalmprax/axiom-gtc/pull/2). Stage remains `0ffd4e77e49aaa9b533540b1da79912a41839828`.

## Recovered local validation

Direct clone now works with the environment's trusted proxy CA; no TLS verification was disabled. CMake is absent, so the native shared library was compiled directly from the same ten C++ translation units (GCC 14.2, C++17, GMP, pthreads, optional OpenMP, `-Wall -Wextra -Wpedantic -Werror`, release `-O3 -DNDEBUG`). OpenBLAS was unavailable. Both standalone native contracts passed. Both also passed with a separate `-O0 -g -fsanitize=address,undefined -fno-omit-frame-pointer` build. LeakSanitizer failed due to the container tracing restriction, so the two sanitizer contracts were rerun with `ASAN_OPTIONS=detect_leaks=0`. This is not leak validation, CMake/package-install validation, Rust validation or a full sanitizer Python run.

Python 3.12.16 / NumPy 2.3.5: the original exact checkout's unittest discovery ran 476 tests, 403 passed, 73 skipped, 0 failures/errors (50.806 seconds). Optional PyTorch/Transformers and other unavailable capabilities account for skips; there was no local pretrained evaluation. This restores integrated CPU validation of the available domain, not the complete CI matrix.

Final revised source regression: 478 tests discovered, 405 passed, 73 skipped, 0 failures/errors (54.002 seconds); compileall and git diff --check passed. Native source was unchanged from the locally built checkout.

## New corrective work

- Bounded vectorized block normalization for exact proportional rows, preserving primitive row ordering, scales, representation and independent verification; scalar division per row avoids the wide-matrix broadcast division slowdown. New test covers zero rows, signed minimum, noncontiguous input, and 128-row boundaries.
- Held-out performance receipts compare the fixed quality-confirmed candidate to a predefined ONNX FP32 baseline; report median and p95 ratios and count prompt-level median wins. A quality-confirmed candidate is not labeled faster unless both median and p95 improve against a quality-admitted baseline. Missing/invalid/unmatched samples fail closed; no holdout reselection. Pooled selection explicitly marked descriptive. Existing quality thresholds unchanged. Actual ONNX model benchmark must still run.
- Added `benchmarks/scaled_dictionary_discovery_ab.py` and machine-readable [measurements](scaled-dictionary-discovery-2026-12-18.jsonl). Run `PYTHONPATH=src OPENBLAS_NUM_THREADS=2 python benchmarks/scaled_dictionary_discovery_ab.py` from repository root. This executes baseline Python from the trusted historical commit against the current implementation; use only trusted source revisions.

### Local synthetic discovery benchmark

AMD EPYC 9V74, NumPy 2.3.5, seed 42, 11 alternating-order samples per arm; median includes discovery and verification. Identical dictionary representation on all structured fixtures and identical rejection on random unstructured weights. Measured discovery latency, not inference acceleration or whole-model memory reduction. Shared CPU host and concurrent regression execution can affect timing.

| Matrix | Baseline ms | Current ms | Speedup |
|---|---:|---:|---:|
| 513 x 256 | 4.396 | 1.738 | 2.53x |
| 1024 x 1024 | 15.592 | 7.354 | 2.12x |
| 256 x 4096 | 12.775 | 8.548 | 1.49x |
| 4096 x 256 | 27.839 | 11.268 | 2.47x |
| 1024 x 1024 (unstructured) | 16.191 | 9.182 | 1.76x (rejection) |

## Newly completed historical pretrained evidence (not this head)

[82cea9c push core](https://github.com/psalmprax/axiom-gtc/actions/runs/50177405631) now 16/16 jobs successful. [Native model evidence](https://github.com/psalmprax/axiom-gtc/actions/runs/50177405650) 5/6 jobs completed successfully, one in progress at inspection. Exact `05e0351` push core [50184091436](https://github.com/psalmprax/axiom-gtc/actions/runs/50184091436) all 16 queued at inspection; no exact-head PR runs returned. Do not equate older results with this head.

The completed [Pythia-2.8B quality job 154741051693](https://github.com/psalmprax/axiom-gtc/actions/runs/50177405650/job/154741051693) on `82cea9c`, pinned model revision `2a259cdd96a4beb1cdf467512e3904197345f6a9`, compared 24 distinct teacher-forced fixture positions, 48 decode samples, two requested native threads. The native residual-integer-prefill policy passed both fixture and 2,047-target pinned WikiText-2 prefix corpus admission. This is repeat evidence for a specific policy, not the historical best or a general full-corpus result.

| Metric | Dense | Native residual prefill |
|---|---:|---:|
| Fixture median decode ms | 320.495 | 162.771 (1.97x) |
| Fixture median prefill ms | 955.857 | 468.660 (2.04x) |
| Fixture peak RSS KiB | 14,774,040 | 4,305,160 (70.86% lower) |
| Fixture top1 agreement | reference | 95.83% |
| Corpus NLL | 3.051527813 | 3.063947121 (+0.012419309) |
| Corpus peak RSS KiB | 12,166,208 | 4,486,356 (63.12% lower) |
| Corpus elapsed seconds | 87.885 | 205.399 (2.34x slower) |

Corpus compares different logit projection policies (`all_logits` vs `selected_range`), so the elapsed and RSS numbers are measured process outcomes, not a pure kernel comparison. Notably the other completed 2.8B job [154741051785](https://github.com/psalmprax/axiom-gtc/actions/runs/50177405650/job/154741051785) had 95.83% fixture agreement but all compressed arms failed the .02 corpus NLL threshold (roughly +.035); dense was the only admitted route. Fixture-only speed does not justify deployment.

## Remaining acceptance gates

Exact-head PR/push CI; actual expanded prefill, long-cache and independent timing evidence; pretrained factor-training audit; whole-model training; broader mathematical certificate and graph domains; physical memory/allocator measurement and more fuzzing/packaging. External blockers: dedicated GPU/AMX/near-7B and energy hardware, independent review. No new blanket speed or quality superiority, no merge into stage.

## Prompt-paired latency acceptance

The matched NeoX benchmark now rotates route order across prompts and repeats,
reports the fixed calibration choice against both ONNX FP32 and dynamic INT8,
and counts one timing vote per holdout prompt, not one vote per repeat.
For each prompt, take the median ratio of paired-round baseline and candidate
latencies. The stricter diagnostic requires an admitted baseline, lower pooled
median and p95, at least 1.05x median paired speedup, and a one-sided sign test
at 0.05 (ties count against passage). This is conditional on the independence of
prompt signs and is not a familywise or cross-machine significance claim.
No holdout reselection, default routing changes or full-corpus claims.
