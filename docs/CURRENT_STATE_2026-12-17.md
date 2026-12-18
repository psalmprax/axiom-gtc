# AXIOM-GTC — technical checkpoint, 2026-12-17

## Repository and validation identity

- Repository: psalmprax/axiom-gtc; [draft PR #2](https://github.com/psalmprax/axiom-gtc/pull/2).
- Integration base: `stage` at `0ffd4e77e49aaa9b533540b1da79912a41839828`; not modified by this continuation.
- Fully validated core checkpoint: `2489f82626c47e2b2f42f7a9e97f35702de5bb71`. [PR 16/16](https://github.com/psalmprax/axiom-gtc/actions/runs/50170312460), [push 16/16](https://github.com/psalmprax/axiom-gtc/actions/runs/50170306147), [Pythia-1B corpus smoke 1/1](https://github.com/psalmprax/axiom-gtc/actions/runs/50170306091).
- New implementation snapshot (before this documentation-only commit): `03d7ee753672170a713776da6c62751d03bf60c0`. Core exact-head tests queued at recording. No new implementation is promoted on the basis of its predecessor's CI.
- Historical reference ABI 10 and G0 release evidence remain in existing documentation. This continuation contains experimental neural/compiler capabilities in addition to the reference exact-arithmetic core.

## Implemented codebase

| Workstream | Implemented scope | Boundary |
|---|---|---|
| Reference mathematical engine | Exact integer/rational sparse and dense contraction, modular/CRT arithmetic, bounded Smith and chain certificates, geometric costs, native CSR and prepared plans | Bounded inputs and search; no general number-field, physical-cost or theorem certification |
| Compiler | Checked integer SSA, common-expression discovery, native code generation and GCC/Clang/Rust/LLVM candidates; optional MLIR lowering; bounded chain and identity optimization | Finite operator domains; not a universal model compiler |
| Structure discovery | Sparse, low rank, rational, Kronecker, Toeplitz/circulant, repeated rows, hierarchical tiles, TT/Tucker and bounded recurrence/identity routes | Exact checked representations, finite rank/shape limits; arbitrary pretrained weights need not compress |
| Native model execution | C++ GPT-NeoX default-RoPE/GELU subset, Rust and C++ latent transformer, mixed INT4/8/16/FP32, persistent KV, selected logits, AVX2/VNNI residual path, optional bounded BLAS | Architecture-specific and quality-policy-specific; no blanket acceleration claim |
| Checkpoint and quality | Sharded safetensors, streaming body transfer, packed vocabulary, fixture/corpus and competitive quality admission | Trusted architecture factory; no cryptographic provenance or universal quality guarantee |
| Training | Real-corpus latent and distillation experiments, adaptive factors, activation-weighted SVD, covariance fitting, shared dictionaries, distributed factor gradient experiment | Partial pretrained projection training; not full pretrained model retraining |
| Numerical verification | Independent coefficients, rational error graphs and intervals, bounded recorded native outputs, signed integer overflow and scalar/FMA error bounds | Conditional algorithm/recorded-output evidence; not instruction-level proof of arbitrary compiled inference |
| Hardware | CPU scalar/SIMD, permission-gated AMX and experimental CUDA code/harnesses | No AMX/GPU result without execution on appropriate hardware |

## Verified quantitative evidence

### Latest quality-admitted Pythia-70M INT16 tier

Source: [run 50169750112](https://github.com/psalmprax/axiom-gtc/actions/runs/50169750112), job 154714316986, commit 3c1dc3e. Pinned model revision a39f36b100fe8a5377810d56c3f4789b9c53ac42; pinned WikiText-2 revision 00aa25585682d4957f9e86edc73f59be7419af99 and test-file digest 3ee89cd6a2ab912afd5d01e98867b46a67d9ec7a9eca0910e5e4c3cdd4cc1925. Three independent 65-token windows at offsets 8192, 16384, 32768, two threads. Median latency in ms, cache setup excluded.

| Workload | ONNX FP32 | ONNX dynamic INT8 | Best admitted native | Native top1 |
|---|---:|---:|---:|---:|
| 8 token full logits (24 positions) | 8.634 | 3.228 | 9.172 | 100% |
| 64 token full logits (192 positions) | 29.041 | 11.169 | 34.757 | 100% |
| 64 token last logit (3 positions) | 16.543 | 6.782 | 19.954 | 100% |
| Cached decode (3 positions) | 5.852 | 2.392 | 2.413 | 100% |

Native decode 2.425x faster than ONNX FP32, not faster than ONNX INT8. ONNX INT8 failed the 95% aggregate/worst-prompt top1 and .02 NLL gates. ONNX FP32 wins all three prefill workloads under these gates. Native logical weights 142,604,544 B versus ONNX FP32 serialized graph approximately 281.76 MB; these are different storage concepts, not RSS. 4,095 scored prefix targets: dense NLL 4.56593330765, native 4.56590344216, delta -0.00002986549; dense RSS 1,029,640 KiB, native 858,684 KiB; elapsed 6.0536 vs 6.4705 seconds. Different logit projection policies are reported; no general speed/accuracy claim.

Prior mixed INT4/8/16-vocabulary policy still fails the independent prompt gate despite bounded prefix corpus NLL admission. Do not select solely on short fixture or corpus-average NLL. Larger-model runs in this workflow remained in progress at recording; prior Pythia-2.8B fixture measurements must not be generalized to this INT16 policy or to near-7B models.

### Latest partial pretrained factor adaptation

Source: [run 50170025393](https://github.com/psalmprax/axiom-gtc/actions/runs/50170025393), commit 46ea9e2. All-block experiment: six of 24 candidate projections admitted. Original targeted dense weight bytes 75,497,472; fixed factors 75,210,752; adaptive 74,440,704 (1.40% below original, 1.02% below fixed). Independent test 2,048 targets: fixed NLL 5.155369341, adaptive 5.127137214, accuracy 21.63% vs 21.48%. Dense-reference validation passed in both. The single-projection experiment rejected all candidates; the three-block experiment admitted one projection and no rank reduction. These are bounded adaptation results; neither overall model parameter savings nor training-speed superiority is implied.

## New corrective implementation in this continuation

| Commit | Implementation | Validation required |
|---|---|---|
| [9f864b8](https://github.com/psalmprax/axiom-gtc/commit/9f864b860382e63955d31b694a019e9fde687cf4) | Configurable bounded 32..1024-row BLAS tiles, 8 MiB scratch cap, parallel unpack, workspace receipt; compare 128/512 rows on 12 fixed held-out windows | Numeric parity, actual latency, scratch and quality admission |
| [3e74a97](https://github.com/psalmprax/axiom-gtc/commit/3e74a97b0c98b301361806eb5f2d3a5a19d8b180) | Wide sampled covariance factorization using thin SVD, measured global execution selector with payload cap and independent holdout | Exact reference checks and actual pretrained adaptation, no reselect on holdout |
| [03d7ee7](https://github.com/psalmprax/axiom-gtc/commit/03d7ee753672170a713776da6c62751d03bf60c0) | Independent rational interval GPT-NeoX oracle with unit-frequency rotary, causal attention, LayerNorm and GELU; recorded native output error checker | Tiny fixed-sequence native parity and corrupted-output rejection; broader rotary and compiled proof outstanding |

The earlier missing optional Transformers dependency and joint-vocabulary source-identity regression were corrected; both prior core and joint-corpus smoke tests now pass. This does not certify the above new commits.

## Remaining engineering and research register

| Priority | Limitation | Concrete acceptance criterion |
|---|---|---|
| Critical | Long prompt prefill still slower than admitted ONNX FP32 | Same-run quality-admitted median and tail latency across 8/64/longer prompt sizes, multiple seeds/machines, report peak RSS and scratch; select only measured winner |
| Critical | Decode superiority coverage limited | At least broader held-out windows and multiple cache lengths, real persistent-cache teacher forcing, matched thread budget, independent corpus quality |
| Critical | Latest integration unvalidated | Exact-head PR and push core pass; smoke/model/training evidence complete; fix failures; do not merge on a previous head |
| High | General mathematical discovery and algorithm choice | Verified global/local portfolio; calibration timing and untouched holdout; explicit byte/work bounds; no claim of exhaustive optimality |
| High | Compiled/runtime numerical certification | Extend bounded independent replay across rotary dimensions, nonlinear and cached execution; validate arithmetic environment and actual outputs; full instruction-level proof remains research |
| High | Modest pretrained factor compression | Wide covariance candidates, multiple layers and independent validation/test; compare whole-model storage, time including search, and rejected candidates; unrestricted full-model training not achieved |
| High | Deployment hardening | Full allocator/peak RSS accounting, checkpoint provenance, fuzz/sanitizer coverage, cross-platform packaging, license and independent review |
| Research | Universal structure discovery, arbitrary graph and pretrained transformer proof | Define finite falsifiable domains; no promise of general solution |

### External blockers (not implementation-completion claims)

- Actual CUDA tensor-core evaluation on suitable GPU.
- Actual AMX measurements with CPU/OS permission.
- Near-7B pretrained end-to-end execution with adequate memory and a pinned revision.
- Dedicated calibrated energy/resource measurements, independent hardware repeats.
- Independent external review and deployment/branch-protection permissions.

Do not mark these as passed based on an implemented harness, a skipped job or a synthetic test. See [historical H68–H85 evidence](h68-h85.md), [master TODO](../TODO.md), and [limitations](../LIMITATIONS.md).

## Reproduction (Linux CPU; optional dependencies)

Use exact commit and pinned dependencies in the corresponding workflow. For core builds:

```bash
cmake -S native -B build/native -DCMAKE_BUILD_TYPE=Release
cmake --build build/native --parallel 2
GTC_NATIVE_LIBRARY="$PWD/build/native/libaxiom_gtc_native.so" PYTHONPATH=src \
  python -m unittest discover -s tests -p 'test_hybrid*.py' -v
```

For the independent pretrained comparison, use the native-mixed-evidence workflow's prepared bundle and pinned model/corpus. The benchmark `benchmarks/onnx_native_model.py` now includes the 512-row candidate and expanded held-out windows. The previous timing values above belong to the three-window checkpoint and should not be pooled with the new workload. For training, use `benchmarks/pretrained_factor_adaptation.py --layers 6 --projections all --steps 32`. Model downloads and actual run time depend on available resources. New results must be tied to the exact implementation SHA and workload.

### CI dependency follow-up
Intermediate push run [50176152289](https://github.com/psalmprax/axiom-gtc/actions/runs/50176152289), job 154736684247, failed the pretrained hybrid smoke on an HTTP 429 from Hugging Face when resolving the pinned SmolLM2-135M revision. This was not a demonstrated arithmetic or kernel regression. Bounded retry for transient HTTP responses (429, 500, 502, 503, 504), preserving exact revision/filter arguments and caller checksum checks, was added after the documented implementation snapshot. Respect Retry-After up to 60s; propagate nontransient/exhausted failures. No skipped-download pass. Fresh exact-head CI remains necessary.

## Continuation update: expanded 12-window evidence and implementation corrections

The validated reference point remains `2489f82` (32/32 core plus Pythia-1B smoke). Latest previously documented implementation `82cea9c851366c927eaae84c13296cf76ef37841`: core PR and push still queued when inspected; native mixed evidence 3/6 completed, the three 2.8B jobs pending; training CPU completed, AMX skipped. Do not equate older completed CI with this head.

### Repeated Pythia-70M INT16 benchmarks (12 windows)

The prior three-window result is superseded for coverage by two completed 12-window measurements, not averaged together. The same 95% aggregate/worst-prompt agreement and .02 NLL gates apply. 96 short prefill positions, 768 full prefill positions, 12 last-logit positions, 12 cached decode positions. Same-run medians in milliseconds:

| Workload | 9f864b8 ONNX FP32 | 9f864b8 best native | 82cea9c ONNX FP32 | 82cea9c best native |
|---|---:|---:|---:|---:|
| 8 token full | 12.205 | 15.309 | 7.673 | 9.655 |
| 64 token full | 64.483 | 61.396 | 29.854 | 29.597 |
| 64 token last | 34.586 | 34.005 | 14.679 | 24.026 |
| Cached decode (8 past) | 7.791 | 4.016 | 5.910 | 2.524 |

Sources: [run 50176152259 job 154736683937](https://github.com/psalmprax/axiom-gtc/actions/runs/50176152259/job/154736683937) and [run 50177405650 job 154741051622](https://github.com/psalmprax/axiom-gtc/actions/runs/50177405650/job/154741051622). The second job recorded 100% agreement in every native INT16 workload. Decode acceleration vs ONNX FP32 repeats at 1.94x and 2.34x. ONNX INT8 failed the quality gate. In the first run native 64-full was slightly slower than explicit PyTorch (61.396 vs 61.226 ms), in the second native BLAS512 won 64-full by a narrow margin. Last-logit prefill victory did not repeat. Do not infer robust prefill superiority, general accuracy, or significance from small differences or repeated measurements on shared runners. Earlier cached comparisons supplied a dense-reference cache to ONNX INT8; native used its own cache. The new benchmark fixes this distinction; those new results are not available yet.

### Wider covariance experiment

[Run 50176413509](https://github.com/psalmprax/axiom-gtc/actions/runs/50176413509), commit 3e74a97: six of 24 targeted projections admitted in all-block experiment, fixed 75,210,752 B, adaptive 74,440,704 B vs 75,497,472 B dense targeted weights. 2,048 independent targets, fixed test NLL 5.150385, adaptive 5.126472; test accuracy 21.63% vs 21.53%. Dense-reference validation admitted both. The single-projection experiment rejected all candidates; three-block experiment admitted one without subsequent rank reduction. No overall model compression or full pretrained training speed claim.

### New implementation snapshot (before this documentation/baseline update)

| Commit | Implementation | Acceptance boundary |
|---|---|---|
| [c4da2c2](https://github.com/psalmprax/axiom-gtc/commit/c4da2c27eda038cf69e99209250d7fab726d7cd0) | Precision-specific ONNX prefix cache, 8/48/128-token cached tests, 128-token last-logit prefill, p95 and native vector-capacity receipt | Model comparison and native integration pending; setup excluded; capacity not process RSS |
| [073250b](https://github.com/psalmprax/axiom-gtc/commit/073250b01aa93bdd28a343a6e6fb3a71d202e052) | Multi-frequency rotary intervals, smallest admitted pretrained rank across bases, exact-row holdout overlap rejection | Isolated rotary math checks passed (160 frequency/angle cases, 320 sine/cosine comparisons against 100-digit numerical reference); actual native multi-frequency cached-output tests pending |
| [ab0f34c](https://github.com/psalmprax/axiom-gtc/commit/ab0f34c05a580a79fd0372167967c3039eb46b9a) | Opt-in final-layer post-QKV pruning for selected logits, full cache retained, residual scratch release | New parity tests for INT16/FP32, both residual modes, multi-block ranges and continuation; performance pending |

This documentation/baseline update also gives the explicit ONNX/PyTorch last-logit baseline the same final-layer dependency reduction; comparison must not credit the native implementation for an optimization withheld from the baseline. Prefix graph retains complete cache. New workload uses distinct per-precision prefix graphs, not older dense-cache results. New 128-token last-logit candidate and native capacity receipts include explicit buffer categories but exclude allocator, object, external BLAS and process-level overhead.

### Revised next acceptance gates

1. Confirm exact-head core PR/push and all required model evidence, including download-retry handling. A queued job or skipped AMX run is not a pass. Do not merge on a previous checkpoint.
2. Benchmark pruned native versus equally pruned explicit baselines, full and last-logit outputs and varied cache depths. Verify numerical parity and report latency median/tail and own-prefix cache policy.
3. Improve pretrained compression without weakening dense validation or using test data for rank selection. Wide covariance and smallest-rank search are implemented; measured savings still modest. Full-model training remains open.
4. Broaden bounded mathematical discovery and certified execution; exact-row disjointness is not a statistical guarantee of independent samples, and interval certification remains tiny fixed sequences, not instruction-level proof.
5. Native capacity receipt improves memory visibility; physical peak allocation, allocator/GMP and external BLAS overhead, packaging, security isolation, license, sanitizer/fuzz breadth and external review remain open.
6. Hardware blockers unchanged: suitable GPU, AMX permission/hardware, near-7B execution, dedicated energy and independent hardware measurements. No unsupported performance or theorem claim.

## Continuation checkpoint — 2026-12-18

### Exact repository status at recording

- Integration branch remains `stage` at `0ffd4e77e49aaa9b533540b1da79912a41839828`; draft PR #2 continues on `feature/native-transformer-continuation`.
- Last fully validated core checkpoint: `2489f82` (16/16 PR, 16/16 push, 1/1 Pythia-1B corpus smoke).
- `82cea9c`: [push core](https://github.com/psalmprax/axiom-gtc/actions/runs/50177405631) 15/16 successful, one incomplete; PR core queued. [Native model evidence](https://github.com/psalmprax/axiom-gtc/actions/runs/50177405650) 3/6 complete; three 2.8B jobs outstanding. [Training](https://github.com/psalmprax/axiom-gtc/actions/runs/50177405671) CPU completed, AMX skipped. Skipped hardware is not validation.
- `4561fc1`: [PR core](https://github.com/psalmprax/axiom-gtc/actions/runs/50180101434), [push core](https://github.com/psalmprax/axiom-gtc/actions/runs/50180094891) and [new cache benchmark](https://github.com/psalmprax/axiom-gtc/actions/runs/50180094867) queued when inspected.
- Current implementation snapshot before this documentation commit: `4b6b0c1325d06de43384d434e48f9de1cc1f3b4b`; [PR core](https://github.com/psalmprax/axiom-gtc/actions/runs/50183747916), [push core](https://github.com/psalmprax/axiom-gtc/actions/runs/50183738096) and [native evidence](https://github.com/psalmprax/axiom-gtc/actions/runs/50183738093) queued. Do not equate older CI or isolated tests with a successful exact-head build.

### Consolidated metric register (previous verified measurements; no new full-model speed claim)

| Metric | Value | Scope |
|---|---:|---|
| Pythia-2.8B best tested decode acceleration | 5.76x | Matched PyTorch FP32 fixture; 95.83% top1 |
| Pythia-2.8B quality-admitted peak RSS reduction | 72.24% | Prior measured fixture |
| Pythia-2.8B aggressive peak RSS reduction | 80.27% | Failed 95% top1 gate; not the admitted policy |
| Pythia-70M INT16 decode acceleration | 2.43x, 1.94x, 2.34x | Prior 3-/12-/12-window ONNX FP32 comparisons, not pooled |
| Pythia-70M INT16 top1 | 100% | Latest completed 12-window comparison: 96/768/12/12 positions by workload |
| Pythia-70M INT16 prefix corpus NLL delta | -0.00002986549 | 4095 targets; not an unrestricted accuracy guarantee |
| Pythia-1B peak RSS reduction | 77.5% | Earlier matched fixture, 100% top1 |
| Full WikiText-2 prior packed perplexity degradation | +0.66% / +1.24% | Pythia-70M / SmolLM2-135M; 593706 total targets across tokenizers |
| Exact structured logical storage reduction | Up to 99.90% | Exactly structured synthetic matrices; no process RSS implication |
| Exact arithmetic compiled speed vs NumPy | 4.26x | Earlier bounded circuit fixture |
| Custom latent parameter reduction | 68.77% | Separate custom model, not pretrained compression |
| Pretrained adaptive targeted weight savings | 1.40% | Six admitted of 24 candidate projections; not whole-model savings |

Own-precision prefix-cache and equally pruned baseline results remain pending. Earlier decode numbers use the previous cache benchmark policy; do not claim new optimized-baseline superiority from them. Prefill remains inconsistent, particularly 8-token and last-logit workloads.

### New work in this batch

| Commit | Implementation | Evidence status |
|---|---|---|
| [944540c](https://github.com/psalmprax/axiom-gtc/commit/944540c312e1d0356910a2e358b3e6f11bbb18a7) | Transactional residual policy, execution ABI rollback, scalar-tail pruning, dependency-free native contract test added to release and ASan/UBSan CTest | Integrated build and sanitizer run pending |
| [2856ece](https://github.com/psalmprax/axiom-gtc/commit/2856ece28a3c84683e151c8c53c9df9a22d29f37) | Exact proportional-row dictionary, independent final pretrained validation audit, whole-model parameter-byte accounting, nonfinite gradient rejection | Isolated dictionary arithmetic reproduction passed; model/CI evidence pending |
| [4b6b0c1](https://github.com/psalmprax/axiom-gtc/commit/4b6b0c1325d06de43384d434e48f9de1cc1f3b4b) | Strict bounded GPT-NeoX FP32/INT16 recorded-output receipts, immutable output, replay and corruption rejection, disjoint calibration/holdout runtime confirmation | New native and model tests pending |

The proportional dictionary computes one dot product per primitive row and applies an integer multiplier to each output. Isolated reproduction of the new code with its bounded domain helpers, deterministic random seed 42, four random INT16 activation batches of seven rows per matrix:

| Shape | Dense INT8 bytes | Dictionary bytes | Unique primitive rows | Reduction |
|---|---:|---:|---:|---:|
| 513 x 256 | 131328 | 12836 | 21 | 90.2260% |
| 1024 x 1024 | 1048576 | 73760 | 34 | 92.9657% |
| 256 x 4096 | 1048576 | 115744 | 14 | 88.9618% |

All 12 exact execution comparisons and 3 changed-coefficient rejection cases passed. Fixture includes zero row and signed INT8 minimum. These are isolated synthetic arithmetic checks, not full repository tests, not pretrained compression or measured runtime acceleration. Local full-repository clone was attempted but failed DNS resolution of github.com; authenticated connector writes succeeded. No unexecuted C++ test is reported as passed.

### Updated limitation and acceptance register

| Area | Work completed | Remaining requirement |
|---|---|---|
| Native prefill and decode | Earlier selected-logit/pruned execution plus scalar-tail completion and fair benchmark | Actual exact-head parity, quality and latency, including 8/48/128-token cache workloads and matched baseline. No repeatable all-workload prefill superiority yet |
| Runtime selection | Six calibration windows and six disjoint within-run confirmation windows; never choose a new winner based on confirmation failure | Execute current benchmark and report confirmation outcomes; prior windows were used in historical development, not new independent external evaluation |
| Native robustness | Transactional residual setup, rollback of position/counters, scratch release and C++ sanitizer-covered contract test | Execute sanitizer tests; broader fuzzing, allocation-failure tests, cross-platform packaging and physical allocator/RSS measurement |
| Global mathematical discovery | Primitive proportional dictionary complements existing verified exact portfolios | Integrated tests, measured selection and wider structure/graph search; universal discovery not established |
| Mathematical certification | Bounded strict GPT-NeoX FP32/INT16 receipt and independent replay | Actual native replay tests, broader model/input domains and instruction-level/whole-runtime proof; binary hash is provenance only |
| Pretrained adaptive training | Separate 1024-target validation audit not used in search or training, whole-model byte receipt and finite gradient guard | Actual audit acceptance and substantially greater compression; unrestricted full-model training remains open |
| Exact-head CI | Previous fully validated reference, fresh workflows queued | Pass current PR/push core and relevant model/training/benchmark jobs; resolve actual failures before merge |
| External blockers | Experimental GPU/AMX/large-model/energy harnesses exist | Suitable hardware, permissions, near-7B execution, dedicated energy and independent review remain required |

The new engineering work addresses concrete implementation and validation gaps without weakening existing numerical thresholds. It does not claim all open research or hardware problems have been solved. Keep draft PR and stage unchanged until exact-head validation; do not treat additional untested features as a substitute for regression evidence.

## Subsequent continuation (2026-12-18)

See [local integrated validation, newer historical model evidence, measured proportional-discovery acceleration and independent latency receipts](VALIDATION_2026-12-18.md). The previous local clone blocker is resolved; exact-head remote CI and heavyweight dependencies/hardware remain separate acceptance gates.
