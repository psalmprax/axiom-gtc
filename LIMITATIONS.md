# Supported scope and known limitations

[Sustained inference, resident 6.9B and training validation](docs/SUSTAINED_VALIDATION_2026-12-18.md) records the latest measured results and remaining acceptance gaps. See the [earlier workload checkpoint](docs/WORKLOAD_VALIDATION_2026-12-18.md) for the previous baseline.

**Earlier continuation register:** [2026-12-17 technical checkpoint](docs/CURRENT_STATE_2026-12-17.md) separates verified scope, new experimental implementation, open engineering/research objectives and external hardware blockers. The reference baseline notes below are historical and remain applicable to their stated scope.

Verified reference baseline 0bbdcb9, ABI 10, all five jobs passed (49429609022). Integer sparse speed repair 333c6c7 exact-head CI passed (49431985712). Binary CSR candidate ee58b13 exact-head CI passed (49433930949). Adaptive row candidate ec58b09 has 121 local tests plus final focused checks; exact-head remote validation pending at recording. Follow-up sparse performance work is subject to the [finite G0 release gate](docs/G0_RELEASE_GATE.md). This register is not a claim that all future research is a release blocker.

## NEXUS-QEC research additions

See [R6–R14 scope and validation](docs/NEXUS_QEC_RESEARCH_SCOPE.md). The new native kernels are built and tested separately from the reference ABI. The R14 signed Walsh implementation is float64 and does not provide extreme-tail exact probability certificates. Exact-frame dispatch is bounded by representation resources and 256 qubits; MPS dispatch is bounded to 64 qubits and can truncate. No physical device or arbitrary ten-million-qubit state is validated by these components.

## Supported contract

Linux, trusted callers and libraries, bounded exact rational/integer kernels. Dense and coordinate-sparse tensors: rank <=16; at most 100,000 stored entries; dimensions <=100,000. Coefficients <=4096 bits; Smith form <=32x32; chains <=128 matrices. Operation-specific budgets may reject otherwise valid mathematical inputs. Input/output byte ceilings count encoded coefficient payloads, not allocator usage. Joint planner minimises arithmetic work under a logical live-entry cap, then peak entries, only within the resident-input, whole-matrix, depth-first binary model and when search completes. Search exhaustion is not infeasibility. No partial result on rejection.

## Engineering backlog

| ID | Open scope |
|---|---|
| N01 | Full allocator/GMP limb and scratch accounting, intermediate and parent memory; use process containment rather than shared-library process-global allocator hooks. |
| N02 | Rust consumer and checked kernel are implemented and CI-verified; larger Rust engine is optional and deferred until profiling establishes a need. |
| N03 | Borrowed contiguous int64 batched-dot input exists; general tensor/rational binary input and owned output/batching remain open. |
| N04 | Linux worker caps CPU/address space/transfers/time and kills its process group on timeout; not a security sandbox. Raw C pointers require trusted readable memory, borrowed inputs cannot be mutated concurrently; filesystem/network, escaped descendants and GMP failure remain outside guarantees. |
| N05 | verify-local.sh now gates every prepared CSR chain batch kernel: a scalar reference build (GTC_DISABLE_BATCH_SIMD) must match the AVX-512 build exactly for 1..128 vectors and both int32 paths, and the batch kernels run under ASan/UBSan through Python. Full-ceiling exhaustion witnesses, broader fuzzing and maintainable source review remain open. |
| N06 | Linux native install and Python/Rust CI verified; native wheels, cross-platform builds, license/SBOM review and branch protection pending. |
| N07 | Physical data-movement/bandwidth, allocation and energy cost calibration; geometric cost and logical entries are not physical metrics. |
| N08 | Competitive performance remains unproven: [frozen sparse comparison](docs/SPARSE_BENCHMARK.md) shows 1.45–2.98x improvement over our prior rerun but ~3.28x slower than SciPy on the largest case. General rational/tensor, larger and independent performance holdouts remain open. |
| N09 | Byte budgets select the contraction kernel: with the default budgets a certified rank-two int64 product uses the binary CSR kernel and binary byte accounting; any custom byte budget routes every contraction to the GMP kernel and decimal-text accounting (see `NativeEngine.contract_sparse`). Results are identical; budget meaning and speed differ. One budget semantics across kernels remains open. |

## Mathematical backlog

| ID | Open scope |
|---|---|
| M01 | Certified int64 matrix path with internal compressed rows is implemented; persistent typed int64 CSR implemented; general rational CSR/CSF, adaptive workspaces, fill-in-aware selection and conversion costs remain open. Current exact matching-product heuristic does not optimise elapsed time or RSS; accumulation order can affect resource rejection. |
| M02 | Scalable SNF/coefficient-growth mitigation; bounded D=UAV verifier exists, no scalable algorithm. |
| M03 | Correlated p-adic uncertainty, automatic precision refinement beyond exact-source reevaluation, unrestricted precision and number fields. |
| M04 | Tight higher-dimensional certified normalized width; raw coarse 1–16D bounds and planar restricted cost are not general ETG. |
| M05 | General Euclidean tensor spectrum. |
| M06 | General arithmetic tensor geometry and number-field tensor families. |
| M07 | Adelic tensor comparison; scalar rational product formula is not a tensor theorem. |
| M08 | Proposition-level proof audit and formal verification; certificates and scope notes are not a proof of the preprints. |
| M09 | General arithmetic-domain optimisation; bounded direct/modular integer dot with reconstruction is implemented, not an optimal domain selector. |

See [mathematical scope](docs/MATHEMATICAL_SCOPE.md), [historical detailed audit](https://github.com/psalmprax/axiom-gtc/blob/812b695b44f5a56e9e83a595bccb9901f60e7b3c/docs/FOUNDATION_LIMITATION_AUDIT.md) and [TODO](TODO.md). The historical audit remains available with its original claims and acceptance criteria; no open category is silently closed.

## External dependencies

GitHub access/source import resolved. Local Rust compiler unavailable in earlier environment; hosted Rust CI succeeded. FPGA equipment, independent mathematical review and public licensing decision remain external dependencies or decisions. Direct git networking may be unavailable locally; connector publication works. Do not confuse these with implementation defects. Reference releases are governed by the finite gate; G3 compiler, ISA and hardware claims remain unimplemented.

Binary CSR limits count logical row offsets, indices and coefficients, not output capacity, vector capacity, process memory or all intermediate allocations. Largest end-to-end fixture 54.13 ms vs SciPy 34.22 ms; prepared CSR 3.05 ms vs SciPy 1.79 ms. Three repeats per condition; prior baseline comparison across runs. See docs/SPARSE_BENCHMARK.md.

Adaptive row selection and structural live-entry proof reduce redundant work, but thresholds are heuristic; full allocator accounting, persistent output workspace and wide/hypersparse/rational optimisation remain open. Matched warm-process largest fixture 17.54 ms vs SciPy 19.14 ms conversion-inclusive; prepared 2.13 ms vs SciPy 1.88 ms. Five repetitions, noisy host, no general competitive claim; separate from fresh-process timings. See docs/SPARSE_BENCHMARK.md.

Bitset CSR candidate 56a7675 improves eight isolated direct-native A/B median timings (up to 2.70x); no new full API, RSS or SciPy result. Tighter symbolic output reservation may allocate more upfront; persistent workspace and native-owned output remain open. Local full checkout unavailable; complete CI required. See docs/SPARSE_BENCHMARK.md.

Certified direct output candidate ebae4aa avoids staging only after capacity, work, arithmetic and scratch-allocation preflight; otherwise staged rejection semantics retained. Native A/B up to 1.28x nonempty, 3.19x empty. No persistent workspace, full API or new SciPy/RSS result; shared-host noise and supported-sort implementation assumptions apply. See docs/SPARSE_BENCHMARK.md.

Reusable CSR plan candidate 443f975 retains immutable fixed-pattern schedules (at most one million terms and 100000 symbolic entries). Numeric values are revalidated; symbolic output caps may reject cases the unplanned path accepts after cancellation. Preparation and retained memory matter, no global cache or arbitrary-precision plan. Isolated repeated-native gain up to 2.78x excluding preparation; full API and competitive evidence pending. See docs/SPARSE_BENCHMARK.md.

Symbolic preparation optimization 6669e9e: up to 4.16x preparation and 1.22x planned execution in isolated A/B; seven of eight execution medians improved, empty slightly regressed. Bounded reservations may allocate more upfront; full API, allocation and external comparison remain open. No new public interface or general chain/fusion implementation.

Native chain-vector candidate 864fcd9 is limited to right-associated int64 CSR matrices and dense vectors, with aggregate structural work and logical byte limits. Conservative arithmetic bounds can reject valid cancelling computations. Two full-width dense scratch vectors are allocated; no general matrix-matrix chain or arbitrary-precision path. Isolated prepared-ctypes acceleration 3.46–9.59x nonempty, no new SciPy or memory measurements. Full integration CI required. See docs/SPARSE_BENCHMARK.md.

Adaptive chain candidate 27876a1 retains all exact bounds, uses borrowed input and direct certified final output, with one uninitialized two-vector scratch allocation for multi-stage nonzero cases. No scratch memory measurement. Matched isolated prepared-API A/B improves 10/10 medians; five lower and five higher than SciPy specialized matvec. Full public Python and allocation measurements, independent holdouts and general chains remain open.

Prepared numeric chain candidate 68f1082 owns a fixed matrix snapshot; changing coefficients requires a new plan. Creation charges original CSR bytes and work; execution charges vector bytes and widest-vector output, not retained allocations or both scratch vectors. Logical compact-row payload reduction is not process memory reduction; multiple retained handles add memory. Prepared direct-ctypes medians lower on twelve synthetic cases than unplanned and same-run SciPy, excluding creation. Full Python API, physical memory and independent competitive evaluation remain open; remote integration CI required.

Prepared chain batch candidate 72087f4 supports row-major blocks of 1–128 int64 vectors; runtime AVX-512F+DQ specialization for 8/16 lanes, portable fallback. Aggregate work and widest-block byte budgets, all-lane transactional rejection; physical scratch/retained allocation not fully charged. Isolated prepared comparison 23/24 wins vs repeated GTC and 22/24 vs SciPy block; wide losses remain. No full public API/packing/preparation or physical-memory result. CI required.

Compact intermediate and four-lane SIMD candidate: remaps owned columns to active-row slots/shared zero, preserving all work and bounds. Logical scratch request reduced on wide fixture, no process-memory measurement. Four-vector medians improve up to 3.04x; single and 16-vector medians mixed, wide/16 still loses to SciPy. AVX-512VL conditional, full public API/packing and independent cases remain open. Full integration CI required.

Projected endpoint candidate 7b58671 is opt-in fixed-coordinate input (omitted coordinates defined zero) and structural output support, not general sparse endpoints or dense-output acceleration. Up to 55.71x isolated wide prepared execution, excluding packing, reconstruction, preparation and full Python overhead. Logical payload/byte budgets exclude full allocations, coordinate export has separate cost, dense-mode timings mixed. Integration CI required.

Projected zero-pruning candidate 50a38c5: original work and arithmetic bounds retained; structural-only support propagation and unchanged output coordinates. 14/18 same-layout medians improved, up to 1.78x, wide4096/4 regressed; preparation overhead and physical vector capacity remain. Dense performance unmeasured, full integration CI required.

Adaptive-pruning/wider SIMD candidate c52240b: 48/55 execution medians improve and 11/11 preparation medians improve in isolated same-layout projected A/B. 30/30 large nonempty batch medians lower, up to 6.95x, conditional on AVX-512. Small-batch regressions remain, no direct pre-prune wide4096 comparison, no dense performance or full Python/physical allocation measurements. Full integration CI required.

Compact-i32 candidate 631d375 uses a conservative whole-chain proof and empirical compute-intensity threshold; fallback preserves original int64 per-stage acceptance. AVX-512 conditional; 42/55 total and 26/30 nonempty large-batch medians improve, up to 2.08x, some losses even on unchanged paths. Input packing internal cost timed, full Python external packing/physical memory/independent benchmarks not measured. Four-thread prototype not retained. Full integration CI required.

Mixed-width/arbitrary-count candidate 1fd88c2: runtime AVX-512F+DQ, masked tails and fixed 24/48/96 paths; certified narrow prefix can widen once but cannot narrow again. 39/42 isolated execution medians lower, up to 11.57x on newly vectorized diagnostics; three 64-vector regressions. Temporary narrow/wide allocation overlap, no reusable workspace or physical memory benchmark. No full Python/independent competitive timing; CI required.

R01–R10 research: finite coefficient checking and bounded non-neural dictionary search demonstrated only for two toy bilinear maps. No generic certificate parser, full tensor spectrum, absolute-shtuka implementation, adelic theorem audit or Lean replay. Source scope review is not proof validation; no novel theorem or wall-clock gain. See docs/STRASSEN_ATG_DISCOVERY.md.

## Continuation clarification (2026-12-18)

The active engineering register is [the current checkpoint](docs/CURRENT_STATE_2026-12-17.md#continuation-checkpoint--2026-12-18). The latest implementation adds native policy transactions and rollback, scalar pruning, proportional-row discovery, independent pretrained validation audit and strict bounded NeoX output certificates. Local synthetic arithmetic checks do not replace exact-head CI. Universal mathematical discovery, instruction-level proof of arbitrary compiled transformers, full-model training, physical allocator and external library memory accounting, broader sanitizer/fuzz coverage and hardware-specific evidence are still open. Earlier quality-admitted decode results are workload-specific and do not establish blanket ONNX superiority.

### 2026-12-18 follow-up

Local Git checkout and available core CPU execution are restored; see [validation checkpoint](docs/VALIDATION_2026-12-18.md) for precise coverage. CMake, OpenBLAS, optional Python model dependencies, leak detection under container tracing and full cross-platform CI remain unvalidated locally. Held-out speed receipts now distinguish quality confirmation from observed median and tail speed, but new real-model timings are outstanding. The 2.8B quality policy's completed subset corpus was slower than dense despite faster fixture decode/prefill and lower RSS; other compression policies failed corpus quality. This remains a core optimization problem.
