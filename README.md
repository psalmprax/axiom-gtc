# AXIOM-GTC — reference kernels

[Sustained inference, resident 6.9B and training validation](docs/SUSTAINED_VALIDATION_2026-12-18.md) records the latest measured results and remaining acceptance gaps.

**A bounded exact-arithmetic, tensor-compiler and neural-execution research project.** The reference foundation is an exact-arithmetic library. The continuation branch additionally implements bounded integer IR, code generation, structured tensor execution, compressed checkpoints, native transformer inference and independent numerical verification. These experimental capabilities do not constitute a universal compiler, custom ISA or validated hardware platform.

Earlier technical checkpoint from [2026-12-17 implementation status, verified benchmarks and open limitations](docs/CURRENT_STATE_2026-12-17.md).

Current focus: exact sparse contraction and measurable execution costs. C++17/GMP provides the native kernels; Python provides an independent reference and interface. The small Rust crate demonstrates checked integer arithmetic and C ABI interoperability, not a replacement engine.

## Build and try

Linux, CMake, C++17, GMP development headers and Python 3.10–3.13.

```bash
cmake -S native -B build/native -DCMAKE_BUILD_TYPE=Release
cmake --build build/native --parallel 2
PYTHONPATH=src python - <<'PY'
from axiom_gtc import NativeEngine, SparseTensor
e = NativeEngine("build/native/libaxiom_gtc_native.so")
a = SparseTensor((2, 2), [((0, 1), 2)])
b = SparseTensor((2, 2), [((1, 0), 3)])
print(e.contract_sparse(a, b, [1], [0]).entries)
PY
bash verify-local.sh
```

ABI 10 is the reference-release interface. Compatible changes do not increment the ABI. A documented incompatible release requires a coordinated version change and migration note.

## Evidence and scope

- [NEXUS-QEC R6–R14 research scope and explicit validation gate](docs/NEXUS_QEC_RESEARCH_SCOPE.md) — reproducible native QEC builds, bounded CSS and posterior checks, and exact-frame/MPS execution validation; not a physical quantum computer or universal large simulator.

- **Current quantum-compiler incumbent: [R31 benchmark registry](benchmarks/CURRENT_COMPILER_BENCHMARK.json)** ([promotion and comparison policy](docs/CURRENT_QUANTUM_COMPILER_BENCHMARK.md)). R30 remains the previous incumbent for specialist comparisons. R29 is the frozen historical comparator. The registry identifies the inherited rubric and separate LLM validation.

- [Frozen sparse comparison](docs/SPARSE_BENCHMARK.md) — certified int64, persistent binary CSR and adaptive row kernels; all six warm-process fixture medians improved, largest 27.46 → 17.54 ms conversion-inclusive and 3.45 → 2.13 ms prepared; exact oracle agreement and remaining competitive gaps documented. Latest isolated native CSR A/B improves eight fixture medians (up to 2.70x); certified direct output adds up to 1.28x on nonempty fixtures and 3.19x on an empty fixture in isolated native A/B; reusable fixed-pattern CSR plans now improve isolated repeated native execution by up to 2.78x, excluding preparation; symbolic preparation further improves up to 4.16x and planned execution up to 1.22x in a separate native A/B; full API comparison pending.
- [G0 release criteria](docs/G0_RELEASE_GATE.md) — finite scope; reference releases need not solve future compiler research.
- [Architecture](docs/ARCHITECTURE.md), [mathematical scope](docs/MATHEMATICAL_SCOPE.md) and [limitations](LIMITATIONS.md).
- [Backlog](TODO.md), [research roadmap](docs/PERFORMANCE_RESEARCH_ROADMAP.md), [progress and historical evidence](PROGRESS.md).

Stable branch: master; integration: stage; research changes should enter through a single reviewed feature PR to stage. The dev12 reference baseline and earlier foundation development are historical checkpoints. CI is required before further integration. No public distribution license has been selected.

Specialized native CSR chain-vector action now evaluates right-associated chains without intermediate CSR objects; isolated prepared-ctypes A/B improves 3.46–9.59x on seven nonempty cases. See benchmark scope and remaining competitive evaluation in docs/SPARSE_BENCHMARK.md.

Adaptive chain validation and certified direct final-vector publication improve the existing native chain by up to 1.83x on nonempty fixtures (4.87x empty); matched specialized SciPy comparison reports five wins and five losses, not a general competitive claim.

Immutable prepared numeric chain snapshots reuse validation and compact hypersparse rows. Twelve changing-vector prepared-API cases record lower medians than unplanned GTC and same-run SciPy, with preparation cost and logical payload reported separately. See docs/SPARSE_BENCHMARK.md; not a universal or full Python performance claim.

Prepared chain batches now support 1–128 interleaved vectors and runtime-dispatched AVX-512 for counts 8/16. In the isolated prepared-API comparison, 23/24 medians improve over repeated single calls and 22/24 beat same-run SciPy block multiplication; preparation, packing and full Python costs excluded. Wide-case losses documented.

Compact intermediate dependency remapping reduces requested scratch on hypersparse chains; runtime AVX-512VL accelerates four-vector batches by up to 3.04x versus the prior batch release in matched isolated A/B. Single/16-vector regressions and full API limits documented.

Opt-in fixed-coordinate projected chain endpoints omit unused input coordinates and structurally absent output rows on compact stages. Wide hypersparse prepared execution shows up to 55.71x versus dense endpoints, excluding packing/reconstruction and preparation. Dense API unchanged; see benchmark scope.

Projected chains now propagate structural zeros through intermediate dependencies, preserving original arithmetic certification and endpoint layouts. Matched projected-to-projected A/B improves up to 1.78x on deeper diagnostics; preparation and wide-case regressions documented.

Adaptive pruning preparation and 32/64/128-vector AVX-512 dispatch improve all 30 nonempty large-batch medians in a same-layout projected A/B (up to 6.95x); 11/11 preparation medians improve. Small batch losses and measurement scope documented.

Certified compact int32 working storage and AVX-512 for eligible 32/64/128-vector prepared chains improve isolated projected execution by up to 2.08x, with int64 fallback. 26/30 nonempty large-batch medians improve; memory, selection and benchmark limits documented.

Runtime masked-tail SIMD and fixed 24/48/96 specializations accelerate formerly scalar batch counts; certified narrow prefixes widen once to int64 when needed. Same-layout projected A/B: 39/42 lower medians, up to 11.57x on diagnostic workloads, mixed 64-vector cases up to 1.63x; benchmark scope and regressions documented.

## Proof-producing mathematical discovery (research)
See [R01–R10 source investigation and roadmap](docs/STRASSEN_ATG_DISCOVERY.md). Standalone finite experiment verifies the known Strassen seven-product identity and deterministically rediscovers the three-product convolution identity. No claim of novel mathematics, general compiler, or runtime speedup from this experiment.


### Certified finite geometry and arithmetic

`normalized_mean_width` encloses the segment-normalized mean width of finite rational site sets; affine ranks 0–2 also return an exact radical expression. `shared_index_price_bounds` prices one specified shared index. `certify_rational_dot` and `verify_rational_dot` compute and independently check a bounded rational dot via modular residues. See the [proof scope and remaining gates](docs/GEOMETRY_IMPLEMENTATION_GATES.md) and [FLINT capacity comparison](docs/INTEGER_DOT_CAPACITY.md). These APIs are not a general tensor spectrum or adelic comparison solver.


For repeated exact sparse contractions with fixed coordinate patterns, [prepare the contraction](docs/PROJECTED_SPARSE_PLAN.md) and optionally request only the outputs the caller needs. The values-only view is scoped; use the standard plan if all supplied values must be checked. An [optional native signed-integer path](docs/PROJECTED_NATIVE_PLAN.md) keeps the same checked exact fallback. Call the [direct values-only builder](docs/PROJECTED_DIRECT_SETUP.md) when no parent plan is needed. Use the [profile-based route selector](docs/PROJECTED_ROUTE_SELECTION.md) to compare known paths before committing to a reused plan.

For exact integer dot products with reusable input vectors, the [opt-in binary GMP path](docs/INTEGER_DOT_BINARY.md) avoids decimal serialization and the general rational tensor kernel. The [compact exact dot route](docs/INTEGER_DOT_COMPACT.md) also supports omitted zeros and mixed widths.

For individual exact products, use the [bounded scalar multiplication API](docs/SCALAR_MULTIPLICATION.md). It permits a separate configurable input/product ceiling without changing tensor limits.
