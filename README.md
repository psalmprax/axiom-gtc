# axiom-gtc

Arithmetic and Geometric Tensor Compiler.

Stable branch: master. Development changes are reviewed through stage before release.

## Research backlog

- [Performance research and optimisation roadmap](docs/PERFORMANCE_RESEARCH_ROADMAP.md) — deferred until the native foundation is hardened; analytical examples, prior local evidence, competitive benchmarks and acceptance gates.

- [Master TODO and research gates](TODO.md) — consolidated implementation backlog G0–G6 and deferred performance requirements P01–P12.
- [Limitations and external blockers](LIMITATIONS.md) — current foundation constraints and promotion rules.

- [Dev7 local validation and source import status](docs/DEV7_LOCAL_VALIDATION.md) — 84 local tests, native ABI v6, full source imported; prior dev7 remote CI passed.

## Native foundation snapshot

- Source import: [`e892e1c`](https://github.com/psalmprax/axiom-gtc/commit/e892e1c8f6ca9a2a34e3c7342ef101661f3aacab) — all 43 archive files imported with matching Git blob hashes.
- [Dev7 local build and usage](docs/local-dev7/README.md)
- [Progress history](PROGRESS.md)
- [Local validation log](docs/validation-dev7.txt)

Run `bash verify-local.sh` from the repository root. Remote CI must be verified before promotion; the foundation gate remains open.

## Current foundation — dev8

- [Dev8 validation and output-budget API](docs/DEV8_VALIDATION.md): native ABI v7, 88 local tests; dev8 exact-head remote CI passed.
- Rebuild the native library before use. NativeEngine accepts `max_output_bytes` (1..64 MiB); oversized serialized results raise NativeOutputLimit. This is not a total-memory limit.

## Current foundation — dev9

- [Dev9 validation and bulk-input budget](docs/DEV9_VALIDATION.md): 92 local tests; native ABI v7 unchanged. Configurable `max_input_bytes` bounds bulk coefficient C strings; dev9 exact-head remote CI passed. This is not a total-memory limit.

## Current foundation — dev10

- [Dev10 native input accounting](docs/DEV10_VALIDATION.md): 96 local tests, native ABI v8; rebuild the shared library. Input budget now covers scalar and bulk coefficient strings in C++, including direct ABI callers. Dev10 exact-head remote CI passed. Not a total-memory limit.

## Current foundation — dev11

- [Dev11 joint planner limits and validation](docs/DEV11_VALIDATION.md): 101 local tests, native ABI v9; rebuild shared library. Configurable joint candidate/state budgets in native and isolated engines; dev11 exact-head remote CI passed.

## Current foundation — dev12 coordinated repair

- [Dev12 implementation and pilot validation](docs/DEV12_VALIDATION.md): 108 local tests, native ABI 10; rebuild library. New native binary batch and mean-width bounds; adaptive representation/arithmetic selection, certificate checks, Rust consumer and CI.
- [Audit of all 17 limitations](docs/FOUNDATION_LIMITATION_AUDIT.md) and [mathematical scope](docs/MATHEMATICAL_SCOPE.md). All open requirements retained. [Raw pilot data](docs/validation-dev12-benchmark.csv). Dev12 exact-head CI and Rust validation pending; no stage promotion.
