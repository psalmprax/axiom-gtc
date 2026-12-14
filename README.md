# axiom-gtc

Arithmetic and Geometric Tensor Compiler.

Stable branch: master. Development changes are reviewed through stage before release.

## Research backlog

- [Performance research and optimisation roadmap](docs/PERFORMANCE_RESEARCH_ROADMAP.md) — deferred until the native foundation is hardened; analytical examples, prior local evidence, competitive benchmarks and acceptance gates.

- [Master TODO and research gates](TODO.md) — consolidated implementation backlog G0–G6 and deferred performance requirements P01–P12.
- [Limitations and external blockers](LIMITATIONS.md) — current foundation constraints and promotion rules.

- [Dev7 local validation and source import status](docs/DEV7_LOCAL_VALIDATION.md) — 84 local tests, native ABI v6, full source imported; remote CI verification pending.

## Native foundation snapshot

- Source import: [`e892e1c`](https://github.com/psalmprax/axiom-gtc/commit/e892e1c8f6ca9a2a34e3c7342ef101661f3aacab) — all 43 archive files imported with matching Git blob hashes.
- [Dev7 local build and usage](docs/local-dev7/README.md)
- [Progress history](PROGRESS.md)
- [Local validation log](docs/validation-dev7.txt)

Run `bash verify-local.sh` from the repository root. Remote CI must be verified before promotion; the foundation gate remains open.
