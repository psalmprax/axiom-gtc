# Dev7 local foundation validation — 2026-12-15

The recovered local native source was built and verified using GCC 14.2.0, C++17/GMP and Python 3.13. All 84 unittest methods passed (78 in dev6; six additional p-adic ball methods); release standalone CTest and standalone ASan/UBSan CTest passed. These are local results, not GitHub Actions results.

## Native ABI v6

Bounded p-adic field arithmetic is available in the local C++ engine, Python reference and isolated worker. A tuple (p,v,N,u) denotes p^v*u + p^N Z_p, with canonical unit or a zero-containing ball (p,N,N,0). Supports signed valuation and absolute precision, addition, subtraction, multiplication, inversion and division. Denominator balls containing zero are rejected. For independent operands with valuations v,w and precisions N,M, the output precision rules are min(N,M) for addition/subtraction, min(N+w,M+v) for multiplication, N-2v for inversion and min(N-w,M+v-2w) for division. Exponents are bounded to ±4095 and unit modulus bit length to 4096. Correlated uncertainty, unrestricted precision, general number fields, formal theorem-level ETG/ATG and adelic comparison remain open.

Six new test methods include 360 seeded exact-rational ball pairs per backend and next-digit coset containment/sharpness across five operation families, 500 seeded native/reference pairs, invalid input and boundary tests, and isolated worker calls. Comparison cases are not extra test methods. No new performance or hardware benchmark.

## Publication repair

The old script attempted to create a repository and use main. The replacement local script clones the existing feature/reference-foundation branch, imports source and historical documentation without overwriting the consolidated root backlog, rebuilds/tests before committing, and pushes without force. CI branch filters corrected to master/stage. A temporary local bare-repository test verified a successful source import, all 84 tests, preservation of TODO/LIMITATIONS/performance roadmap and unchanged master/stage refs.

The GitHub connector has write access, but this execution environment's direct git connection cannot resolve github.com and there is no authenticated local gh CLI. The full local source has NOT been pushed to GitHub. Source import and exact-head remote CI remain outstanding. Use the dev7 source archive's publish-github.sh from an authenticated machine. No new feature branch or stage promotion.

## Decision

Continue foundation repair. Outstanding byte-level memory accounting, native Rust core, zero-copy interfaces, stronger isolation, fuzzing, scalable arithmetic, higher-dimensional geometry, general ETG/ATG, adelic comparison, formal verification and competitive benchmarks prevent limitation-free promotion. Track unavailable resources separately. See TODO.md, LIMITATIONS.md and docs/PERFORMANCE_RESEARCH_ROADMAP.md.
