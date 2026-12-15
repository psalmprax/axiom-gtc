# G0 reference-kernel release gate

Adopted 2026-12-15 in response to independent static review. This gate covers **a bounded, trusted-input Linux reference library**, not a compiler or a high-performance product. Keep all 17 limitation categories and G1–G6 research goals in the backlog; do not make those future results conditions for a reference release.

## Falsifiable acceptance criteria

1. **Correctness:** all existing regression tests (at least the dev12 baseline of 108 methods, no removed tests to manufacture success), standalone release CTest and standalone ASan/UBSan CTest pass. All five required remote jobs (Python 3.10, 3.11, 3.12, 3.13 plus Rust interoperability) succeed on the exact candidate SHA. Any failing or missing job blocks that candidate.
2. **Resource/error contract:** existing explicit input/output, coefficient, work, live-entry and search ceilings remain enforced; exhaustion is distinguishable from infeasibility; rejection publishes no partial result. Trusted-pointer and process-memory limitations must be documented. This does not require full GMP allocator accounting or a security sandbox.
3. **Independent baseline:** frozen sparse matmul cases (64/256, fixed densities/seeds) produce identical output to SciPy int64 CSR and a Python arbitrary-precision integer oracle. Report all trials, wall time and process RSS, including losses. This reference gate imposes no speedup threshold. Competitive optimisation is a separate gate.
4. **Usable release:** default-branch README states actual reference-kernel scope, build instructions and ABI. Source history and raw evidence are reachable; no known reproducible critical correctness or safety-contract violation in the supported scope. Known bounded-scale, performance and portability limitations are documented, not hidden.
5. **Promotion:** non-forced integration of a verified commit via stage to master; preserve history and verify branch heads. No new ABI for compatible changes. Record the exact SHA and CI link. Branch protection and public licensing are tracked separately (private research release only).

## Status

Dev12 (812b695b44f5a56e9e83a595bccb9901f60e7b3c) was promoted to stage/master as the first verified reference baseline before this new gate was recorded. Its five CI jobs passed (run 49428557564); the frozen baseline comparison has 24/24 exact oracle matches. The follow-up sparse change passed 108 local tests and release CTest; its remote CI passed (49429609022), and 0bbdcb9 was promoted. The next int64 sparse candidate has 113 local tests and 48 exact oracle-matched comparison samples; its remote exact-head CI passed (49431985712). The binary CSR candidate has 119 local tests and 48 additional oracle-matched benchmark samples across two timing scopes; its exact-head CI passed (49433930949). Adaptive row candidate ec58b09 has 121 local tests and 360 matched warm-process samples including experimental A; exact-head CI required before promotion. This gate is a forward policy, not a retrospective claim that all items were previously satisfied.

G0 is a **finite release milestone**, not an indefinitely expanding perfection requirement. Once a candidate meets these five criteria, ship the reference baseline; new work belongs in a bounded issue/release. G1 mathematical research and G2 performance work may proceed on stage without claiming G3 exists. G3 (compiler) requires a concrete typed IR, verified lowering and code generation; G4/G5 remain contingent on measured benefit.

## Focus and next performance gate

For the next optimisation batch, concentrate on sparse contraction; no new unrelated primitives or ABI bumps. Keep frozen fixtures unchanged; add separately frozen, larger and rational-coefficient cases before tuning against them. Compare native and conversion-inclusive time, peak RSS and allocation/traffic where observable. A candidate may be released as a reference kernel with a negative performance result; advertise a competitive capability only after reproducible improvement over strong matched-semantic baselines with uncertainty reported. No Rust rewrite until profiling and a prototype demonstrate a reason.
