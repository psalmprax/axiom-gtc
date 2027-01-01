# Progress and evidence

[Sustained inference, resident 6.9B and training validation](docs/SUSTAINED_VALIDATION_2026-12-18.md) records the latest measured results and remaining acceptance gaps.

Current release family: bounded reference kernels, ABI 10. The newer R6–R14 research components and their separate validation gate are summarized in [NEXUS-QEC research scope](docs/NEXUS_QEC_RESEARCH_SCOPE.md). Historical development notes and raw test logs are preserved at the immutable [dev12 snapshot](https://github.com/psalmprax/axiom-gtc/tree/812b695b44f5a56e9e83a595bccb9901f60e7b3c); do not append per-dev sections to README.

| Revision | Evidence |
|---|---|
| e892e1c | Initial Git import of local dev7, 43 files; pre-import dev0–dev7 are reported local history, not independently bisectable Git commits. |
| f68075c, e157219, 4c5090b, 8b625bc | Incremental dev8–dev11 native budget and search controls; preserve Git history. |
| 812b695b | Dev12: 108 local tests and five remote jobs passed ([CI](https://github.com/psalmprax/axiom-gtc/actions/runs/49428557564)); reference baseline fast-forwarded to stage/master. |
| 65b3f97b | Sparse projection/map lookup repair, unchanged ABI 10; 108 local tests and release CTest passed. See [frozen comparison](docs/SPARSE_BENCHMARK.md). |
| 0bbdcb9 | Review follow-up promoted to stage/master; five exact-head jobs passed (49429609022). |
| 92b5b27 | Certified int64 row accumulation and canonical Python decoding; ABI 10; 113 tests, release/sanitizer CTest passed, 48 oracle-matched final comparison samples. Largest 210.38 → 73.74 ms (2.85x), still 3.28x slower than SciPy. [Evidence](docs/SPARSE_BENCHMARK.md). |
| 333c6c7 | Integer sparse candidate exact-head CI passed (49431985712). |
| eaf2226 | Additive binary CSR ABI-10 capability, 119 tests, 48 oracle-matched samples in two timing scopes; largest end-to-end 73.74 → 54.13 ms across completed runs, prepared CSR 3.05 ms. [Evidence](docs/SPARSE_BENCHMARK.md). |
| ee58b13 | Binary CSR exact-head CI passed (49433930949). |
| ec58b09 | Structural work preflight, conditional live accounting, specialized row accumulators and faster validated conversion; ABI 10; 121 tests and 360 oracle-matched warm-process samples (including experimental A). Largest original case 27.46 → 17.54 ms end-to-end, 3.45 → 2.13 ms prepared. [Evidence](docs/SPARSE_BENCHMARK.md). |
| 21abd163 | Adaptive row candidate exact-head CI passed (49435655097); promoted to stage/master. |
| 56a7675 | Tighter structural output bound, bitset row emission, zero-product fast path; eight isolated native A/B improvements, 500 seeded differential cases plus budget variants and isolated sanitizer checks. Full integration CI pending. [Evidence](docs/SPARSE_BENCHMARK.md). |
| 1eac18e2 | Bitset candidate exact-head CI passed (49452085190). |
| ebae4aa | Certified direct CSR publication and empty-offset validation; isolated native A/B eight median improvements, 500 seeded differential cases plus budget variants, isolated sanitizer smoke passed. Scratch caching experiment discarded. [Evidence](docs/SPARSE_BENCHMARK.md). |
| 8b1f060 | Direct-output exact-head CI passed (49453245439). |
| 443f975 | Reusable immutable CSR symbolic plan and typed API, ABI 10; 500 patterns / 1500 oracle comparisons and 320 concurrent calls, isolated sanitizer smoke, up to 2.78x repeated native execution (preparation excluded). [Evidence](docs/SPARSE_BENCHMARK.md). |
| 36081a7 | Reusable symbolic plan exact-head CI passed (49454212562). |
| 6669e9e | Adaptive bitset preparation and aggregate numeric validation, ABI 10; 288 timing records, 1500 oracle comparisons and isolated sanitizer checks. Largest preparation gain 4.16x; full integration CI pending. [Evidence](docs/SPARSE_BENCHMARK.md). |
| 9a17ecc | Optimized symbolic preparation exact-head CI passed (49455275585). |
| 864fcd9 | Native right-associated CSR chain-vector action, additive ABI 10; 820 seeded/concurrent chain comparisons, isolated sanitizer smoke and 144 timing batches. Nonempty speedup 3.46–9.59x against successive CSR calls. Full integration CI pending. [Evidence](docs/SPARSE_BENCHMARK.md). |
| 190f926 | Native chain-vector exact-head CI passed (49456094256). |
| 27876a1 | Adaptive chain validation, borrowed initial vector and direct final publication; 270 matched native/SciPy timing records, 820 oracle cases and targeted sanitizer checks. Nonempty gains up to 1.83x. ABI 10 unchanged. [Evidence](docs/SPARSE_BENCHMARK.md). |
| cf19f163 | Adaptive chain exact-head CI passed (49457320836). |
| 68f1082 | Immutable numeric chain plans and compact hypersparse rows, additive ABI 10; 2,320 exact oracle comparisons, isolated sanitizer smoke and 432 timing records including preparation. Twelve prepared medians lower than unplanned and same-run SciPy; full integration CI pending. [Evidence](docs/SPARSE_BENCHMARK.md). |
| 2f074be | Prepared numeric chain exact-head CI passed (49458210143). |
| 72087f4 | Batched prepared-chain action with runtime AVX-512F+DQ and portable fallback; 504 timing records, 12,575 oracle comparisons and 320 concurrent batches per build, isolated sanitizer checks. 23/24 improvements over repeated GTC, 22/24 below SciPy block medians. [Evidence](docs/SPARSE_BENCHMARK.md). |

[Original progress log and dev4→dev5 correction](https://github.com/psalmprax/axiom-gtc/blob/812b695b44f5a56e9e83a595bccb9901f60e7b3c/PROGRESS.md), [dev12 validation](https://github.com/psalmprax/axiom-gtc/blob/812b695b44f5a56e9e83a595bccb9901f60e7b3c/docs/DEV12_VALIDATION.md), [prior audit](https://github.com/psalmprax/axiom-gtc/blob/812b695b44f5a56e9e83a595bccb9901f60e7b3c/docs/FOUNDATION_LIMITATION_AUDIT.md), [archived logs](https://github.com/psalmprax/axiom-gtc/tree/812b695b44f5a56e9e83a595bccb9901f60e7b3c/docs). These links preserve exact provenance rather than manufacture retrospective commits. Future changes use incremental source commits and CI evidence. The finite [G0 release gate](docs/G0_RELEASE_GATE.md) replaces the indefinite no-promotion rule.

For new releases, record commit SHA, CI run, changed contract and raw benchmark artifacts here or in release notes; no duplicate copies of source-snapshot documentation.

| 62d051c | Batch exact-head CI passed (49459547473). |
| Compact intermediate + AVX-512VL | Prepared chain internal dependency remapping, four-lane SIMD; 924 final timing records and 924 compact-only records, exact oracle and sanitizer validation on both portable/SIMD builds. [Evidence](docs/SPARSE_BENCHMARK.md). |

| c996125 | Compact dependency/four-lane SIMD exact-head CI passed (49460755292). |
| 7b58671 | Fixed projected endpoints, additive ABI 10, 25,150 exact vector comparisons across portable/SIMD builds and matched 14-case prepared comparison. Up to 55.71x on wide hypersparse packed endpoints; full integration CI pending. [Evidence](docs/SPARSE_BENCHMARK.md). |

| bedc8f6 | Projected endpoint exact-head CI passed (49462161319). |
| 50a38c5 | Certified structural-zero propagation and intermediate slot compaction, bounded final live-row index; 378 timing records, 25,150 projected oracle comparisons across both builds, dense regression and targeted sanitizer checks. [Evidence](docs/SPARSE_BENCHMARK.md). |

| 09cd7b4 | Structural pruning exact-head CI passed (49463110010). |
| c52240b | Adaptive preparation and pruning, cached exact stage bounds, wider SIMD; 924 final timing records and 30/30 nonempty larger-batch improvements; both portable/SIMD differential suites passed. [Evidence](docs/SPARSE_BENCHMARK.md). |

| 3c87266 | Adaptive-pruning exact-head CI passed (49464319734). |
| 631d375 | Certified compact int32 storage/SIMD, original int64 fallback; 924 final timing records and 59,244 existing isolated oracle comparisons across both builds, targeted differential and sanitizer checks. Up to 2.08x large-batch acceleration. [Evidence](docs/SPARSE_BENCHMARK.md). |

| 0c73955 | Compact-i32 exact-head CI passed (49465641689). |
| 1fd88c2 | Masked-tail SIMD, fixed 24/48/96 specializations, certified narrow prefix with one exact widening; 672 matched timing records and all-count old/new differential tests on both builds; up to 11.57x diagnostic acceleration. [Evidence](docs/SPARSE_BENCHMARK.md). |

| b850a65 | Mixed-width exact-head CI passed (49467842133). |
| R01/R02 pilot | Source investigation and research workstream; exact bilinear probe (76 coefficients checked, 105 corrupted witnesses rejected), deterministic 416-candidate dictionary rediscovered three-product convolution at pair 4855. No runtime or Lean claim. [Evidence](docs/STRASSEN_ATG_DISCOVERY.md). |
