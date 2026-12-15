# Progress and evidence

Current release family: bounded reference kernels, ABI 10. Historical development notes and raw test logs are preserved at the immutable [dev12 snapshot](https://github.com/psalmprax/axiom-gtc/tree/812b695b44f5a56e9e83a595bccb9901f60e7b3c); do not append per-dev sections to README.

| Revision | Evidence |
|---|---|
| e892e1c | Initial Git import of local dev7, 43 files; pre-import dev0–dev7 are reported local history, not independently bisectable Git commits. |
| f68075c, e157219, 4c5090b, 8b625bc | Incremental dev8–dev11 native budget and search controls; preserve Git history. |
| 812b695b | Dev12: 108 local tests and five remote jobs passed ([CI](https://github.com/psalmprax/axiom-gtc/actions/runs/49428557564)); reference baseline fast-forwarded to stage/master. |
| 65b3f97b | Sparse projection/map lookup repair, unchanged ABI 10; 108 local tests and release CTest passed. See [frozen comparison](docs/SPARSE_BENCHMARK.md). |

[Original progress log and dev4→dev5 correction](https://github.com/psalmprax/axiom-gtc/blob/812b695b44f5a56e9e83a595bccb9901f60e7b3c/PROGRESS.md), [dev12 validation](https://github.com/psalmprax/axiom-gtc/blob/812b695b44f5a56e9e83a595bccb9901f60e7b3c/docs/DEV12_VALIDATION.md), [prior audit](https://github.com/psalmprax/axiom-gtc/blob/812b695b44f5a56e9e83a595bccb9901f60e7b3c/docs/FOUNDATION_LIMITATION_AUDIT.md), [archived logs](https://github.com/psalmprax/axiom-gtc/tree/812b695b44f5a56e9e83a595bccb9901f60e7b3c/docs). These links preserve exact provenance rather than manufacture retrospective commits. Future changes use incremental source commits and CI evidence. The finite [G0 release gate](docs/G0_RELEASE_GATE.md) replaces the indefinite no-promotion rule.

For new releases, record commit SHA, CI run, changed contract and raw benchmark artifacts here or in release notes; no duplicate copies of source-snapshot documentation.
