# Historical benchmark provenance correction

The independent review reproduced two historical-source validation defects:
the frozen v1 code-sector manifest pinned an earlier package initializer,
and the cyclic CSS receipt pinned an earlier sparse quantum backend. Tests
incorrectly compared these historical digests with subsequently modified
working-tree source. The failure is a provenance regression, not evidence
that the present numerical backend failed those historical computations.

| Retained record | Source commit containing the recorded bytes | Git tree |
|---|---|---|
| `benchmarks/qec64-code-sector-frozen-v1.json` | `8dcb69a1fd7c0d35864100a0e993a2fcbd786802` | `cdbec197b670aec93c873988dfea889fdd869930` |
| `benchmarks/qec64-cyclic-css-sector-receipt.json` | `dc11ada12d7798e27bcbcd817ee48a290a9ca851` | `6443a046f0e8a69510e32444e91276f6d3c4260d` |

Both retained records and their listed digests are unchanged. The cyclic
receipt's `source_GTC_commit` field identifies its earlier baseline, not
the source commit containing measured files. Verification now checks
the actual historical Git commit/tree and its SHA-256 digests, including
the receipt bytes. Missing objects are hard failures, not a pass or
a silent fallback to current source. CI uses full checkout history for
its core regression job.

Run the frozen verifier without replay:

```sh
python benchmarks/replay_qec64_code_sector_frozen.py
```

To run the historical workload from a temporary snapshot of pinned source
and produce a **new** receipt (never overwrite retained evidence):

```sh
python benchmarks/replay_qec64_code_sector_frozen.py --replay /tmp/fresh-unique-qec64-receipt.json
```

New replay receipts carry a measured-source commit/tree and manifest SHA-256.
NumPy must be installed for workload replay; the archived historical
timings are not fixed performance acceptance thresholds. Explicit snapshot
verification still rejects any altered source or manifest. The test suite
continues to exercise the *current* CSS sector implementation with
independent reference checks; historical source verification alone is
not evidence that current runtime performance is identical. New results
must identify their actual measured commit/tree and preserve prior
records.

A shallow repository export cannot establish these historical object
identities; use a full checkout. The default CLI's provenance claim is
receipt identity/consistency, not fresh execution or timing authentication.

## Fresh independent replay, 2026-12-28

The full three-trial historical v1 panel was replayed twice from the exact
pinned source commit on Python 3.12.16 and NumPy 2.5.5. All counters and
correctness checks passed in both runs. Maximum absolute phase-sensitive
error was 8.9262e-14 (limit 2e-9); all timing arithmetic passed. The second
new receipt, `benchmarks/qec64-code-sector-replay-20261228.json`, embeds the
actual measured source commit/tree and manifest digest. Timings varied under
concurrent CPU load and are recorded as observations, not fresh speed claims.

The current-source cyclic CSS tests and archived-source verifier passed
14 focused tests plus ten subtests, and the broader R31-R33 research-compiler
and receipt panel passed 39 tests plus ten subtests. The default live
pytest collection is isolated from opt-in research archives (1,181 tests
collected without collection errors). Six archived STEM modules require
optional CPU PyTorch; they now skip explicitly when Torch is unavailable
and are targeted by the existing Torch-installed CI evidence job. This is
not an assertion that the unavailable local Torch tests or hosted CI ran.

The broader live-suite run started before the optional-dependency and
host-warp-test corrections finished. It reported 806 passed, 372 skipped,
3,090 subtests passed, six missing-Torch collection errors, one missing-Torch
trained-checkpoint replay, and one 90-second host-only packed-warp timeout.
Both historical failures were gone. The final fixes make the seven
Torch-dependent paths explicit skips on a NumPy-only host and retain
their execution in the Torch-enabled CI job. The original host warp test
passed an isolated rerun; the harness then removed extra empty warps while
retaining all input dimensions, 17 rows, partial tail tiles and a fully
empty warp. The updated test also passed. No final full-suite all-pass
or hosted CI claim is made.
