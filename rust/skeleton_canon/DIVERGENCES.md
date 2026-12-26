# Divergence ledger: skeleton-canon (Rust) against the Python reference

Section 11 of the UMSD skeleton canonical form v1.1: any divergence between the two
implementations fails both. Delta-debug it to the smallest differing input, record it here with
the verdict (which implementation was right, against which oracle of section 9: orbit by
transpositions, reachability, or idempotence), and only then repair. Never repair the one that
looks wrong without recording the verdict first. Inputs and outputs are the batch-mode lines of
section 7.

| date | smallest input (hex) | Rust output | reference output | verdict | oracle used | repair commit |
|---|---|---|---|---|---|---|
| 2026-12-22 | `534B454C310201` (uppercase) | `ERROR` (not lowercase hexadecimal) | a form: the reference decoded uppercase | Rust right (section 7: lowercase hexadecimal) | specification text; section 9 does not cover the batch encoding | non-neural-program-search d69a800 (reference) |
| 2026-12-22 | the empty line | `ERROR` (0 bytes) | no output line: blank lines were skipped, shifting later outputs | Rust right (section 7: one output per input line) | specification text | non-neural-program-search d69a800 (reference) |
| 2026-12-22 | `534b454c310201` followed by `\r` | `ERROR` (odd length) | a form: the reference stripped whitespace | Rust right (section 7: lowercase hexadecimal, nothing else) | specification text | non-neural-program-search d69a800 (reference) |

The three rows above were found before the frozen differential fuzz: the first by a hand-written probe of 53 grammar edge inputs, the other two by a follow-up check of the reference's batch command. They were recorded first in psalmprax/non-neural-program-search's permanent divergence set, `src/fixtures/umsd_skeleton_divergences_v1.json` (commit `d1982e6`), before the reference was repaired (`d69a800`), and copied here afterwards.
