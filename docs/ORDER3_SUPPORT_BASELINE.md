# Task-matched support-reduction baseline

Run `python benchmarks/order3_support_baseline.py`; see [first paired experiment](ORDER3_END_TO_END.md).

The new comparator is the exact prefilter ancestor with a generic preprocessing step: try restricting search to third-mode slices of support greater than one; fall back to the full input if the reduced search finds no witness. On this fixture family, this removes singleton distractor slices. Both arms fully verify and replay each found witness on the **original** tensor, and compute the output independently by an exact output-coordinate-first dot product. The reduction is a heuristic, not evidence that a trimmed search is complete. Future test families should include cases that cannot discard singleton slices.

This run charges conversion from sparse coordinates and coefficient strings, discovery (including baseline support scanning), verified encoding, wire replay and independent exact execution. Thirteen alternating paired measurements per synthetic development case, Python 3.12.16 on Linux. No independent holdout or external native library comparison. The raw records include SHA-256 digests of the canonicalized input manifest, separate timings, and control outcomes.

| Case | Trim + exact legacy (ms) | Prefilter (ms) | Baseline / candidate |
|---|---:|---:|---:|
| q-619 | 2.919 | 2.970 | 0.983× |
| q-797 | 2.775 | 2.789 | 0.995× |
| q-1087 | 2.820 | 2.761 | 1.022× |
| 31-619 | 0.453 | 0.468 | 0.968× |
| 31-797 | 0.522 | 0.455 | 1.147× |
| 31-1087 | 0.438 | 0.463 | 0.946× |

Both methods returned identical certificate bytes on all six fixtures; both independently checked false-target controls were rejected for every case (12 rejections). The candidate median is lower on only 2/6. Compared with the unmodified ancestor, the exact prefilter is demonstrably useful on these cases, but most of the apparent speed gain disappears against a cheap task-matched support reduction. These small differences are descriptive, not statistically established. A repeatable advantage against this stronger baseline and on untouched workloads is not demonstrated.
