# Independent R33 next-character counting audit

Read-only AXIOM-GTC stage 96a967fca9260acd9c3d23f564f00543c1d1b709. The written protocol (`PREREGISTERED_PLAN.json`) was fixed before either new-script held-out evaluation. Reviewer prompted the comparison; this is not a new preregistered scientific study, and Alice's test was previously examined. No GitHub writes, benchmark changes, or promotion.

## Corpora

* Alice: actual R33 pinned gzipped normalized corpus, SHA-256 d241af228e7dbb1a5a19c336132bf1569cba0199cfd99e73d03e23338f6277e0, 135,495 characters, chronological boundaries 0/94,846/115,170/135,495; 20,324 test targets.
* Jane Austen's 1813 *Pride and Prejudice*, [Project Gutenberg ebook #1342](https://www.gutenberg.org/ebooks/1342), [download plain text](https://www.gutenberg.org/cache/epub/1342/pg1342.txt), public domain in the USA, raw SHA-256 db9ada266958b1876bb95abedc2e9531813daafcb2ff9c6cf1218d1bfe856883. Start at first narrative sentence, end at Gutenberg END marker, strip illustrations, lowercase ASCII and collapse nonletters to spaces, take first 500,000 normalized characters (3.69x Alice), SHA-256 4c96e32e60a37b5b6ffbe935a86c457fd01f6b36144c27c720a38c2affb3a018. Boundaries 0/350,000/425,000/500,000. 74,999 test targets. No pretraining of archived checkpoints on this new corpus was performed by this audit; their archived training corpus is Alice.
* Both use the exact R33 nonoverlapping 24-token causal blocks, masks and alphabet. Count context never crosses a block or partition; for the first two available positions use the shorter available context. Train-only fixed counts, no updating on validation or test. Counting order=3 context (predict fourth char). Smoothing parameters from fixed grids selected solely by full validation NLL within each family. Additive formula `(count+alpha)/(total+27*alpha)`. Hierarchical formula `(count+alpha*lower_order_probability)/(total+alpha)`, unigram add-half. For each family selected configuration was evaluated once on test. No test ranking selected a model. Fixed add-one reported as a control.

## Complete results

Test perplexity (lower better) and accuracy (higher better). Validation-selected additive count is the primary predeclared simple count comparison. Both smoothing families shown without retroactively picking the better test score.

| Model | Alice PPL | Alice accuracy | Pride PPL | Pride accuracy |
|---|---:|---:|---:|---:|
| Fixed add-one previous-3 | 5.54245 | 53.095% | 4.73503 | 51.737% |
| Validation-selected additive previous-3 | 4.69414 | 53.095% | 4.31709 | 51.737% |
| Validation-selected hierarchical previous-3 | 4.64596 | 52.470% | 4.32825 | 51.717% |
| R33 quantum seed1 | 5.95231 | 46.689% | 6.45601 | 42.714% |
| R33 product seed1 | 5.93959 | 46.679% | — | — |
| R33 classical trig residual seed1 | 5.93823 | 46.698% | — | — |
| R33 standard GELU expanded seed1 | 5.88101 | 46.915% | 6.45155 | 43.069% |
| R33 quantum seed2 | 5.91636 | 46.713% | 6.50540 | 42.839% |
| R33 product seed2 | 5.90302 | 46.949% | — | — |
| R33 classical trig residual seed2 | 5.90074 | 46.940% | — | — |
| R33 standard GELU expanded seed2 | 5.87785 | 46.944% | 6.41377 | 42.855% |

All Alice neural measurements replay exact archived NLL (<1e-10 discrepancy). Pride neural measurements are **new warm-transfer training**, not Alice scores repackaged: analytic Transformer, 17,267 quantum or 17,270 conventional GELU parameters, same 400 AdamW updates per arm, batch 16 full 24-target blocks, 153,600 target presentations, same seed-specific block sequence, schedule and validation check every 100 updates. Each selected 400 updates by validation. Different inherited Alice architectures/checkpoints remain a caveat. The two fixed frozen-model OOD control results were 7.53997 and 7.66033 quantum; 7.52562 and 7.61821 GELU. They were evaluated with each selected trained model after selection, never used for selection. Model weights for new transfers were not separately archived; exact schedule, source weights hashes, validation histories and outcomes are retained, and deterministic re-execution is possible with listed environment. No claim of task-level generalization to reasoning or other languages.

**Equal-new-data supplementary sensitivity:** After the primary plan, restricted counts to precisely the 6,400 distinct Pride train blocks presented to each neural seed, no other Pride blocks and no inherited Alice weights. Same smoothing grid/validation. Seed 2812 additive/hierarchical PPL 4.51468/4.50695; seed 2813 4.49085/4.48369. This removes the objection that unrestricted counting sees more unique new training targets than the warm neural arms, although models still differ in inherited training and algorithm. This supplementary comparison is exploratory and labeled separately in `supplementary.json`.

**Storage:** Full dense uint32 count table (orders 0–3) takes 2,207,520 bytes. Exact sparse row keys/offsets/symbols/counts packed arrays total 79,941 bytes for Alice and 110,274 for Pride; every dense count reconstructed exactly (`packed_counts_roundtrip.json`). These are explicit array bytes, not process RSS or speed claims.

**Important distinction:** the reviewer objection is confirmed for standalone neural/hybrid blocks. It does NOT disprove R33's longer-context memory result. Historical R33 receipt (not independently re-evaluated in this run) reports memory-only PPL 3.91219 and equal-memory two-neural-expert mixtures 3.83615/3.84098 (entangled hybrid + classical) versus 3.83690/3.83830 (two-classical). Thus the previous-three baseline does not beat R33's stronger memory or ensemble on Alice, and that ensemble's entanglement-specific advantage remains inconsistent. No longer-memory ensemble was trained on Pride in this audit.

## Reproduction

Fetch verified raw source to this artifact folder:

```sh
curl -fL https://www.gutenberg.org/cache/epub/1342/pg1342.txt -o pride.txt
sha256sum pride.txt
```

Checkout the pinned stage commit into a separate directory, then from that repo with Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1:

```sh
export PYTHONPATH="$PWD/src:$PWD/scripts"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python /path/to/this/folder/lm_count_review.py
python /path/to/this/folder/matched_count_exploration.py
python /path/to/this/folder/packed_counts_roundtrip.py
```

Raw source is not bundled because URL and exact hash pin it. Primary script writes `receipt.json`, containing exact source weights SHA-256, full validation histories, number of targets, and all test metrics. `run.log` is the actual run console receipt. No universal conclusions or rating changes are inferred from two character corpora.
