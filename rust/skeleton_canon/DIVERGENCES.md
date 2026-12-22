# Divergence ledger: skeleton-canon (Rust) against the Python reference

Section 11 of the UMSD skeleton canonical form v1.1: any divergence between the two
implementations fails both. Delta-debug it to the smallest differing input, record it here with
the verdict (which implementation was right, against which oracle of section 9: orbit by
transpositions, reachability, or idempotence), and only then repair. Never repair the one that
looks wrong without recording the verdict first. Inputs and outputs are the batch-mode lines of
section 7.

| date | smallest input (hex) | Rust output | reference output | verdict | oracle used | repair commit |
|---|---|---|---|---|---|---|
