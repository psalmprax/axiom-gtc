# Verified structured simulation research R13–R15

These research directories retain the historical receipts and example datasets;
the actual Python overlays now live in `src/axiom_gtc`, and focused tests in
`tests/`. Historical README "no GitHub write" status refers to the original
experiment. Reproduce from this repository root with `PYTHONPATH=src python
research/r15-simulator/run-tests.py` (analogously R13/R14) or execute the
benchmark scripts in those directories with `PYTHONPATH=src`. The R15 fallback
benchmark imports its sibling R14 generator. Archived timing comparisons are
bounded workloads on their original host; they do not establish universal
speed or physical quantum advantage. The original source snapshot was
reconciled additively; existing stage modules were kept, except the separately
tested opt-in native NeoX R18 prefill patch.
