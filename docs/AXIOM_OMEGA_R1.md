# AXIOM-OMEGA R1 — affine compiler

O03/O04 compile verified candidate linear maps into CNOT circuits, affine
translations and linear phase gates; deterministic Gaussian synthesis with
SWAP expanded to three CNOTs is the strong local reference. Compiler validates
that the supplied gate path realizes the conjectured linear matrix before
returning a circuit. Independent APEDP and AXIOM-LOOP checkers are still required.
Scope: 1–4 logical wires and affine output/phase models; no arbitrary quantum
unitaries, GPU, hardware speed or leaderboard claims. No production changes.
`PYTHONPATH=src python -m unittest discover -s tests -p test_omega*.py` (2 passed).
Companion branches named research/axiom-omega-r1-20261225; receipts in axiom-loop.
