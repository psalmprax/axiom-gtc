# Exact reversible-gradient acceleration for the first quantum character model

Research-only extension; the original two-seed parameter-shift study and its
checkpoint are unchanged. The real RY/CNOT circuit admits an exact adjoint
calculation on simulated real amplitudes. For expectation features
\(f_i=\langle \psi|O_i|\psi\rangle\), the real-state loss adjoint is
\(2\sum_i (\partial L/\partial f_i) O_i\psi\). Sweep gates in reverse,
updating both the state and adjoint by inverse gates. For an RY parameter,
\(dR_y/d\theta=JR_y/2\), where J is the real antisymmetric generator.
This avoids 32 parameter-shift circuit passes and uses no physical gradient
oracle or additional trained parameters. It is an algorithmic optimization
of the classical simulator, not a quantum advantage.

The 8-qubit model, pinned corpus, train/validation/test partitions, Adam
initialization and number of updates are identical in the matched arms.
Five full context-batch gradient timings give a median **13.51×** acceleration;
gradient maximum difference is 8.33e-17. Full 24-update training, including
validation checks and checkpoint selection, is **8.52×** faster; checkpoint
max error 7.64e-16 and held-out NLL unchanged within 1e-12.

A predeclared 192-update extension gives held-out perplexity 9.81489, compared
with 11.89209 in the original 24-update quantum pilot. This still loses to
the extended parameter-matched MLP (8.39504) and smoothed trigram (5.78985).
There is no promotion of the model or claim of fewer total resources at
matched accuracy. Extended quantum training was 15.85s on the tested CPU.
Inference is unchanged. For the tiny two-character context, a count model
is the strong quality baseline; substantially longer contexts and a
competitive transformer are required before any LLM-scale claim.

Reproduce:
```bash
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python -m unittest discover -s tests -p test_quantum_feature_adjoint.py
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python benchmarks/quantum_feature_adjoint.py --out /tmp/adjoint.json
```
