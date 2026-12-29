# Direction 7: causal interventions on actual AXIOM hybrid residual

Primary source: Kesiku and Garcia-Zapirain, arXiv:2603.16321v2
(full HTML revision dated 24 Dec 2026). The full v2 text reports
60 four-qubit classifier depth contrasts, coherent-minus-controlled
directional readout +7.0 percentage points; its landing-page abstract
still describes an earlier mediation-only 43-configuration analysis.
We test the physical intervention, not claim to reproduce their datasets.

AXIOM R37 uses an 8-wire residual prepared with product RY(b),RZ(b)
and eight data-dependent commuting ZZ rotations. Represent each ZZ
as CNOT(c,t)-RZ_t(a)-CNOT(c,t). Four gate-slot interventions:
E coherent CNOT, C CNOT followed by full computational-basis
dephasing of its control (classical controlled flip, forget outcome),
P remove CNOT (identity slot, same local rotations), D dephase
control without conditional flip (matched local-decoherence control).
Same angle parameterization and observable keys. In this diagonal
ansatz CNOT pairs restore classical populations and dephasing may
erase all non-Z readouts; report that structural limitation.
The fixed common base/trunk remains present in all arms, so estimates
are effects of the residual intervention only—not all quantum features.

Secondary matched ansatz replaces residual ZZ decomposition by each
direct CNOT(c,t) followed by RY_t(a), retaining the same 8 wires,
16 residual angles, 23 selected readout slots and affine chart.
Compare E,C,P,D independently within each design (not same
depth across designs). Exact compiled Pauli polynomial and analytic
VJP verified against independent density-matrix circuit/channel.
Test separability/PPT for C, coherent Bell vs dephased negative
control, all-Z old residual negative control.

Fixed-weight intervention: actual two R40 primitive-guarded quantum
checkpoints reconstructed from archived R37 common configs (verify
source SHA), compare E/C/P/D old residual on fresh holdout.
Matched learning: 2 archived R6 common warm-start panels, original
R37 quantum-selected observable/edge config held fixed across arms,
same 17,355 trainable parameters, zero added output weights so exact
identical initial logits across all arms. Both designs × four arms,
600 full-model AdamW updates each, batch32, same primitive training
prompt order and cosine LR0.001 ending at quarter rate; select by
independent validation composed NLL every 100 steps (including step0).
Validation 12 DAGs seed41005+panel; fresh 48 deeper topology DAGs
seed41007+panel, 32 assignments each. No heldout selection; distinct
expression identities. All primitive training prompts are the existing
R37 training corpus. Independent known-grammar exact learner is a
100% control, not used in neural inference. Same update/token budgets
and gate slots within designs, actual compute times reported separately
(no claim equal FLOPs or hardware acceleration).

Causal estimands within design: E-C coherence intervention (includes
induced entanglement/discord and decoherence, not pure entanglement),
C-P classical interaction plus dephasing effect, C-D comparison
matched dephasing. Report fixed-weight and retrained effects separately.
Word/bit accuracy and NLL, exact word outcomes per expression; paired
4000-resample stratified expression-cluster bootstrap intervals (not
individual label pseudoreplication). Two training panels reported
separately; no universal or general LLM superiority claim. Preserve
null/negative results, actual binaries/checkpoint replay, all old files.
