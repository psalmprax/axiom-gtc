# Direction 7 follow-up: fixed-weight coherence dose and information diagnostics

After seeing the fixed-weight E/C contrast, this descriptive follow-up
tests whether the effect is explained by killed non-Z residual readouts.
For original commuting ZZ residual, replace each CNOT control
dephasing by retained coherence factor eta in {1,.9,.75,.5,.25,0}.
Two CNOTs per edge imply multiply each coherent Pauli expectation by
eta^(2*k), where k is number of directed edge controls in its X mask.
No new model training; same actual archived R40 checkpoints and
heldout sets as the fixed-weight test (not fresh confirmation).
Independently compare endpoints and intermediate dose at selected
random angles to explicit density channel, and compare eta=0
to C and coherent-with-masked-readout exactly.

On 16 fixed randomly sampled primitive prompts per archived model
(seed41400+panel), reconstruct actual final-token residual angles.
Calculate half-register entropy, total purity, reduced purity,
mutual information and logarithmic negativity for E/C/P/D using
independent density matrices. Relate to correct-bit directional
probability differences descriptively, not causal mediation estimate;
no claiming entropy alone explains learning. The paper's intervention
identifies coherence effects, not isolated entanglement.
