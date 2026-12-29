# R37 secondary learned primitive composition route
This secondary experiment is frozen after seeing the initial direct model validation and first two heldout runs (quantum-split ~60% unseen), so not an entirely blind follow-up. No changes to the first frozen experiment.

The known grammar allows exact composition of learned probability kernels instead
of asking a token model to infer everything at once. Train actual archived
checkpoint models on the 1,152 primitive examples of the same benchmark, same
1,200 updates, batch 32, schedules and per-panel arm lists. Each primitive
prompt includes operator, two inputs and queried bit, followed by identity and
zero. Build probabilities only from model logits for individual bit predictions
on all atomic prompts, conditioned on known binary vocabulary a/b. Factor the
three bits into a normalized 8-word distribution; compose the first learned
operator's distribution with the second's bit probabilities by exact finite
marginalization. No train labels, symbolic arithmetic, table answer lookup or
hidden test answer is passed to the inference function. Model logits are
the only learned primitive predictions; grammar/bit positions and possible
latent words are predeclared. This route may cache its own model-derived
kernels, which are regenerated from each selected checkpoint. It is not
quantum hardware or a coherent superposition; probabilities, not amplitudes,
are combined. Controls use exactly the same neural-execution routing.

Validation selects checkpoint minimizing composed validation NLL every 200
updates; no heldout composition selects architecture or schedule.
Compare composed and direct binary-conditioned inference on fresh heldout
pairs, all learned model controls, and exact primitive-table learner.
Report primitive prediction accuracy on the seen primitive prompts, composed
test and OOD family macro/accuracy/NLL. This is transfer of known learned
primitive mapping to unseen compositions, not unseen atomic values or universal
STEM reasoning. Report direct and composed results; source checkpoint hash,
model-derived probability kernel digest, saved weights and replay. No appended
training labels to the inference pipeline.
